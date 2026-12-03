"""Metering records what each model call cost and how long it took, without changing any reply."""
import json

import pytest

from timbre import metrics, pipeline
from timbre.llm import MockLLM
from timbre.metrics import MeteredLLM, Usage
from timbre.profiles import load_policies

P = load_policies()
MSG = ("The Atlas launch moves from November 18 to December 9. Engineering owns the fixes, "
       "with a review on Thursday at 2pm. Sales should tell the 14 pilot accounts by Friday "
       "and offer a 30-day credit.")


class FakeProvider:
    """A non-mock provider: renders by echoing the message and judges every sentence as quoted support."""

    name = "fake"

    def complete_with_usage(self, system, user):
        if "<original>" in user:
            original = user.split("<original>\n", 1)[1].split("\n</original>", 1)[0]
            out = json.dumps({"sentences": [{"text": original, "role": "content", "support": original}],
                              "violations": []})
            return out, Usage(input_tokens=500, output_tokens=300, reasoning_tokens=200,
                              cache_read_tokens=0, cache_write_tokens=0)
        message = user.split("<message>\n", 1)[1].split("\n</message>", 1)[0]
        return message, Usage(input_tokens=1000, output_tokens=150, reasoning_tokens=100,
                              cache_read_tokens=0, cache_write_tokens=0)


def test_metered_llm_returns_the_same_text():
    inner = MockLLM()
    system = "- warmth: 4/5 (high). x"
    assert MeteredLLM(inner).complete(system, "<message>\nHi.\n</message>") == inner.complete(
        system, "<message>\nHi.\n</message>")


def test_render_call_is_recorded_with_its_labels():
    r = pipeline.render_for_team(MeteredLLM(MockLLM()), P, "sales", MSG, scenario="launch")
    assert r.status == "passed"
    m = r.metrics
    assert m["calls"] == 1 and m["final_state"] == "passed"
    call = m["calls_detail"][0]
    assert (call["stage"], call["team"], call["scenario"], call["attempt"]) == ("render", "sales", "launch", 1)
    assert call["input_tokens"] > 0 and call["output_tokens"] > 0
    assert call["ms"] >= 0 and m["total_ms"] >= call["ms"]


def test_retry_is_recorded_as_a_second_attempt():
    r = pipeline.render_for_team(MeteredLLM(MockLLM()), P, "sales", MSG, inject_drift=True, scenario="launch")
    assert r.status == "repaired"
    stages = [(c["stage"], c["attempt"]) for c in r.metrics["calls_detail"]]
    assert stages == [("render", 1), ("retry_render", 2)]
    assert r.metrics["final_state"] == "repaired"


def test_judge_calls_and_reasoning_tokens_are_totalled():
    r = pipeline.render_for_team(MeteredLLM(FakeProvider()), P, "engineering", MSG, scenario="launch")
    assert r.status == "passed"
    m = r.metrics
    assert [c["stage"] for c in m["calls_detail"]] == ["render", "judge"]
    assert (m["calls"], m["input_tokens"], m["output_tokens"], m["reasoning_tokens"]) == (2, 1500, 450, 300)


def test_unmetered_provider_records_nothing_and_still_works():
    r = pipeline.render_for_team(MockLLM(), P, "sales", MSG)
    assert r.status == "passed" and r.metrics["calls"] == 0


def test_failed_call_is_recorded_and_the_error_still_raises():
    class Broken:
        name = "broken"

        def complete_with_usage(self, system, user):
            raise TimeoutError("slow")

    meter = metrics.Meter()
    with metrics.metering(meter), metrics.tags(stage="render", team="sales"), pytest.raises(TimeoutError):
        MeteredLLM(Broken()).complete("s", "u")
    assert meter.calls[0].error.startswith("TimeoutError") and meter.calls[0].input_tokens is None


def test_missing_counts_make_totals_unknown_not_zero():
    meter = metrics.Meter([metrics.CallRecord("render", "sales", None, 1, 10, 5, None, None, None, 1.0)])
    assert meter.summary()["reasoning_tokens"] is None and meter.summary()["input_tokens"] == 10


def test_cost_prices_reasoning_separately_and_needs_prices():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "reasoning_tokens": 400_000}
    assert metrics.cost(usage, {"input_per_1m": 1, "output_per_1m": 10, "reasoning_per_1m": 5}) == pytest.approx(9)
    assert metrics.cost(usage, {"input_per_1m": 1, "output_per_1m": 10, "reasoning_per_1m": None}) == pytest.approx(11)
    assert metrics.cost(usage, {"input_per_1m": None, "output_per_1m": None, "reasoning_per_1m": None}) is None


def test_price_config_has_no_rates_filled_in():
    assert metrics.load_prices() == {"input_per_1m": None, "output_per_1m": None, "reasoning_per_1m": None}


def test_render_endpoint_reports_per_reply_and_per_message_metrics(monkeypatch):
    monkeypatch.setenv("TIMBRE_PROVIDER", "mock")
    from fastapi.testclient import TestClient

    from timbre import server

    monkeypatch.setattr(server, "llm", MeteredLLM(MockLLM()))
    body = TestClient(server.app).post("/v1/render", json={"message": MSG, "scenario": "launch"}).json()
    assert body["metrics"]["teams"] == 4 and body["metrics"]["teams_rendered"] == "sequential"
    assert body["metrics"]["message_wall_ms"] >= sum(r["metrics"]["total_ms"] for r in body["results"]) * 0.99
    assert all(r["metrics"]["calls"] >= 1 for r in body["results"])
    assert not any("mood" in json.dumps(r["metrics"]) for r in body["results"])
