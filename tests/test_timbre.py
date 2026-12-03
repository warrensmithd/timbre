from timbre import invariance, pipeline
from timbre.llm import MockLLM
from timbre.mood import heuristic_read
from timbre.profiles import load_policies

P = load_policies()
LLM = MockLLM()
MSG = ("The Atlas launch moves from November 18 to December 9. Engineering owns the fixes, "
       "with a review on Thursday at 2pm. Sales should tell the 14 pilot accounts by Friday "
       "and offer a 30-day credit.")


def test_extracts_core_facts():
    vals = {f.value for f in invariance.extract_facts(MSG)}
    assert {"november 18", "december 9", "thursday", "2:00pm", "14", "friday", "30"} <= vals


def test_date_formats_normalize():
    a = invariance.extract_facts("due Dec. 9th")
    b = invariance.extract_facts("due December 9")
    assert [f.key() for f in a] == [f.key() for f in b]


def test_identical_text_passes():
    assert invariance.deterministic_check(MSG, MSG).passed


def test_moved_date_is_caught():
    bad = MSG.replace("December 9", "December 16")
    r = invariance.deterministic_check(MSG, bad)
    assert not r.passed
    assert any("December 9" in v.detail for v in r.violations)
    assert any("December 16" in v.detail for v in r.violations)


def test_added_number_is_caught():
    r = invariance.deterministic_check(MSG, MSG + " Expect a 10% bonus.")
    assert not r.passed


def test_override_is_clamped_to_range():
    p = P.apply_override("engineering", {"warmth": 5, "detail": 1})
    base = P.team("engineering")
    assert p.warmth == base.warmth + P.range
    assert p.detail == base.detail - P.range


def test_unknown_dial_rejected():
    try:
        P.apply_override("sales", {"sarcasm": 5})
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_render_all_passes_with_mock():
    out = pipeline.render_all(LLM, P, MSG)
    assert len(out) == len(P.teams)
    assert all(r.status == "passed" for r in out)
    assert len({r.reply for r in out}) > 1  # teams actually differ


def test_injected_drift_is_repaired():
    out = pipeline.render_all(LLM, P, MSG, inject_drift_for="sales")
    sales = next(r for r in out if r.team == "sales")
    assert sales.status == "repaired"
    assert not sales.attempts[0]["invariance"]["passed"]
    assert invariance.deterministic_check(MSG, sales.reply).passed


def test_mood_reads():
    assert heuristic_read("This STILL doesn't work, again!!").state == "frustrated"
    assert heuristic_read("I don't understand which one you mean").state == "confused"
    assert heuristic_read("Thanks, that works.").state == "neutral"


def test_chat_turn_with_mock():
    d = pipeline.chat(LLM, P, "engineering", "I'm confused, what do you mean by the review?")
    assert d["mood"]["state"] == "confused"
    assert d["result"]["status"] in {"passed", "repaired"}


def test_added_thanks_and_praise_are_caught_with_the_sentence():
    bad = MSG + " You know these accounts best. Thanks for jumping on it."
    r = invariance.deterministic_check(MSG, bad)
    assert not r.passed
    kinds = {v.kind for v in r.violations}
    assert {"thanks", "praise"} <= kinds
    assert any('"Thanks for jumping on it."' in v.detail for v in r.violations)


def test_added_promise_and_offer_are_caught():
    for extra in (" We'll share the confirmed date soon.", " I'm happy to talk it through."):
        assert not invariance.deterministic_check(MSG, MSG + extra).passed


def test_tone_family_already_in_original_is_allowed():
    orig = MSG + " Thanks, everyone."
    assert invariance.deterministic_check(orig, MSG + " Thank you all.").passed


def test_glad_to_report_is_not_an_offer():
    orig = "No layoffs are planned."
    assert invariance.deterministic_check(orig, "I'm glad to say that no layoffs are planned.").passed


class FakeJudge:
    name = "fake"

    def __init__(self, raw: str):
        self.raw = raw

    def complete(self, system: str, user: str) -> str:
        return self.raw


def _judge(sentences, violations=()):
    import json
    return FakeJudge(json.dumps({"sentences": sentences, "violations": list(violations)}))


def test_judge_accepts_verbatim_support_and_short_framing():
    llm = _judge([
        {"text": "Hi team,", "role": "framing", "support": ""},
        {"text": "Atlas now ships December 9.", "role": "content",
         "support": "The Atlas launch moves from November 18 to December 9."},
    ])
    assert invariance.judge_check(llm, MSG, "Hi team, Atlas now ships December 9.") == []


def test_judge_flags_sentence_without_support_by_name():
    llm = _judge([{"text": "Holding the date is the right call.", "role": "content", "support": ""}])
    v = invariance.judge_check(llm, MSG, "Holding the date is the right call.")
    assert len(v) == 1 and '"Holding the date is the right call."' in v[0].detail


def test_judge_quote_not_in_original_fails():
    llm = _judge([{"text": "Engineering found the defects.", "role": "content",
                   "support": "Engineering found two blocking defects"}])
    v = invariance.judge_check(llm, MSG, "Engineering found the defects.")
    assert v and "is not in the original" in v[0].detail


def test_long_or_numeric_framing_is_treated_as_content():
    llm = _judge([{"text": "Heads up, the launch moves to December 9 for everyone here.", "role": "framing",
                   "support": ""}])
    assert invariance.judge_check(llm, MSG, "x")


def test_unreadable_judge_output_fails():
    assert invariance.judge_check(FakeJudge("no json here"), MSG, MSG)


def test_renderer_prompt_bans_added_praise_and_keeps_tone_on_retry():
    from timbre.renderer import build_system
    s = build_system(P, P.team("sales"), feedback="- 'Thanks' was added")
    assert "Never thank, praise, reassure" in s
    assert "Do not address or name the audience" in s
    assert "Keep the same tone and dial settings" in s
    assert "- encouragement: 5/5" in s  # dial line format the mock parses
