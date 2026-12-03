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
