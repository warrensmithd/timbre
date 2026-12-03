"""Orchestration: neutral message -> styled reply per audience -> invariance gate."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from . import invariance, metrics
from .llm import LLM
from .mood import MoodRead, read_mood
from .profiles import PolicySet
from .renderer import render

MAX_RETRIES = 1


@dataclass
class Rendered:
    team: str
    label: str
    dials: dict[str, int]
    reply: str
    status: str  # passed | repaired | blocked
    attempts: list[dict]
    metrics: dict | None = None  # per-reply call counts, provider-reported tokens and timings

    def as_dict(self) -> dict:
        return self.__dict__


def drift(text: str) -> str:
    """Demo helper: simulate a rewrite that quietly moves the first date or number.

    Used only by the demo's 'Inject drift' switch to show the gate working.
    """
    facts = invariance.extract_facts(text)
    if not facts:
        return text + " No rush on this one."
    f = facts[0]
    if f.kind == "date":
        m = re.search(r"\d+", f.text)
        new = f.text[: m.start()] + str(int(m.group(0)) + 7) + f.text[m.end():]
    elif f.kind == "weekday":
        new = "next " + f.text
        return text.replace(f.text, new, 1)
    else:
        m = re.search(r"\d+", f.text)
        new = f.text[: m.start()] + str(int(m.group(0)) + 1) + f.text[m.end():] if m else f.text
    return text.replace(f.text, new, 1)


def render_for_team(llm: LLM, policies: PolicySet, team: str, message: str, override: dict | None = None,
                    mood: MoodRead | None = None, inject_drift: bool = False, scenario: str | None = None) -> Rendered:
    start = time.perf_counter()
    meter = metrics.Meter()
    with metrics.metering(meter), metrics.tags(team=team, scenario=scenario):
        out = _render_for_team(llm, policies, team, message, override, mood, inject_drift)
    out.metrics = {**meter.summary(), "total_ms": round((time.perf_counter() - start) * 1000, 1),
                   "final_state": out.status, "calls_detail": [c.__dict__ for c in meter.calls]}
    return out


def _render_for_team(llm: LLM, policies: PolicySet, team: str, message: str, override: dict | None,
                     mood: MoodRead | None, inject_drift: bool) -> Rendered:
    profile = policies.apply_override(team, override)
    attempts: list[dict] = []
    feedback = None
    for i in range(MAX_RETRIES + 1):
        prefix = "" if i == 0 else "retry_"
        with metrics.tags(stage=prefix + "render", attempt=i + 1):
            reply = render(llm, policies, profile, message, mood, feedback)
        if inject_drift and i == 0:
            reply = drift(reply)
        with metrics.tags(stage=prefix + "judge", attempt=i + 1):
            result = invariance.check(llm, message, reply)
        attempts.append({"reply": reply, "invariance": result.as_dict()})
        if result.passed:
            return Rendered(team, profile.label, profile.dials(), reply, "passed" if i == 0 else "repaired", attempts)
        feedback = "\n".join(f"- {v.detail}" for v in result.violations)
    # Every attempt failed: fall back to the original wording rather than ship changed facts.
    return Rendered(team, profile.label, profile.dials(), message, "blocked", attempts)


def render_all(llm: LLM, policies: PolicySet, message: str, teams: list[str] | None = None,
               inject_drift_for: str | None = None, scenario: str | None = None) -> list[Rendered]:
    """Teams are rendered one after another, not in parallel."""
    teams = teams or list(policies.teams)
    return [render_for_team(llm, policies, t, message, inject_drift=(t == inject_drift_for), scenario=scenario)
            for t in teams]


ANSWER_SYSTEM = """You are a workplace assistant answering an employee's question.
Answer accurately and plainly in a neutral voice. Do not invent policies, dates or numbers.
If you do not know, say so and suggest who to ask."""


def chat(llm: LLM, policies: PolicySet, team: str, user_message: str, context: str = "",
         override: dict | None = None) -> dict:
    """One chat turn: read mood (session only), draft a neutral answer, style it, gate it."""
    mood = read_mood(llm, user_message)
    prompt = (f"Context:\n{context}\n\n" if context else "") + f"Question:\n{user_message}"
    neutral = llm.complete(ANSWER_SYSTEM, prompt)
    styled = render_for_team(llm, policies, team, neutral, override=override, mood=mood)
    # The mood reading is returned to the caller for display in the demo only.
    # Production deployments must not persist or forward it (see README).
    return {"mood": mood.as_dict(), "neutral": neutral, "result": styled.as_dict()}
