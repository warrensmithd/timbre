"""In-session mood read from the person's own text.

Design rules (see README, Guardrails):
- Text only. No voice, face or other biometric signals.
- The reading adapts the next reply and is then discarded. It is never stored,
  logged, returned to a manager, or aggregated.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .llm import LLM

FRUSTRATION = [
    r"\bstill\b", r"\bagain\b", r"\bdoesn'?t work\b", r"\bnot working\b", r"\bridiculous\b",
    r"\bfrustrat", r"\bannoy", r"\bwaste of time\b", r"\bseriously\b", r"\bwhy (?:is|does|won'?t)\b", r"!{2,}",
]
CONFUSION = [
    r"\bconfus", r"\bdon'?t (?:understand|get)\b", r"\bwhat do you mean\b", r"\bunclear\b",
    r"\bnot sure\b", r"\bwhich one\b", r"\?{2,}",
]
WORRY = [r"\bworr", r"\bnervous\b", r"\bconcern", r"\bam i (?:in trouble|going to)\b", r"\bscared\b", r"\bstress"]


@dataclass
class MoodRead:
    state: str  # neutral | frustrated | confused | worried
    intensity: int  # 0-3
    adaptation: str

    def as_dict(self) -> dict:
        return {"state": self.state, "intensity": self.intensity, "adaptation": self.adaptation}


ADAPT = {
    "neutral": "No change to delivery.",
    "frustrated": "Acknowledge the problem in one sentence, skip pleasantries, give the next concrete step first, and offer a human contact.",
    "confused": "Use shorter sentences, define any term, answer the literal question first, and check understanding at the end.",
    "worried": "State plainly what is and is not at stake, lead with what the person can do, and keep a steady, calm tone.",
}


def heuristic_read(text: str) -> MoodRead:
    t = text.lower()
    scores = {
        "frustrated": sum(bool(re.search(p, t)) for p in FRUSTRATION) + (1 if sum(c.isupper() for c in text) > 0.5 * max(1, sum(c.isalpha() for c in text)) and len(text) > 12 else 0),
        "confused": sum(bool(re.search(p, t)) for p in CONFUSION),
        "worried": sum(bool(re.search(p, t)) for p in WORRY),
    }
    state, score = max(scores.items(), key=lambda kv: kv[1])
    if score == 0:
        return MoodRead("neutral", 0, ADAPT["neutral"])
    return MoodRead(state, min(3, score), ADAPT[state])


MOOD_SYSTEM = """Classify the writer's current state from this one workplace chat message.
Choose exactly one of: neutral, frustrated, confused, worried. Intensity 0 to 3.
Judge only the text; do not guess at personality, health or anything beyond this message.
Respond with JSON only: {"state": "...", "intensity": 0}"""


def read_mood(llm: LLM, text: str) -> MoodRead:
    if llm.name == "mock":
        return heuristic_read(text)
    raw = llm.complete(MOOD_SYSTEM, text)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        state = d.get("state", "neutral")
        if state not in ADAPT:
            state = "neutral"
        return MoodRead(state, max(0, min(3, int(d.get("intensity", 0)))), ADAPT[state])
    except (json.JSONDecodeError, ValueError):
        return heuristic_read(text)
