"""Tone renderer: restyles a neutral message for one audience profile."""
from __future__ import annotations

from .llm import LLM
from .mood import MoodRead
from .profiles import PolicySet, Profile

LEVEL_WORDS = {1: "very low", 2: "low", 3: "moderate", 4: "high", 5: "very high"}


def build_system(policies: PolicySet, profile: Profile, mood: MoodRead | None = None, feedback: str | None = None) -> str:
    lines = [
        "You rewrite a workplace message for a specific audience.",
        "Change only delivery: word choice, warmth, order of sentences, formality and amount of framing.",
        "Keep every fact, number, date, time, owner, decision, requirement and commitment exactly as written.",
        "Do not add facts, promises, praise of specific work, or apologies that are not in the original.",
        "Return only the rewritten message.",
        "",
        f"Audience: {profile.label}",
        "Dials (1 = low, 5 = high):",
    ]
    for dial, value in profile.dials().items():
        desc = policies.dial_descriptions.get(dial, "")
        lines.append(f"- {dial}: {value}/5 ({LEVEL_WORDS[value]}). {desc}")
    if policies.rules:
        lines += ["", "Rules:"] + [f"- {r}" for r in policies.rules]
    if mood and mood.state != "neutral":
        lines += ["", f"The reader currently seems {mood.state}. {mood.adaptation}"]
    if feedback:
        lines += ["", "Your previous rewrite changed facts. Fix these problems:", feedback]
    return "\n".join(lines)


def render(llm: LLM, policies: PolicySet, profile: Profile, message: str, mood: MoodRead | None = None, feedback: str | None = None) -> str:
    system = build_system(policies, profile, mood, feedback)
    return llm.complete(system, f"<message>\n{message}\n</message>")
