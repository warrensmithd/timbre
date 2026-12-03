"""Tone renderer: restyles a neutral message for one audience profile."""
from __future__ import annotations

from .llm import LLM
from .mood import MoodRead
from .profiles import PolicySet, Profile

LEVEL_WORDS = {1: "very low", 2: "low", 3: "moderate", 4: "high", 5: "very high"}

# How each dial may be expressed. Every dial works through delivery only, so none of them
# can be satisfied by adding content the invariance gate would reject.
DIAL_HOW = {
    "warmth": "Show it through a friendly, human voice and plain kind wording. Not through thanks, apologies or offers.",
    "directness": "Higher means the main point and any bad news come first, in plain words, with less cushioning.",
    "formality": "Lower means contractions and everyday words; higher means fuller sentences and a more structured layout.",
    "encouragement": ("Show it only through confident, forward-looking wording and by making each reader's next step "
                      "clear and doable. Never thank, praise, reassure, or say things like \"you've got this\"."),
    "detail": ("Higher keeps every specific and reason from the original and spells it out fully; lower keeps the "
               "message short. Detail never adds information the original does not contain."),
}


def build_system(policies: PolicySet, profile: Profile, mood: MoodRead | None = None, feedback: str | None = None) -> str:
    lines = [
        "You rewrite a workplace message for a specific audience.",
        "Change only delivery: word choice, warmth, order of sentences, formality and amount of framing.",
        "Keep every fact, number, date, time, owner, decision, requirement and commitment exactly as written.",
        "Do not add facts, promises, offers, thanks, praise, reassurance, opinions, apologies or reasons that are not in the original.",
        "Do not say who did something unless the original says so.",
        "Do not address or name the audience unless the original does.",
        "Return only the rewritten message.",
        "",
        f"Audience: {profile.label}",
        "Dials (1 = low, 5 = high):",
    ]
    for dial, value in profile.dials().items():
        desc = policies.dial_descriptions.get(dial, "")
        lines.append(f"- {dial}: {value}/5 ({LEVEL_WORDS[value]}). {desc}")
    lines += ["", "How to express the dials:"] + [f"* {d}: {h}" for d, h in DIAL_HOW.items() if d in profile.dials()]
    if policies.rules:
        lines += ["", "Rules:"] + [f"- {r}" for r in policies.rules]
    if mood and mood.state != "neutral":
        lines += ["", f"The reader currently seems {mood.state}. {mood.adaptation}"]
    if feedback:
        lines += ["", "Your previous rewrite failed the fact check. Fix only these problems:", feedback,
                  "Remove or correct only the flagged text. Keep the same tone and dial settings for everything else."]
    return "\n".join(lines)


def render(llm: LLM, policies: PolicySet, profile: Profile, message: str, mood: MoodRead | None = None, feedback: str | None = None) -> str:
    system = build_system(policies, profile, mood, feedback)
    return llm.complete(system, f"<message>\n{message}\n</message>")
