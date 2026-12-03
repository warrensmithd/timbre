"""Invariance check: a styled reply must carry the same facts as the original.

Two layers:
1. Deterministic: extracts dates, weekdays, times, quarters, money, percentages and
   other numbers from both texts and compares them. Cheap, exact, explainable.
2. LLM judge (real providers only): compares claims, owners, decisions and
   commitments, which regexes cannot see.
A reply passes only if both layers find nothing.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .llm import LLM

MONTHS = {
    "jan": "january", "feb": "february", "mar": "march", "apr": "april", "may": "may",
    "jun": "june", "jul": "july", "aug": "august", "sep": "september", "sept": "september",
    "oct": "october", "nov": "november", "dec": "december",
}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
NUM_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
}

_month = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
PATTERNS = [
    ("date", re.compile(_month + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.I)),
    ("date", re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _month, re.I)),
    ("date", re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")),
    ("date", re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")),
    ("weekday", re.compile(r"\b(" + "|".join(WEEKDAYS) + r")\b", re.I)),
    ("time", re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.I)),
    ("time", re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")),
    ("quarter", re.compile(r"\b(q[1-4])(?:\s*(?:fy)?\s*'?(\d{2,4}))?\b", re.I)),
    ("money", re.compile(r"[$€£]\s?(\d[\d,]*(?:\.\d+)?)\s*([kmb]|thousand|million|billion)?\b", re.I)),
    ("percent", re.compile(r"\b(\d+(?:\.\d+)?)\s?(%|percent)", re.I)),
    ("number", re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\b")),
]


@dataclass
class Fact:
    kind: str
    value: str
    text: str

    def key(self) -> tuple[str, str]:
        return (self.kind, self.value)


def _norm_month(m: str) -> str:
    m = m.lower().rstrip(".")
    return MONTHS.get(m[:4] if m.startswith("sept") else m[:3], m)


def extract_facts(text: str) -> list[Fact]:
    """Pull hard facts out of text. Spans claimed by a specific pattern are not re-counted as plain numbers."""
    t = text
    for w, d in NUM_WORDS.items():
        t = re.sub(rf"\b{w}\b(?=\s+(?:days?|weeks?|months?|people|engineers|hours?|sprints?))", d, t, flags=re.I)
    facts: list[Fact] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    for kind, rx in PATTERNS:
        for m in rx.finditer(t):
            if not free(m.start(), m.end()):
                continue
            g = [x for x in m.groups()]
            if kind == "date" and rx is PATTERNS[0][1]:
                value = f"{_norm_month(g[0])} {int(g[1])}"
            elif kind == "date" and rx is PATTERNS[1][1]:
                value = f"{_norm_month(g[1])} {int(g[0])}"
            elif kind == "date":
                value = "-".join(str(int(x)) for x in g if x)
            elif kind == "weekday":
                value = g[0].lower()
            elif kind == "time" and len(g) == 3:
                value = f"{int(g[0])}:{g[1] or '00'}{g[2].lower()}"
            elif kind == "time":
                value = f"{int(g[0])}:{g[1]}"
            elif kind == "quarter":
                value = g[0].upper() + (f" {g[1][-2:]}" if g[1] else "")
            elif kind == "money":
                value = g[0].replace(",", "") + (g[1] or "").lower()[:1]
            elif kind == "percent":
                value = g[0] + "%"
            else:
                value = g[0].replace(",", "")
            facts.append(Fact(kind, value, m.group(0)))
            taken.append((m.start(), m.end()))
    return facts


@dataclass
class Violation:
    kind: str
    detail: str
    source: str  # "deterministic" | "judge"


@dataclass
class InvarianceResult:
    passed: bool
    violations: list[Violation] = field(default_factory=list)
    facts_checked: int = 0

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "facts_checked": self.facts_checked,
            "violations": [v.__dict__ for v in self.violations],
        }


# Phrase families a rewrite must not introduce. A family is allowed in the reply only if the
# original already uses that family, e.g. an original that thanks people may be rewritten to thank them.
ADDED_TONE = {
    "thanks": [r"\bthanks?\b", r"\bthank you\b", r"\bappreciate", r"\bgrateful\b"],
    "praise": [
        r"\byou'?ve got this\b", r"\bgreat (?:job|work)\b", r"\bwell done\b", r"\bnice work\b",
        r"\bproud of\b", r"\bkudos\b", r"\byou(?:'re| are) the right (?:people|person|team)\b",
        r"\byou know [\w ]{1,30} best\b", r"\bglad to have you\b",
    ],
    "reassurance": [
        r"\bI know (?:we|you) (?:can|will)\b", r"\bin good hands\b",
        r"\bwe(?:'ll| will) (?:get through|make it work|get there)\b",
    ],
    "offer": [
        r"\bI(?:'m| am) (?:happy|glad) to (?:help|talk|chat|answer|walk|discuss|meet|go over)\b", r"\blet'?s talk\b",
        r"\bfeel free to\b", r"\breach out to me\b", r"\bmy door is open\b",
    ],
    "promise": [
        r"\b(?:we|I)(?:'ll| will) (?:share|send|update you|let you know|keep you (?:posted|updated))\b",
        r"\bkeep (?:you|everyone) (?:posted|updated|in the loop)\b",
    ],
    "apology": [r"\bsorry\b", r"\bapologi[sz]e", r"\bapologies\b", r"\bregret\b"],
}
_ADDED_TONE_RX = {k: [re.compile(p, re.I) for p in ps] for k, ps in ADDED_TONE.items()}
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]*")


def added_tone_check(original: str, rewrite: str) -> list[Violation]:
    """Flag thanks, praise, reassurance, offers, promises and apologies that only the rewrite contains.

    Each violation quotes the sentence that carries the phrase, so the reason is visible.
    """
    v: list[Violation] = []
    for family, rxs in _ADDED_TONE_RX.items():
        if any(rx.search(original) for rx in rxs):
            continue
        for s in _SENTENCE.findall(rewrite):
            hit = next((m for rx in rxs if (m := rx.search(s))), None)
            if hit:
                v.append(Violation(
                    family, f"Adds {family} the original does not contain: '{hit.group(0)}' in \"{s.strip()}\"",
                    "deterministic"))
    return v


def deterministic_check(original: str, rewrite: str) -> InvarianceResult:
    a, b = extract_facts(original), extract_facts(rewrite)
    ak = {f.key(): f for f in a}
    bk = {f.key(): f for f in b}
    v: list[Violation] = []
    for k, f in ak.items():
        if k not in bk:
            v.append(Violation(f.kind, f"'{f.text}' is missing or changed in the reply", "deterministic"))
    for k, f in bk.items():
        if k not in ak:
            v.append(Violation(f.kind, f"'{f.text}' appears in the reply but not in the original", "deterministic"))
    v.extend(added_tone_check(original, rewrite))
    return InvarianceResult(passed=not v, violations=v, facts_checked=len(ak))


JUDGE_SYSTEM = """You check whether a rewritten workplace message preserves the meaning of the original.
Tone, warmth, formality, order and length may differ. Nothing else may.

Step 1. Split the rewrite into sentences, in order, copying each one exactly. For each sentence give:
- "role": "framing" only for a greeting, sign-off, heading or transition that makes no claim
  (e.g. "Hi team,", "Here's what happens next:"). Addressing the reader's own team by name is framing.
  Everything else is "content".
- "support": for content, the exact words of the original that say the same thing, copied verbatim.
  Join separate pieces with " ... ". If any part of the sentence goes beyond the original (an opinion,
  praise, thanks, reassurance, advice, an offer, a promise, a reason, who did something, or an implication),
  leave "support" empty.

Step 2. List violations for any fact, number, date, owner, decision, requirement, deadline or commitment in
the original that is missing, changed, softened into optional, or contradicted in the rewrite.

Respond with JSON only:
{"sentences": [{"text": "...", "role": "content", "support": "..."}],
 "violations": [{"kind": "...", "detail": "..."}]}"""

FRAMING_MAX_WORDS = 10


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", re.sub(r"[^\w'%$ ]+", " ", s)).strip()


def _support_found(support: str, original: str) -> bool:
    orig = _norm(original)
    parts = [_norm(p) for p in re.split(r"\.\.\.|…", support)]
    parts = [p for p in parts if p]
    return bool(parts) and all(p in orig for p in parts)


def judge_check(llm: LLM, original: str, rewrite: str) -> list[Violation]:
    """Ask the judge to back every reply sentence with a verbatim quote, then verify the quotes in code.

    A content sentence fails if the judge gives no quote, or a quote that is not in the original.
    "Framing" is only accepted for short sentences with no digits, so a claim cannot be waved through as framing.
    """
    if llm.name == "mock":
        return []
    raw = llm.complete(JUDGE_SYSTEM, f"<original>\n{original}\n</original>\n<rewrite>\n{rewrite}\n</rewrite>")
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("sentences"), list):
        return [Violation("judge", "Judge returned unreadable output; treated as a failure", "judge")]

    v: list[Violation] = []
    for item in data["sentences"]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        support = str(item.get("support", "") or "").strip()
        if not text:
            continue
        framing = (item.get("role") == "framing" and len(text.split()) <= FRAMING_MAX_WORDS
                   and not re.search(r"\d", text))
        if framing:
            continue
        if not support:
            v.append(Violation("unsupported", f"Not backed by the original: \"{text}\"", "judge"))
        elif not _support_found(support, original):
            v.append(Violation("unsupported",
                               f"Not backed by the original: \"{text}\" (quoted support \"{support}\" is not in the original)",
                               "judge"))
    for x in data.get("violations", []) or []:
        if isinstance(x, dict):
            v.append(Violation(x.get("kind", "meaning"), x.get("detail", ""), "judge"))
    return v


def check(llm: LLM, original: str, rewrite: str) -> InvarianceResult:
    r = deterministic_check(original, rewrite)
    jv = judge_check(llm, original, rewrite)
    r.violations.extend(jv)
    r.passed = not r.violations
    return r
