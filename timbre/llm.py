"""LLM providers behind one small interface. `mock` needs no key and no network."""
from __future__ import annotations

import os
import re
from typing import Protocol


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str | None = None):
        import anthropic  # optional dependency

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    def complete(self, system: str, user: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=8000,  # covers default thinking plus the judge's per-sentence JSON
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


class OpenAILLM:
    name = "openai"

    def __init__(self, model: str | None = None):
        import openai  # optional dependency

        self.client = openai.OpenAI()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5")

    def complete(self, system: str, user: str) -> str:
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return (r.choices[0].message.content or "").strip()


class MockLLM:
    """Deterministic stand-in so the pipeline, UI and tests run offline.

    It restyles text with simple templates driven by the dials it finds in the
    system prompt. It is not meant to read well, only to exercise the plumbing.
    """

    name = "mock"

    def complete(self, system: str, user: str) -> str:
        text = _between(user, "<message>", "</message>") or user
        dials = {k: int(v) for k, v in re.findall(r"- (\w+): (\d)/5", system)}
        if not dials:
            return f"Here is an answer to your question: {text}"
        out = text.strip()
        if dials.get("warmth", 3) >= 4:
            out = "I want to make sure everyone hears this directly. " + out
        if dials.get("encouragement", 3) >= 5:
            out = "Here's the plan. " + out
        if dials.get("formality", 3) >= 4:
            out = "Hello team, " + out[0].lower() + out[1:] + " Regards."
        elif dials.get("formality", 3) <= 1:
            out = "Hey all! " + out
        return out


def _between(s: str, a: str, b: str) -> str | None:
    i, j = s.find(a), s.find(b)
    return s[i + len(a):j].strip() if i != -1 and j > i else None


def get_llm(provider: str | None = None) -> LLM:
    provider = (provider or os.getenv("TIMBRE_PROVIDER", "mock")).lower()
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "openai":
        return OpenAILLM()
    return MockLLM()
