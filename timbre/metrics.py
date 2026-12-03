"""Cost and latency measurement for model calls. Measures only: it never changes what is sent or returned.

Every model call made through `MeteredLLM` is recorded with its stage, team, scenario and attempt, the
token counts the provider reports in its usage field, and its wall-clock time. Nothing here estimates
tokens: a count the provider does not report is recorded as None.

Records hold counts and timings only, never message text or mood readings.
"""
from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Usage:
    """Token counts as the provider reported them. None = not reported by this provider."""

    input_tokens: int | None = None
    output_tokens: int | None = None  # inclusive of reasoning tokens where the provider bills them as output
    reasoning_tokens: int | None = None  # the part of output_tokens spent on reasoning/thinking
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None


@dataclass
class CallRecord:
    stage: str  # render | judge | retry_render | retry_judge | other
    team: str | None
    scenario: str | None
    attempt: int | None
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    ms: float
    ttft_ms: float | None = None  # time to first token; None because calls are not streamed
    error: str | None = None


@dataclass
class Meter:
    calls: list[CallRecord] = field(default_factory=list)

    def summary(self) -> dict:
        def total(attr: str) -> int | None:
            vals = [getattr(c, attr) for c in self.calls]
            return None if any(v is None for v in vals) or not vals else sum(vals)

        return {
            "calls": len(self.calls),
            "input_tokens": total("input_tokens"),
            "output_tokens": total("output_tokens"),
            "reasoning_tokens": total("reasoning_tokens"),
            "cache_read_tokens": total("cache_read_tokens"),
            "cache_write_tokens": total("cache_write_tokens"),
            "model_ms": round(sum(c.ms for c in self.calls), 1),
        }


_meter: contextvars.ContextVar[Meter | None] = contextvars.ContextVar("timbre_meter", default=None)
_tags: contextvars.ContextVar[dict] = contextvars.ContextVar("timbre_tags", default={})


@contextmanager
def metering(meter: Meter):
    """Send every metered call made inside this block to `meter`."""
    token = _meter.set(meter)
    try:
        yield meter
    finally:
        _meter.reset(token)


@contextmanager
def tags(**kw):
    """Label the calls made inside this block (stage, team, scenario, attempt)."""
    token = _tags.set({**_tags.get(), **kw})
    try:
        yield
    finally:
        _tags.reset(token)


class MeteredLLM:
    """Wraps a provider. `complete` behaves exactly like the wrapped provider's; it also records the call."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    def complete(self, system: str, user: str) -> str:
        t = _tags.get()
        start = time.perf_counter()
        usage, error = Usage(), None
        try:
            text, usage = self.inner.complete_with_usage(system, user)
            return text
        except Exception as e:  # recorded, then re-raised unchanged
            error = f"{type(e).__name__}: {e}"[:300]
            raise
        finally:
            meter = _meter.get()
            if meter is not None:
                meter.calls.append(CallRecord(
                    stage=t.get("stage", "other"), team=t.get("team"), scenario=t.get("scenario"),
                    attempt=t.get("attempt"), ms=round((time.perf_counter() - start) * 1000, 1),
                    error=error, **asdict(usage or Usage())))


# ---- prices -------------------------------------------------------------------------------------

PRICES_FILE = Path(__file__).resolve().parent.parent / "config" / "prices.yaml"


def load_prices(path: Path | None = None) -> dict:
    """Prices per 1M tokens from config. Missing values stay None and no cost is computed for them."""
    p = Path(path or PRICES_FILE)
    data = yaml.safe_load(p.read_text()) if p.exists() else {}
    return {k: (data or {}).get(k) for k in ("input_per_1m", "output_per_1m", "reasoning_per_1m")}


def cost(usage: dict, prices: dict) -> float | None:
    """Cost of a usage total. Reasoning tokens are part of output tokens; they are priced at the reasoning
    rate when one is set, otherwise at the output rate. Cache read/write tokens are priced as input."""
    pin, pout, preason = prices.get("input_per_1m"), prices.get("output_per_1m"), prices.get("reasoning_per_1m")
    if pin is None or pout is None or usage.get("input_tokens") is None or usage.get("output_tokens") is None:
        return None
    preason = pout if preason is None else preason
    inp = usage["input_tokens"] + (usage.get("cache_read_tokens") or 0) + (usage.get("cache_write_tokens") or 0)
    reasoning = usage.get("reasoning_tokens") or 0
    visible = usage["output_tokens"] - reasoning
    return (inp * pin + visible * pout + reasoning * preason) / 1_000_000
