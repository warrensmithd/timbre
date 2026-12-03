"""Summarize a bench/results-<date>.json file into bench/summary-<date>.md.

    python bench/summarize.py bench/results-2026-12-03.json
Prices come from config/prices.yaml; three illustrative price levels are always shown as well.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from timbre.metrics import cost, load_prices  # noqa: E402

STAGES = ("render", "judge", "retry_render", "retry_judge")
TOKENS = ("input_tokens", "output_tokens", "reasoning_tokens")
ILLUSTRATIVE = [("$0.25 / $1.25", 0.25, 1.25), ("$3 / $15", 3.0, 15.0), ("$15 / $75", 15.0, 75.0)]


def pct(vals: list[float], p: float) -> float | None:
    """Percentile with linear interpolation between closest ranks."""
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def avg(vals):
    v = [x for x in vals if x is not None]
    return sum(v) / len(v) if v else None


def f0(x):
    return "n/a" if x is None else f"{x:,.0f}"


def fs(ms):
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


def fc(x):
    return "n/a" if x is None else (f"${x:.4f}" if x < 1 else f"${x:,.2f}")


def main(path: str) -> None:
    data = json.loads(Path(path).read_text())
    msgs = data["messages"]
    replies, calls, request_errors = [], [], []
    for m in msgs:
        if m["error"] or not m["response"]:
            request_errors.append(m)
            continue
        for r in m["response"]["results"]:
            rep = {"run": m["run"], "scenario": m["scenario"], "drift": m["drift"], "team": r["team"],
                   "status": r["status"], **r["metrics"],
                   "drifted": m["drift"] == r["team"],
                   "violations": [v for a in r["attempts"] for v in a["invariance"]["violations"]]}
            replies.append(rep)
            for c in r["metrics"]["calls_detail"]:
                calls.append({**c, "run": m["run"], "status": r["status"]})

    n = len(replies)
    prices = load_prices()
    L = [f"# Timbre /v1/render benchmark, {data['date']}", ""]
    who = "the mock model" if data.get("provider") == "mock" else "one hosted model"
    L += [f"Model: {who}. {data['runs']} runs of 3 messages x 4 teams, each sent as written "
          f"and with the Sales draft's first date moved: {len(msgs)} requests, {n} replies, {len(calls)} model calls. "
          "Teams within a message are rendered one after another, not in parallel. "
          "Calls are not streamed, so time to first token was not measured. "
          "All token counts are the provider's own usage figures; reasoning tokens are part of output tokens.", ""]

    # -- tokens by stage
    L += ["## Tokens per reply, by stage", "",
          "Per reply, summed over that stage's calls. A stage's row covers only the replies that ran it.", "",
          "| Stage | Replies | Input avg | Input p90 | Output avg | Output p90 | Reasoning avg | Reasoning p90 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    per_stage = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for i, rep in enumerate(replies):
        for c in rep["calls_detail"]:
            for t in TOKENS:
                if c[t] is not None:
                    per_stage[c["stage"]][i][t] += c[t]
    for st in STAGES:
        rows = per_stage.get(st, {})
        cells = [f0(f(([x[t] for x in rows.values()]))) for t in TOKENS for f in (avg, lambda v: pct(v, .9))]
        L.append(f"| {st} | {len(rows)} | " + " | ".join(cells) + " |")
    cells = [f0(f([r[t] for r in replies])) for t in TOKENS for f in (avg, lambda v: pct(v, .9))]
    L += [f"| **all stages** | {n} | " + " | ".join(cells) + " |", ""]

    out_tok = sum(r["output_tokens"] or 0 for r in replies)
    reason_tok = sum(r["reasoning_tokens"] or 0 for r in replies)
    share = reason_tok / out_tok if out_tok else None
    by_stage_share = []
    for st in STAGES:
        o = sum(c["output_tokens"] or 0 for c in calls if c["stage"] == st)
        rr = sum(c["reasoning_tokens"] or 0 for c in calls if c["stage"] == st)
        if o:
            by_stage_share.append(f"{st} {rr / o:.0%}")
    L += [f"**Reasoning share of output tokens:** {share:.0%} overall ({', '.join(by_stage_share)})."
          if share is not None else "**Reasoning share of output tokens:** not reported.", ""]

    # -- calls and retries
    clean = [r for r in replies if not r["drifted"]]
    retried = [r for r in replies if any(c["attempt"] == 2 for c in r["calls_detail"])]
    L += ["## Calls and retries", "",
          "| Measure | All replies | Replies with no injected drift |", "| --- | --- | --- |",
          f"| Model calls per reply, average | {avg([r['calls'] for r in replies]):.2f} | "
          f"{avg([r['calls'] for r in clean]):.2f} |",
          f"| Retry rate | {len(retried) / n:.0%} ({len(retried)} of {n}) | "
          f"{sum(1 for r in clean if r in retried) / len(clean):.0%} ({sum(1 for r in clean if r in retried)} of {len(clean)}) |"]
    for s in ("passed", "repaired", "blocked"):
        L.append(f"| {s.capitalize()} | {sum(r['status'] == s for r in replies)} | {sum(r['status'] == s for r in clean)} |")
    L.append("")

    # -- latency
    first = [r["total_ms"] for r in replies if r["status"] == "passed"]
    again = [r["total_ms"] for r in replies if r["status"] != "passed"]
    wall = [m["response"]["metrics"]["message_wall_ms"] for m in msgs if m["response"]]
    L += ["## Latency", "",
          "| Measure | Count | p50 | p90 | Max |", "| --- | --- | --- | --- | --- |",
          f"| Per reply, all | {n} | {fs(pct([r['total_ms'] for r in replies], .5))} | "
          f"{fs(pct([r['total_ms'] for r in replies], .9))} | {fs(max(r['total_ms'] for r in replies))} |",
          f"| Per reply, passed first time | {len(first)} | {fs(pct(first, .5))} | {fs(pct(first, .9))} | "
          f"{fs(max(first) if first else None)} |",
          f"| Per reply, retried (repaired or blocked) | {len(again)} | {fs(pct(again, .5))} | {fs(pct(again, .9))} | "
          f"{fs(max(again) if again else None)} |",
          f"| Per message, 4 teams (server wall time) | {len(wall)} | {fs(pct(wall, .5))} | {fs(pct(wall, .9))} | "
          f"{fs(max(wall) if wall else None)} |"]
    for st in STAGES:
        ms = [c["ms"] for c in calls if c["stage"] == st]
        if ms:
            L.append(f"| Per call, {st} | {len(ms)} | {fs(pct(ms, .5))} | {fs(pct(ms, .9))} | {fs(max(ms))} |")
    L.append("")

    # -- cost
    def reply_cost(r, pr):
        return cost(r, pr)

    def msg_costs(pr):
        by_msg = defaultdict(list)
        for r in replies:
            by_msg[(r["run"], r["scenario"], r["drift"])].append(reply_cost(r, pr))
        return [None if any(c is None for c in v) else sum(v) for v in by_msg.values()]

    levels = [("Configured (config/prices.yaml)", prices)] + [
        (f"Illustrative {name} per 1M input / output", {"input_per_1m": i, "output_per_1m": o, "reasoning_per_1m": None})
        for name, i, o in ILLUSTRATIVE]
    L += ["## Cost", "",
          "Reasoning tokens are priced at the reasoning rate when one is configured, otherwise at the output rate. "
          "The illustrative levels price reasoning as output.", "",
          "| Price level | Per reply, avg | Per reply, p90 | Per 4-team message, avg | Per 4-team message, p90 |",
          "| --- | --- | --- | --- | --- |"]
    for name, pr in levels:
        rc = [reply_cost(r, pr) for r in replies]
        mc = msg_costs(pr)
        if any(c is None for c in rc):
            L.append(f"| {name} | not set | not set | not set | not set |")
        else:
            L.append(f"| {name} | {fc(avg(rc))} | {fc(pct(rc, .9))} | {fc(avg(mc))} | {fc(pct(mc, .9))} |")
    L.append("")

    # -- variance across runs
    L += ["## Variance across runs", "",
          "| Run | Replies | Calls/reply | Retry rate | Blocked | Tokens/reply avg | Reply p50 | Message p50 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for run in sorted({r["run"] for r in replies}):
        rr = [r for r in replies if r["run"] == run]
        tot = [(r["input_tokens"] or 0) + (r["output_tokens"] or 0) for r in rr]
        w = [m["response"]["metrics"]["message_wall_ms"] for m in msgs if m["run"] == run and m["response"]]
        L.append(f"| {run} | {len(rr)} | {avg([r['calls'] for r in rr]):.2f} | "
                 f"{sum(1 for r in rr if r in retried) / len(rr):.0%} | {sum(r['status'] == 'blocked' for r in rr)} | "
                 f"{f0(avg(tot))} | {fs(pct([r['total_ms'] for r in rr], .5))} | {fs(pct(w, .5))} |")
    L.append("")

    # -- anything odd
    call_errors = [c for c in calls if c.get("error")]
    blocked = [r for r in replies if r["status"] == "blocked"]
    unreadable = sum(1 for r in replies for v in r["violations"] if "unreadable" in v["detail"])
    cached = sum((c["cache_read_tokens"] or 0) + (c["cache_write_tokens"] or 0) for c in calls)
    L += ["## Anything odd", "",
          f"- Failed requests: {len(request_errors)}. Failed model calls (timeouts, rate limits, other errors): "
          f"{len(call_errors)}." + "".join(f"\n  - {c['stage']} / {c['team']}: {c['error']}" for c in call_errors),
          f"- Judge output that could not be read: {unreadable}.",
          f"- Cached tokens read or written: {cached:,} (no prompt caching is configured).",
          "- The SDK retries rate-limit and server errors itself (default 2 retries). Those retries are inside a "
          "call's time and are not counted as separate calls.",
          f"- Blocked replies: {len(blocked)}."]
    for r in blocked:
        drift = "with the Sales date moved" if r["drift"] else "as written"
        L.append(f"  - Run {r['run']}, {r['scenario']} ({drift}), {r['team']}.")
    slow = sorted(replies, key=lambda r: -r["total_ms"])[:3]
    L.append("- Slowest replies: " + "; ".join(
        f"{fs(r['total_ms'])} (run {r['run']}, {r['scenario']}, {r['team']}, {r['status']}, {r['calls']} calls)"
        for r in slow) + ".")
    L.append("")

    out = Path(path).with_name(Path(path).name.replace("results-", "summary-")).with_suffix(".md")
    out.write_text("\n".join(L))
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
