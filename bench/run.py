"""Benchmark /v1/render: 3 sample messages x 4 teams, as written and with the Sales date moved, N runs.

Start the server yourself with the provider you want to measure, then:
    python bench/run.py --runs 3 --url http://127.0.0.1:8000
Writes bench/results-<date>.json. Summarize with bench/summarize.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scenarios = yaml.safe_load((ROOT / "demo" / "scenarios.yaml").read_text())
    date = dt.date.today().isoformat()
    out = Path(args.out or ROOT / "bench" / f"results-{date}.json")
    data = {"date": date, "runs": args.runs, "url": args.url, "messages": []}

    with httpx.Client(timeout=900) as client:
        provider = client.get(f"{args.url}/v1/config").json()["provider"]
        data["provider"] = "mock" if provider == "mock" else "hosted model"  # no vendor names in results
        for run in range(1, args.runs + 1):
            for s in scenarios:
                for drift in (None, "sales"):
                    t0 = time.perf_counter()
                    error, body = None, None
                    try:
                        r = client.post(f"{args.url}/v1/render", json={
                            "message": s["message"], "inject_drift_for": drift, "scenario": s["title"]})
                        r.raise_for_status()
                        body = r.json()
                        body["provider"] = data["provider"]
                    except Exception as e:  # recorded so a failed request shows in the summary
                        error = f"{type(e).__name__}: {e}"[:300]
                    data["messages"].append({
                        "run": run, "scenario": s["title"], "drift": drift, "error": error,
                        "client_ms": round((time.perf_counter() - t0) * 1000, 1), "response": body})
                    status = error or ", ".join(f'{x["team"]}={x["status"]}' for x in body["results"])
                    print(f"run {run} | {s['title']} | drift={drift} | {status}", flush=True)
                    out.write_text(json.dumps(data, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
