"""HTTP API and demo UI.

Run:  uvicorn timbre.server:app --reload
Then open http://localhost:8000
"""
from __future__ import annotations

import time
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import pipeline
from .llm import get_llm
from .profiles import load_policies

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Timbre", version="0.1.0")
policies = load_policies()
llm = get_llm()


class RenderIn(BaseModel):
    message: str
    teams: list[str] | None = None
    inject_drift_for: str | None = None
    scenario: str | None = None  # label for metrics only


class ChatIn(BaseModel):
    team: str
    message: str
    context: str = ""
    override: dict[str, int] | None = None


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/v1/config")
def config():
    scen = yaml.safe_load((ROOT.parent / "demo" / "scenarios.yaml").read_text())
    return {
        "provider": llm.name,
        "dials": policies.dial_descriptions,
        "teams": {k: {"label": p.label, **p.dials()} for k, p in policies.teams.items()},
        "scenarios": scen,
    }


@app.post("/v1/render")
def render(body: RenderIn):
    start = time.perf_counter()
    try:
        out = pipeline.render_all(llm, policies, body.message, body.teams, body.inject_drift_for, body.scenario)
    except KeyError as e:
        raise HTTPException(400, str(e))
    wall_ms = round((time.perf_counter() - start) * 1000, 1)
    return {"provider": llm.name, "results": [r.as_dict() for r in out],
            "metrics": {"message_wall_ms": wall_ms, "teams": len(out), "teams_rendered": "sequential"}}


@app.post("/v1/chat")
def chat(body: ChatIn):
    try:
        return pipeline.chat(llm, policies, body.team, body.message, body.context, body.override)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))
