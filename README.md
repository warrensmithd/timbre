# Timbre

An affect policy layer for workplace chatbots. Leaders set how an assistant sounds for each team. Each person can adjust their own setting within limits. **Tone changes by audience. Facts never do.**

Same note, different instrument: that is timbre.

## What the demo shows

One VP message rendered for Engineering, Sales, Marketing and Creative, side by side. Each team has five dials: warmth, directness, formality, encouragement and detail. Every rewrite passes through an invariance gate that compares its dates, numbers, owners and commitments with the original. A rewrite that changed a fact is sent back for repair. If repair fails, the original wording goes out instead.

The "Simulate a bad rewrite" switch moves one date or number in a team's first draft so you can watch the gate catch it.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,anthropic]"      # or ".[dev,openai]"
cp .env.example .env                   # set TIMBRE_PROVIDER and your key
set -a && source .env && set +a
uvicorn timbre.server:app --reload
# open http://localhost:8000
```

`TIMBRE_PROVIDER=mock` runs fully offline with template rewrites. Use it for tests and UI work, not for judging tone.

```bash
pytest
```

## How a reply is made

1. **Mood read** (chat only): classifies the person's message as neutral, frustrated, confused or worried. Session only.
2. **Neutral draft**: the model answers plainly.
3. **Tone renderer**: restyles the draft using the team profile plus any personal override.
4. **Invariance gate**: a deterministic fact comparison, plus an LLM judge for owners, decisions and commitments when a real provider is set.
5. **Repair or block**: one retry with the violations as feedback, then fall back to the neutral wording.

## Layout

| Path | Purpose |
| --- | --- |
| `profiles/teams.yaml` | Team dials, override range and fixed rules |
| `timbre/profiles.py` | Profile loading and clamped personal overrides |
| `timbre/renderer.py` | Builds the style prompt and rewrites |
| `timbre/invariance.py` | Fact extraction, comparison and LLM judge |
| `timbre/mood.py` | In-session mood read |
| `timbre/pipeline.py` | Orchestration, repair loop, demo drift helper |
| `timbre/server.py` | API: `/v1/config`, `/v1/render`, `/v1/chat` |
| `timbre/static/index.html` | Side-by-side demo |
| `demo/scenarios.yaml` | Fictional sample messages |

## Guardrails

These are product requirements, not suggestions.

- Tone changes wording only. Facts, dates, numbers, owners, decisions and deadlines are fixed.
- Mood readings are never stored, logged, reported to managers or aggregated.
- Text only. No voice, face or other biometric analysis (EU AI Act, Article 5(1)(f)).
- People can see which profile shaped a reply.
- No negative emotions as dials: no anger, sarcasm or guilt.

## Next

- Eval set: 200 leader-to-team messages, each rendered for 4 profiles and rated by people from those teams
- Baseline comparison against a plain per-team system prompt
- Personal override UI
- SDK mode: drop-in wrapper for existing Anthropic and OpenAI clients
