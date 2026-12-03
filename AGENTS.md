# Notes for coding agents

- Product rule above all: tone may change, facts may not. Any change to rendering must keep `tests/` green, especially the invariance tests.
- Never persist, log or return mood readings outside the current request, except the demo display in `/v1/chat`.
- Use `TIMBRE_PROVIDER=mock` for tests. Never commit `.env` or keys.
- Keep the deterministic invariance layer explainable: every violation must name the exact text that changed.
- Run `pytest` before every commit.
