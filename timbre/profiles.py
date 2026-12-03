"""Team tone profiles and personal overrides."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

DIALS = ("warmth", "directness", "formality", "encouragement", "detail")
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "profiles" / "teams.yaml"


class Profile(BaseModel):
    key: str
    label: str
    warmth: int = Field(3, ge=1, le=5)
    directness: int = Field(3, ge=1, le=5)
    formality: int = Field(3, ge=1, le=5)
    encouragement: int = Field(3, ge=1, le=5)
    detail: int = Field(3, ge=1, le=5)

    def dials(self) -> dict[str, int]:
        return {d: getattr(self, d) for d in DIALS}


class PolicySet(BaseModel):
    dial_descriptions: dict[str, str]
    range: int = 1
    teams: dict[str, Profile]
    rules: list[str] = []

    def team(self, key: str) -> Profile:
        if key not in self.teams:
            raise KeyError(f"Unknown team '{key}'. Known: {', '.join(self.teams)}")
        return self.teams[key]

    def apply_override(self, key: str, override: dict[str, int] | None) -> Profile:
        """Return the team profile with a personal override, clamped to the allowed range."""
        base = self.team(key)
        if not override:
            return base
        values = base.dials()
        for dial, wanted in override.items():
            if dial not in DIALS:
                raise ValueError(f"Unknown dial '{dial}'")
            lo = max(1, values[dial] - self.range)
            hi = min(5, values[dial] + self.range)
            values[dial] = min(hi, max(lo, int(wanted)))
        return base.model_copy(update=values)


def load_policies(path: str | Path = DEFAULT_PATH) -> PolicySet:
    raw = yaml.safe_load(Path(path).read_text())
    teams = {
        k: Profile(key=k, label=v.get("label", k.title()), **{d: v[d] for d in DIALS if d in v})
        for k, v in raw["teams"].items()
    }
    return PolicySet(
        dial_descriptions=raw.get("dials", {}),
        range=raw.get("range", 1),
        teams=teams,
        rules=raw.get("rules", []),
    )
