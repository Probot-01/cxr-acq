"""Configuration: plain YAML files validated with pydantic (decision D-P0-1 in DECISIONS.md).

Every script loads its config with ``load_config(path, Model)``. Thresholds live in configs,
never in code (agent brief, rule 7).
"""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T", bound=BaseModel)


class BaseConfig(BaseModel):
    """Fields every run config has. Unknown keys are an error, so typos are caught."""

    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field(pattern="^(p1|p2|shared)$")
    experiment: str


class SplitConfig(BaseModel):
    """Master split (T1.A2): bucket = int(sha256(salt + subject_id)) mod 100."""

    model_config = ConfigDict(extra="forbid")
    salt: str
    buckets: dict[str, tuple[int, int]]  # split name -> inclusive bucket range


def load_config(path: str | Path, model: type[T]) -> T:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return model.model_validate(data)
