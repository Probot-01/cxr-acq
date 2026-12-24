"""Pre-registration file (contract C15, ``prereg.yaml``): the Paper 2 evaluation section.

The evaluation scripts of phase P5 (T5.A1, T5.A2) take every threshold, level, margin and
seed from this file and from nowhere else (task T4.J1, acceptance criterion). Script configs
only name input and output paths; their models forbid any other key.

Layout read here (other top-level sections, such as ``paper1``, are owned by other code and
are passed through unchecked)::

    code_commit: <git sha the confirmatory runs must use>
    split_hash: <sha256 of the master split>
    paper2:
      seed: 0
      alphas: [0.1, 0.05]
      primary_alpha: 0.1
      methods: [{id: ours, score: margin}, {id: B2.0, score: delta_s}, ...]
      strata: ["PA>PA", "AP>AP", "PA>AP", "AP>PA"]
      ...  (see Paper2Prereg below)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

POPULATIONS = ("C1", "C2")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MethodSpec(_Strict):
    """One method compared in E2.2 to E2.4.

    ``score`` says how a continuous change score is read from its C13 rows, for the matched
    operating point of E2.3: ``margin`` = distance outside [q_lo - Q_k, q_hi + Q_k];
    ``delta_s`` = the raw score difference; ``none`` = decisions only (cannot be re-thresholded).
    """

    id: str
    label: str | None = None
    score: Literal["margin", "delta_s", "none"]


class BoundSpec(_Strict):
    alpha: float = Field(gt=0, lt=1)
    max_upper_bound: float = Field(gt=0, le=1)


class E22Spec(_Strict):
    """E2.2 / H2.2: per-stratum false-change rate on test stable pairs."""

    populations: list[Literal["C1", "C2", "C1+C2"]]
    cp_confidence: float = Field(gt=0, lt=1)
    bounds: list[BoundSpec]  # H2.2: upper CP bound must stay <= max_upper_bound in every stratum


class E23Spec(_Strict):
    """E2.3 / H2.3: detection of real change at a matched false-change rate."""

    benchmarks: list[str] = Field(min_length=1)
    primary_benchmark: str
    reference_method: str
    comparators: list[str] = Field(min_length=1)
    ni_margin: float = Field(ge=0, lt=1)
    familywise_alpha: float = Field(gt=0, lt=1)
    bootstrap_n: int = Field(ge=100)
    ci_level: float = Field(gt=0, lt=1)
    risk_coverage_points: int = Field(ge=2)

    @model_validator(mode="after")
    def _primary_listed(self):
        if self.primary_benchmark not in self.benchmarks:
            raise ValueError("primary_benchmark must be one of benchmarks")
        return self


class E24Spec(_Strict):
    """E2.4 / H2.4: transfer to external cohorts (PadChest; CheXpert Plus order-only check)."""

    method: str
    strata: list[str] = Field(min_length=1)
    tolerance_without_recal: float = Field(ge=0, lt=1)  # H2.4: worst stratum <= alpha + tolerance
    criterion: Literal["point", "upper_bound"]
    cp_confidence: float = Field(gt=0, lt=1)


class E28Spec(_Strict):
    """E2.8 / H2.6, H2.7: change graph on test (T5.A3) and its edge ablation (T6.A4).

    Model settings (hidden size, epochs, edge types) are frozen in the T4.A4 checkpoints, whose folder
    and graph-config SHA-256 are named here; the keep rule's parameters are fixed here.
    """

    models: list[str] = Field(min_length=2)
    candidates: list[str] = Field(min_length=1)        # graph models that can be kept (C, D)
    base: str = "A"                                   # independent per-node model
    rule_model: str = "B"                             # fixed neighbour-mean aggregation
    control: str = "control"                          # parameter-matched no-edge control
    seeds: list[int] = Field(min_length=1)
    seed_aggregation: Literal["mean_prob", "seed0"]
    benchmarks: list[str] = Field(min_length=1)       # expert-labelled test sets
    keep_rule_labels: Literal["pooled", "primary"] = "pooled"  # benchmarks pooled, or e2_3.primary_benchmark only
    recall_tolerance: float = Field(ge=0, lt=1)       # worse/improved recall within this of A
    beat_b: Literal["ci", "point"]
    gain_metrics: list[Literal["fpr", "macro_f1"]] = Field(min_length=1)
    bootstrap_n: int = Field(ge=100)
    ci_level: float = Field(gt=0, lt=1)
    graph_config_sha256: str = Field(min_length=8)
    checkpoints_dir: str
    edge_types: list[str] = Field(min_length=1)
    temporal: bool = True

    @model_validator(mode="after")
    def _named(self):
        for m in [*self.candidates, self.base, self.rule_model, self.control]:
            if m not in self.models:
                raise ValueError(f"e2_8: model {m!r} is not in models")
        return self


class E25Spec(_Strict):
    """E2.5 (H2.5): N3 cue-descriptor AUROC and N5 claim flag rate / enrichment (T6.A1)."""

    method: str = "ours"                              # C13 decisions whose C(x) the claims are checked against
    auroc_threshold: float = Field(0.7, gt=0.5, lt=1)  # H2.5: AUROC > 0.7
    auroc_criterion: Literal["point", "ci"] = "point"  # point estimate, or lower CI bound, above the threshold
    zone_rule: Literal["all", "any"] = "all"           # zone-unspecified claim: inside C(x) in all / any zone
    benchmark: str = "ms_cxr_t"                        # expert labels for the enrichment
    bootstrap_n: int = Field(ge=100)
    ci_level: float = Field(gt=0, lt=1)


class Paper2Prereg(_Strict):
    seed: int = Field(ge=0)
    alphas: list[float] = Field(min_length=1)
    primary_alpha: float
    methods: list[MethodSpec] = Field(min_length=1)
    strata: list[str] = Field(min_length=1)  # view transitions, written "v0>v1"
    cross_posture: bool
    fcr_denominator: Literal["all", "decided"]  # are indeterminate rows in the denominator?
    e2_2: E22Spec
    e2_3: E23Spec
    e2_4: E24Spec
    e2_5: E25Spec | None = None  # T6.A1; required for a confirmatory E2.5 run
    e2_8: E28Spec | None = None  # change graph; absent if G0 failed and the graph was dropped

    @model_validator(mode="after")
    def _consistent(self):
        ids = [m.id for m in self.methods]
        if len(set(ids)) != len(ids):
            raise ValueError("method ids must be unique")
        if self.primary_alpha not in self.alphas:
            raise ValueError("primary_alpha must be one of alphas")
        for a in self.alphas:
            if not 0 < a < 1:
                raise ValueError(f"alpha {a} not in (0, 1)")
        missing = {b.alpha for b in self.e2_2.bounds} ^ set(self.alphas)
        if missing:
            raise ValueError(f"e2_2.bounds must give one bound per alpha; mismatch at {sorted(missing)}")
        named = [self.e2_3.reference_method, *self.e2_3.comparators, self.e2_4.method]
        for m in named + ([self.e2_5.method] if self.e2_5 else []):
            if m not in ids:
                raise ValueError(f"method {m!r} named in e2_3/e2_4/e2_5 is not in methods")
        return self

    def method(self, mid: str) -> MethodSpec:
        for m in self.methods:
            if m.id == mid:
                return m
        raise KeyError(mid)

    def bound_for(self, alpha: float) -> float:
        return next(b.max_upper_bound for b in self.e2_2.bounds if b.alpha == alpha)


class Prereg(BaseModel):
    """Whole prereg.yaml; only the Paper 2 section and the shared header are checked here."""

    model_config = ConfigDict(extra="allow", frozen=True)
    code_commit: str = Field(min_length=4)
    split_hash: str = Field(min_length=8)
    paper2: Paper2Prereg


def load_prereg(path: str | Path) -> tuple[Prereg, str]:
    """Read and validate prereg.yaml. Returns (model, sha256 of the file bytes)."""
    raw = Path(path).read_bytes()
    data = yaml.safe_load(raw) or {}
    return Prereg.model_validate(data), hashlib.sha256(raw).hexdigest()
