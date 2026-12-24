"""E2.0 feasibility counts and the GO / NARROW / STOP-reframe decision (task T3.A1).

Counts are taken on fit, val and cal patients only (Document 2, Section 6.9). The decision is
a pure function of the counts table, the thresholds in ``configs/paper2/feasibility.yaml``
and the N2 precision from the T2.A2 audit, so it "follows mechanically from the table".

Benchmark changed pairs (MS-CXR-T, Chest ImaGenome gold) have no contract: they arrive as a
CSV made on the approved machine with columns ``source, pair_key, v0, v1`` (optional ``o0,
o1``), one row per pair and finding. Only their view transitions are counted here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cxr.paper2.pairs import MATCHED, MISMATCHED, TRANSITIONS, mask_ok, posture_transition, transition

BENCH_SOURCES = ("MS-CXR-T", "ImaGenome-gold")
BENCH_COLUMNS = ("source", "pair_key", "v0", "v1")
OUTCOMES = ("GO", "NARROW", "STOP-reframe", "UNRESOLVED")
COUNT_COLUMNS = ["source", "transition", "posture", "n_pairs", "n_patients", "n_labels"]


class FeasibilityThresholds(BaseModel):
    """Thresholds of Document 2, Section 6.9 (pairs = distinct C2 pair ids)."""

    model_config = ConfigDict(extra="forbid")
    c2_matched_min: int = Field(ge=0)
    c2_mismatched_min: int = Field(ge=0)
    mscxrt_mismatched_min: int = Field(ge=0)
    c2_overall_min: int = Field(ge=0)
    n2_precision_min: float = Field(ge=0, le=1)


def _count(df: pd.DataFrame, source: str, key: str = "pair_id", by_posture: bool = True) -> pd.DataFrame:
    """Counts per transition (all four always present) and, if asked, per posture transition."""
    rows = []
    for k in (*TRANSITIONS, "ALL"):
        g = df if k == "ALL" else df[df["transition"] == k]
        rows.append(_row(g, source, k, "all", key))
        if by_posture and k != "ALL" and "posture" in g:
            for p, gp in g[g["posture"] != "unknown"].groupby("posture", sort=True):
                rows.append(_row(gp, source, k, p, key))
    return pd.DataFrame(rows, columns=COUNT_COLUMNS)


def _row(g: pd.DataFrame, source: str, k: str, posture: str, key: str) -> dict:
    n_pat = g["subject_id"].nunique() if "subject_id" in g else pd.NA
    return {"source": source, "transition": k, "posture": posture, "n_pairs": int(g[key].nunique()),
            "n_patients": n_pat, "n_labels": int(len(g))}


def check_benchmark(bench: pd.DataFrame) -> pd.DataFrame:
    """Validate the benchmark-pairs CSV and add ``transition`` / ``posture``."""
    missing = [c for c in BENCH_COLUMNS if c not in bench.columns]
    if missing:
        raise ValueError(f"benchmark pairs table lacks columns {missing}")
    bad = set(bench["source"]) - set(BENCH_SOURCES)
    if bad:
        raise ValueError(f"unknown benchmark source(s) {sorted(bad)}; expected {BENCH_SOURCES}")
    out = bench.copy()
    out["transition"] = transition(out["v0"], out["v1"])
    if {"o0", "o1"} <= set(out.columns):
        out["posture"] = posture_transition(out["o0"], out["o1"])
    return out


def counts_table(c1: pd.DataFrame, c2: pd.DataFrame, bench: pd.DataFrame | None) -> pd.DataFrame:
    """Contract-free counts table (reports/tables/e2_0_counts.csv).

    Inputs: ``c1`` from :func:`cxr.paper2.pairs.c1_frame`, ``c2`` from ``c2_frame``, ``bench``
    from :func:`check_benchmark` or None. Output: one row per (source, transition, posture)
    with n_pairs (distinct pairs), n_patients, n_labels (rows: pair x finding x zone for C2).
    A missing benchmark source gives rows with n_pairs = NA, never 0.
    """
    parts = [_count(c1, "C1"), _count(c2, "C2")]
    for src in BENCH_SOURCES:
        if bench is not None and (bench["source"] == src).any():
            parts.append(_count(bench[bench["source"] == src], src, key="pair_key"))
        else:
            na = pd.DataFrame({"source": src, "transition": [*TRANSITIONS, "ALL"], "posture": "all",
                               "n_pairs": pd.NA, "n_patients": pd.NA, "n_labels": pd.NA})
            parts.append(na)
    return pd.concat(parts, ignore_index=True)[COUNT_COLUMNS]


def quality_table(c1: pd.DataFrame, c2: pd.DataFrame, zones: pd.DataFrame | None,
                  c1_zones: list[str]) -> pd.DataFrame:
    """View and posture missingness per population, and the mask pass rate.

    Missingness is over pairs (C1 retakes, distinct C2 pairs). The C2 mask pass rate is over
    labels (pair, finding, zone); the C1 rate is over retake x ``c1_zones``. Without C07 the
    mask rows are NA.
    """
    rows = []
    for pop, df in (("C1", c1), ("C2", c2.drop_duplicates("pair_id"))):
        n = len(df)
        for metric, flag in (("view_unknown", df["transition"].eq("unknown")),
                             ("view_not_pa_ap", df["transition"].eq("other")),
                             ("posture_unknown", df["posture"].eq("unknown"))):
            rows.append({"population": pop, "metric": metric, "numerator": int(flag.sum()), "denominator": n})
    if zones is None:
        for pop in ("C1", "C2"):
            rows.append({"population": pop, "metric": "mask_pass", "numerator": pd.NA, "denominator": pd.NA})
    else:
        c1z = c1.assign(_k=1).merge(pd.DataFrame({"zone": c1_zones, "_k": 1}), on="_k").drop(columns="_k")
        for pop, df in (("C1", c1z), ("C2", c2)):
            rows.append({"population": pop, "metric": "mask_pass", "numerator": int(mask_ok(df, zones).sum()),
                         "denominator": len(df)})
    out = pd.DataFrame(rows)
    num = pd.to_numeric(out["numerator"], errors="coerce")
    den = pd.to_numeric(out["denominator"], errors="coerce")
    out["rate"] = (num / den.where(den > 0)).astype(float)
    return out


@dataclass
class Decision:
    """Outcome of the E2.0 rule with the reasons that led to it."""

    outcome: str
    reasons: list[str] = field(default_factory=list)
    provisional: bool = False


def _n(counts: pd.DataFrame, source: str, k: str) -> float:
    r = counts[(counts["source"] == source) & (counts["transition"] == k) & (counts["posture"] == "all")]
    v = r["n_pairs"].iloc[0] if len(r) else pd.NA
    return float("nan") if pd.isna(v) else float(v)


def decide(counts: pd.DataFrame, th: FeasibilityThresholds, n2_precision: float | None) -> Decision:
    """Apply the Section 6.9 rule in order: STOP-reframe, then NARROW, then GO.

    * STOP-reframe if C2 has fewer than ``c2_overall_min`` pairs or N2 precision < ``n2_precision_min``.
    * NARROW if any mismatched C2 stratum has fewer than ``c2_mismatched_min`` pairs.
    * GO if every matched C2 stratum has >= ``c2_matched_min``, every mismatched >= ``c2_mismatched_min``
      and MS-CXR-T has >= ``mscxrt_mismatched_min`` pairs in each mismatched transition.
    * UNRESOLVED if none of the three applies (the plan does not cover the case); the reasons
      name the failing conditions so the team can decide at G-P3.
    Without N2 precision the decision is marked provisional.
    """
    reasons: list[str] = []
    provisional = n2_precision is None
    if provisional:
        reasons.append("N2 precision not available yet: decision is provisional until the T2.A2 audit")
    overall = _n(counts, "C2", "ALL")
    if overall < th.c2_overall_min:
        return Decision("STOP-reframe", reasons + [f"C2 overall {overall:.0f} < {th.c2_overall_min}"], provisional)
    if n2_precision is not None and n2_precision < th.n2_precision_min:
        return Decision("STOP-reframe", reasons + [f"N2 precision {n2_precision:.3f} < {th.n2_precision_min}"],
                        provisional)
    low_mm = [k for k in MISMATCHED if not _n(counts, "C2", k) >= th.c2_mismatched_min]
    if low_mm:
        msg = ", ".join(f"{k}={_n(counts, 'C2', k):.0f}" for k in low_mm)
        return Decision("NARROW", reasons + [f"mismatched C2 below {th.c2_mismatched_min}: {msg}"], provisional)
    fails = [f"C2 {k}={_n(counts, 'C2', k):.0f} < {th.c2_matched_min}" for k in MATCHED
             if not _n(counts, "C2", k) >= th.c2_matched_min]
    for k in MISMATCHED:
        v = _n(counts, "MS-CXR-T", k)
        if not v >= th.mscxrt_mismatched_min:
            fails.append(f"MS-CXR-T {k}={'missing' if v != v else f'{v:.0f}'} < {th.mscxrt_mismatched_min}")
    if not fails:
        return Decision("GO", reasons + ["all GO conditions hold"], provisional)
    return Decision("UNRESOLVED", reasons + ["no rule of Section 6.9 applies; failing GO conditions: "
                                             + "; ".join(fails)], provisional)


def decision_markdown(d: Decision, counts: pd.DataFrame, th: FeasibilityThresholds, run_id: str,
                      n2_precision: float | None, date: str) -> str:
    """DECISIONS.md entry text for the E2.0 outcome, with the counts it was computed from."""
    main = counts[(counts["posture"] == "all")].pivot(index="transition", columns="source", values="n_pairs")
    main = main.reindex([*TRANSITIONS, "ALL"])
    lines = [f"## D-P3-E2.0 ({date}) Paper 2 feasibility: {d.outcome}{' (provisional)' if d.provisional else ''}",
             f"Run `{run_id}`; thresholds {th.model_dump()}; N2 precision "
             f"{'not available' if n2_precision is None else f'{n2_precision:.3f}'}.",
             "", "| transition | " + " | ".join(main.columns) + " |",
             "|---|" + "---|" * len(main.columns)]
    for k, r in main.iterrows():
        lines.append(f"| {k} | " + " | ".join("NA" if pd.isna(v) else str(int(v)) for v in r) + " |")
    lines += ["", "Reasons: " + "; ".join(d.reasons) + ".", "Sign-off: Saad, mentor (pending).", ""]
    return "\n".join(lines)


class FeasibilityConfig(BaseModel):
    """configs/paper2/feasibility.yaml (T3.A1). Optional inputs may be null until they exist."""

    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field("p2", pattern="^p2$")
    experiment: str = "E2.0"
    splits: list[str]
    images: str
    pairs: str
    retakes: str
    split: str
    stable_pairs: str
    zones: str | None = None
    benchmark_pairs: str | None = None
    n2_precision: float | None = Field(None, ge=0, le=1)
    c1_zones: list[str]
    thresholds: FeasibilityThresholds
    out_counts: str
    out_quality: str
    out_decision: str
