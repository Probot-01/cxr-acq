"""E2.1 measurement of acquisition-only pseudo-change and E2.0b TAIX-Ray check (task T3.A2).

Definitions (Document 2, Section 6.3; Document 3, T3.A2):
* delta_s(f, r) = clip(logit p0_{f,r}(x1)) - clip(logit p0_{f,r}(x0)), logits from C09 of the
  frozen scorer; clip bounds from the config.
* Per (population, finding, zone, transition): median, 5th and 95th percentiles with
  patient-cluster bootstrap CIs.
* Per mismatched transition a>b: compared with the matched stratum of the same current view
  (b>b): median shift, ratio of central 90% widths (p95 - p5), and whether the mismatched median
  lies inside the matched central 80% band (p10, p90).
* Per (population, finding): within-patient permutation test of transition labels; Holm across
  findings within a population.
* Reframing rule: conditioning is NOT justified if, for every evaluable cell, the mismatched
  median is inside the matched band AND the width ratio is below the threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cxr.paper2.pairs import MISMATCHED
from cxr.stats.bootstrap import cluster_bootstrap, holm, permutation_pvalue

KEYS = ["population", "finding", "zone", "transition"]


class MeasureSettings(BaseModel):
    """Statistical settings of E2.1 and E2.0b (all thresholds from config)."""

    model_config = ConfigDict(extra="forbid")
    logit_clip: tuple[float, float]
    n_boot: int = Field(ge=1)
    n_perm: int = Field(ge=1)
    ci: float = Field(gt=0, lt=1)
    min_n: int = Field(ge=2)
    band: tuple[float, float]
    width_quantiles: tuple[float, float]
    width_ratio_max: float = Field(gt=0)
    taix_rho_min: float


class MeasureConfig(BaseModel):
    """configs/paper2/measure.yaml (T3.A2)."""

    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field("p2", pattern="^p2$")
    experiment: str = "E2.1"
    scorer_version: str
    splits: list[str]
    images: str
    pairs: str
    retakes: str
    split: str
    stable_pairs: str
    scores: str
    taix: str | None = None
    settings: MeasureSettings
    out_table: str
    out_comparisons: str
    out_taix: str
    fig_dir: str | None = None


def delta_table(pairs: pd.DataFrame, scores: pd.DataFrame, clip: tuple[float, float],
                scorer_version: str) -> pd.DataFrame:
    """Add delta_s to pair rows; C1 rows (no finding/zone) are expanded to every scored (f, r).

    Inputs: rows from ``c1_frame`` / ``c2_frame`` (C1 rows have no ``finding`` column or NaN),
    C09 scores. Output: one row per (pair, finding, zone) with logit0, logit1, delta_s, where
    both films are scored. Raises if the scores are not all from ``scorer_version``.
    """
    versions = set(scores["scorer_version"])
    if versions != {scorer_version}:
        raise ValueError(f"scores come from {sorted(versions)}, expected only {scorer_version!r}")
    s = scores[["dicom_id", "finding", "zone", "logit"]]
    lo, hi = clip
    out = []
    has_fz = "finding" in pairs.columns
    for pop, g in pairs.groupby("population"):
        g = g.drop(columns=[c for c in ("finding", "zone") if c in g and pop == "C1"])
        if pop == "C1" or not has_fz:
            m = g.merge(s.rename(columns={"dicom_id": "prior_dicom", "logit": "logit0"}), on="prior_dicom")
        else:
            m = g.merge(s.rename(columns={"dicom_id": "prior_dicom", "logit": "logit0"}),
                        on=["prior_dicom", "finding", "zone"])
        m = m.merge(s.rename(columns={"dicom_id": "current_dicom", "logit": "logit1"}),
                    on=["current_dicom", "finding", "zone"])
        out.append(m)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    df["delta_s"] = df["logit1"].clip(lo, hi) - df["logit0"].clip(lo, hi)
    return df


def _q(x: np.ndarray, q: float) -> float:
    return float(np.quantile(x, q)) if len(x) else float("nan")


def summarise(df: pd.DataFrame, st: MeasureSettings, seed: int) -> pd.DataFrame:
    """Median, p5, p95 (point and patient-cluster bootstrap CI) per (population, finding, zone, transition).

    Cells with fewer than ``min_n`` rows get counts only (statistics NaN).
    """
    qlo, qhi = st.width_quantiles
    rows = []
    for key, g in df.groupby(KEYS, sort=True):
        row = dict(zip(KEYS, key, strict=True)) | {"n": len(g), "n_patients": g["subject_id"].nunique()}
        x = g["delta_s"].to_numpy()
        for name, q in (("median", 0.5), ("p5", qlo), ("p95", qhi)):
            if len(g) >= st.min_n:
                b = cluster_bootstrap(g["subject_id"].to_numpy(), lambda i, q=q, x=x: _q(x[i], q),
                                      st.n_boot, seed, st.ci)
                row |= {name: b.estimate, f"{name}_lo": b.lo, f"{name}_hi": b.hi}
            else:
                row |= {name: np.nan, f"{name}_lo": np.nan, f"{name}_hi": np.nan}
        rows.append(row)
    return pd.DataFrame(rows)


def _pair_stats(x: np.ndarray, is_mm: np.ndarray, st: MeasureSettings) -> tuple[float, float, float, float]:
    """(shift, width ratio, matched band lo, matched band hi) for one bootstrap or point sample."""
    a, b = x[is_mm], x[~is_mm]
    if len(a) == 0 or len(b) == 0:
        return (np.nan,) * 4
    qlo, qhi = st.width_quantiles
    wb = _q(b, qhi) - _q(b, qlo)
    ratio = (_q(a, qhi) - _q(a, qlo)) / wb if wb > 0 else np.nan
    return _q(a, 0.5) - _q(b, 0.5), ratio, _q(b, st.band[0]), _q(b, st.band[1])


def compare(df: pd.DataFrame, st: MeasureSettings, seed: int) -> pd.DataFrame:
    """Mismatched vs matched-same-current-view comparisons with cluster bootstrap CIs.

    One row per (population, finding, zone, mismatched transition a>b) with n_mismatched,
    n_matched, shift (+CI), width_ratio (+CI), band_lo, band_hi, inside_band, ratio_below,
    evaluable and justifies (median outside band or ratio >= threshold).
    """
    rows = []
    for (pop, f, z), g in df.groupby(["population", "finding", "zone"], sort=True):
        for k in MISMATCHED:
            ref = f"{k.split('>')[1]}>{k.split('>')[1]}"
            sub = g[g["transition"].isin([k, ref])]
            mm = (sub["transition"] == k).to_numpy()
            n_mm, n_ref = int(mm.sum()), int((~mm).sum())
            row = {"population": pop, "finding": f, "zone": z, "transition": k, "reference": ref,
                   "n_mismatched": n_mm, "n_matched": n_ref}
            evaluable = n_mm >= st.min_n and n_ref >= st.min_n
            x = sub["delta_s"].to_numpy()
            if evaluable:
                shift, ratio, blo, bhi = _pair_stats(x, mm, st)
                cl = sub["subject_id"].to_numpy()
                bs = cluster_bootstrap(cl, lambda i, x=x, mm=mm: _pair_stats(x[i], mm[i], st)[0],
                                       st.n_boot, seed, st.ci)
                br = cluster_bootstrap(cl, lambda i, x=x, mm=mm: _pair_stats(x[i], mm[i], st)[1],
                                       st.n_boot, seed, st.ci)
                med = _q(x[mm], 0.5)
                inside = bool(blo <= med <= bhi)
                below = bool(ratio < st.width_ratio_max)
                row |= {"shift": shift, "shift_lo": bs.lo, "shift_hi": bs.hi, "width_ratio": ratio,
                        "width_ratio_lo": br.lo, "width_ratio_hi": br.hi, "band_lo": blo, "band_hi": bhi,
                        "median_mismatched": med, "inside_band": inside, "ratio_below": below}
            else:
                row |= {c: np.nan for c in ("shift", "shift_lo", "shift_hi", "width_ratio", "width_ratio_lo",
                                            "width_ratio_hi", "band_lo", "band_hi", "median_mismatched")}
                row |= {"inside_band": pd.NA, "ratio_below": pd.NA}
            row["evaluable"] = evaluable
            row["justifies"] = bool(evaluable and not (row["inside_band"] and row["ratio_below"]))
            rows.append(row)
    return pd.DataFrame(rows)


def _shift_stat(df: pd.DataFrame, min_n: int):
    """Statistic for the permutation test: mean |median shift| over evaluable (zone, mismatched k) cells."""
    zones = df["zone"].to_numpy()
    x = df["delta_s"].to_numpy()
    cells = []
    for z in np.unique(zones):
        for k in MISMATCHED:
            cells.append((zones == z, k, f"{k.split('>')[1]}>{k.split('>')[1]}"))

    def stat(labels: np.ndarray) -> float:
        vals = []
        for zmask, k, ref in cells:
            a, b = x[zmask & (labels == k)], x[zmask & (labels == ref)]
            if len(a) >= min_n and len(b) >= min_n:
                vals.append(abs(np.median(a) - np.median(b)))
        return float(np.mean(vals)) if vals else float("nan")

    return stat


def permutation_tests(df: pd.DataFrame, st: MeasureSettings, seed: int) -> pd.DataFrame:
    """Per (population, finding): observed statistic, permutation p, Holm-adjusted p across findings.

    Transition labels are permuted within patient clusters (``subject_id``).
    """
    rows = []
    for (pop, f), g in df.groupby(["population", "finding"], sort=True):
        t, p = permutation_pvalue(g["transition"].to_numpy(dtype=object), g["subject_id"].to_numpy(),
                                  _shift_stat(g, st.min_n), st.n_perm, seed)
        rows.append({"population": pop, "finding": f, "perm_stat": t, "p_perm": p})
    out = pd.DataFrame(rows, columns=["population", "finding", "perm_stat", "p_perm"])
    out["p_holm"] = np.nan
    for _pop, idx in out.groupby("population").groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_perm"].to_numpy())
    # patients whose pairs all share one transition cannot change under permutation: report how many can
    exch = df.groupby(["population", "finding", "subject_id"])["transition"].nunique().gt(1)
    out = out.merge(exch.groupby(["population", "finding"]).sum().rename("n_patients_permutable").reset_index(),
                    on=["population", "finding"], how="left")
    return out


def reframing_rule(comp: pd.DataFrame) -> str:
    """Outcome of the pre-stated rule over all evaluable cells.

    "conditioning_justified" if any evaluable cell has the mismatched median outside the matched
    band or a width ratio at or above the threshold; "not_justified_reframe" if every evaluable
    cell is inside and below; "insufficient_data" if no cell is evaluable.
    """
    ev = comp[comp["evaluable"]]
    if ev.empty:
        return "insufficient_data"
    return "conditioning_justified" if ev["justifies"].any() else "not_justified_reframe"


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (average ranks for ties); nan with fewer than 3 pairs or no variance."""
    s = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(s) < 3:
        return float("nan")
    ra, rb = s["a"].rank().to_numpy(), s["b"].rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


TAIX_COLUMNS = ("subject_id", "study_order", "finding", "probe_score", "scorer_logit", "grade")


def taix_check(taix: pd.DataFrame, st: MeasureSettings) -> pd.DataFrame:
    """E2.0b per finding: rho(probe, grade), rho(delta logit, delta grade) on consecutive studies, exclusion.

    Input columns: subject_id, study_order, finding, probe_score (probe trained on TAIX-Ray features,
    produced on the approved machine), scorer_logit (frozen scorer), grade (ordinal). A finding with
    rho(probe, grade) <= ``taix_rho_min`` is excluded from Paper 2.
    """
    missing = [c for c in TAIX_COLUMNS if c not in taix.columns]
    if missing:
        raise ValueError(f"TAIX-Ray table lacks columns {missing}")
    lo, hi = st.logit_clip
    rows = []
    for f, g in taix.groupby("finding", sort=True):
        rho = spearman(g["probe_score"].to_numpy(), g["grade"].to_numpy())
        g = g.sort_values(["subject_id", "study_order"]).copy()
        g["clipped"] = g["scorer_logit"].clip(lo, hi)
        d = g.groupby("subject_id")[["clipped", "grade"]].diff().dropna()
        rho_d = spearman(d["clipped"].to_numpy(), d["grade"].to_numpy())
        rows.append({"finding": f, "n_images": len(g), "rho_probe_grade": rho, "n_consecutive": len(d),
                     "rho_delta_s_delta_grade": rho_d, "excluded": bool(not rho > st.taix_rho_min)})
    return pd.DataFrame(rows)

