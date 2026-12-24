"""Six-way decision rule for Paper 2 (T4.A2, methodology Section 6.4) and its val checks.

For each valid (finding f, zone r) of a study pair:

1. **indeterminate**, with every reason that applies (``reason`` lists them, ``;``-separated):
   ``small_stratum`` (fewer than n_min calibration patients), ``mask_failure`` (either film's
   zone mask failed quality), ``ood_descriptor`` (a descriptor outside the 1st-99th percentile
   of the calibration data, missing, or the C10 OOD flag), ``width_above_wmax`` (calibrated
   interval width above w_max,f).
2. **worse / new** if the p+ test is rejected by BH (level q over all valid (f, r, +/-) tests of
   the study pair). **new** only if the prior state is known absent.
3. **improved / resolved** symmetrically; **resolved** only if the current state is known absent.
4. **stable** otherwise.

Known absent: report state NEG, or report UNM *and* score below the S4 absent threshold for the
finding. UNM alone is never absent (UNM is not NEG); a POS or UNC report is never absent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cxr.paper2.conformal import bh_reject

REASONS = ("small_stratum", "mask_failure", "ood_descriptor", "width_above_wmax", "both_directions_rejected")
CHANGE = ("worse", "new", "improved", "resolved")
DECISIONS = ("stable", "worse", "new", "improved", "resolved", "indeterminate")


def descriptor_bounds(cal: pd.DataFrame, cols: list[str], lo_pct: float = 1.0, hi_pct: float = 99.0) -> pd.DataFrame:
    """Per-column [lo_pct, hi_pct] percentiles of the calibration covariates (rows: lo, hi)."""
    return cal[cols].astype(float).quantile([lo_pct / 100, hi_pct / 100]).set_axis(["lo", "hi"])


def known_absent(state: pd.Series, score: pd.Series, finding: pd.Series, absent_threshold: dict) -> pd.Series:
    """True where the finding is known absent on that film (see module docstring)."""
    thr = finding.map(absent_threshold).astype(float)  # missing threshold -> NaN -> never below
    return (state == "NEG") | ((state == "UNM") & (score.astype(float) < thr))


def decide(table: pd.DataFrame, iv: pd.DataFrame, cal_out: pd.DataFrame, bounds: pd.DataFrame,
           w_max: dict, absent_threshold: dict, q_bh: float = 0.1) -> pd.DataFrame:
    """Apply the decision rule.

    Inputs: Paper 2 input table rows; ``iv`` reference interval (q_lo, q_hi); ``cal_out`` from
    ``MondrianConformal.apply``; ``bounds`` from ``descriptor_bounds``; ``w_max`` and
    ``absent_threshold`` per finding (score units; a finding missing from ``w_max`` or set to None
    gets no width check); BH level ``q_bh``.
    Output: one row per input row with stratum, n_k, Q_k, lo, hi, width, p_plus, p_minus,
    reject_plus, reject_minus, decision, reason (None unless indeterminate).
    """
    out = cal_out.copy()
    reasons = [[] for _ in range(len(table))]

    def add(mask, label):
        for i in np.nonzero(np.asarray(mask))[0]:
            reasons[i].append(label)

    add(out["small"].to_numpy(), "small_stratum")
    add(~table["mask_ok"].to_numpy(bool), "mask_failure")
    X = table[list(bounds.columns)].astype(float)
    outside = (X.lt(bounds.loc["lo"]) | X.gt(bounds.loc["hi"]) | X.isna()).any(axis=1).to_numpy()
    add(outside | table["ood"].to_numpy(bool), "ood_descriptor")
    wm = table["finding"].map(lambda f: w_max.get(f) if w_max else None).astype(float)
    add((out["width"] > wm).to_numpy(), "width_above_wmax")  # NaN w_max compares False

    valid = np.array([not r for r in reasons])
    rp = np.zeros(len(table), bool)
    rm = np.zeros(len(table), bool)
    pair = table["pair_id"].to_numpy()
    for pid in pd.unique(pair[valid]):
        ix = np.nonzero(valid & (pair == pid))[0]
        p = np.concatenate([out["p_plus"].to_numpy()[ix], out["p_minus"].to_numpy()[ix]])
        rej = bh_reject(p, q_bh)
        rp[ix], rm[ix] = rej[: len(ix)], rej[len(ix):]
    add(valid & rp & rm, "both_directions_rejected")

    prior_abs = known_absent(table["prior_state"], table["s0"], table["finding"], absent_threshold).to_numpy()
    cur_abs = known_absent(table["current_state"], table["s1"], table["finding"], absent_threshold).to_numpy()
    dec = np.full(len(table), "stable", dtype=object)
    up, down = rp & ~rm, rm & ~rp
    dec[up] = np.where(prior_abs[up], "new", "worse")
    dec[down] = np.where(cur_abs[down], "resolved", "improved")
    ind = np.array([bool(r) for r in reasons])
    dec[ind] = "indeterminate"
    out["reject_plus"], out["reject_minus"] = rp, rm
    out["decision"] = dec
    out["reason"] = [";".join(r) if r else None for r in reasons]
    return out


def to_c13(table: pd.DataFrame, iv: pd.DataFrame, dec: pd.DataFrame, run_id: str) -> pd.DataFrame:
    """Contract C13 rows."""
    return pd.DataFrame({
        "pair_id": table["pair_id"].to_numpy(), "finding": table["finding"].to_numpy(),
        "zone": table["zone"].to_numpy(), "delta_s": table["delta_s"].to_numpy(float),
        "q_lo": iv["q_lo"].to_numpy(float), "q_hi": iv["q_hi"].to_numpy(float),
        "Q_k": dec["Q_k"].to_numpy(float), "p_plus": dec["p_plus"].to_numpy(float),
        "p_minus": dec["p_minus"].to_numpy(float), "decision": dec["decision"].to_numpy(),
        "reason": dec["reason"].to_numpy(), "stratum": dec["stratum"].to_numpy(), "run_id": run_id,
    })


def decision_distribution(dec: pd.DataFrame) -> pd.DataFrame:
    """Counts of each decision per stratum, plus an ALL row and indeterminate reasons."""
    ct = pd.crosstab(dec["stratum"], dec["decision"]).reindex(columns=list(DECISIONS), fill_value=0)
    ct.loc["ALL"] = ct.sum()
    ct["n"] = ct[list(DECISIONS)].sum(axis=1)
    for r in REASONS:
        has = dec["reason"].fillna("").str.split(";").apply(lambda xs, r=r: r in xs)
        ct[f"reason_{r}"] = has.groupby(dec["stratum"]).sum().reindex(ct.index, fill_value=0)
        ct.loc["ALL", f"reason_{r}"] = int(has.sum())
    return ct.reset_index().rename(columns={"index": "stratum"})


def false_change_rate(dec: pd.DataFrame, stable: pd.Series, alpha: float = 0.1, n_min: int = 200,
                      level: float = 0.05) -> pd.DataFrame:
    """Empirical false-change rate on stable rows, per stratum (T4.A2 acceptance).

    A false change is any of worse / new / improved / resolved on a stable row; indeterminate
    rows are excluded (and counted). ``ok`` holds when rate <= alpha or a one-sided binomial test
    of rate > alpha has p >= ``level`` ("at or below alpha within binomial error"). ``checked``
    marks strata with n >= n_min, the only ones the acceptance criterion covers.
    """
    from scipy.stats import binomtest

    d = dec[np.asarray(stable, bool)]
    rows = []
    for k, g in [*sorted(d.groupby("stratum")), ("ALL", d)]:
        det = g[g["decision"] != "indeterminate"]
        n, x = len(det), int(det["decision"].isin(CHANGE).sum())
        p = binomtest(x, n, alpha, alternative="greater").pvalue if n else np.nan
        rows.append({"stratum": k, "n_stable": len(g), "n_indeterminate": len(g) - n, "n": n,
                     "false_changes": x, "rate": x / n if n else np.nan, "binom_p": p,
                     "checked": n >= n_min, "ok": bool(n == 0 or x / n <= alpha or p >= level)})
    return pd.DataFrame(rows)


def suggest_w_max(changed: pd.DataFrame, factor: float = 2.0) -> pd.Series:
    """Proposed w_max,f from val pairs with a labelled change (TO VALIDATE, methodology 6.4).

    Rule used: an interval wider than ``factor`` x the median |delta_s| of labelled changes for
    finding f cannot flag a typical change even when centred on zero, so w_max,f = factor x
    median |delta_s|. Input: rows with ``finding`` and ``delta_s`` of changed pairs.
    """
    return changed["delta_s"].abs().groupby(changed["finding"]).median() * factor


def width_summary(table: pd.DataFrame, dec: pd.DataFrame) -> pd.DataFrame:
    """Median and 90th percentile of the calibrated interval width per finding (helps set w_max)."""
    w = dec["width"].replace(np.inf, np.nan)
    g = w.groupby(table["finding"].to_numpy())
    return pd.DataFrame({"n": g.size(), "width_median": g.median(), "width_p90": g.quantile(0.9)}) \
        .rename_axis("finding").reset_index()
