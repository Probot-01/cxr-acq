"""C13 decisions for every method and level on an evaluation split (inputs of T5.A1, T5.A2, T6.A1).

Methods (ids as in prereg ``paper2.methods``):

* ``ours``: T4.A1 LightGBM quantile reference + Mondrian CQR on cal_p2 stable rows + the T4.A2 rule
  (OOD/mask/width abstention, BH, known-absent for new/resolved). Same code path as T4.A2.
* ``B2.1`` / ``B2.2``: unconditional / view-only quantiles, conformalised with one stratum / per view
  transition on cal_p2, then the same T4.A2 rule, so they differ from ours only in the interval.
* ``B2.0`` / ``B2.3``: not conformalised (as specified). Change iff Delta s is outside [q_lo, q_hi]
  (direction by side; new/resolved by the same known-absent rule); Q_k = 0, no p-values. They abstain
  only for the reasons in ``uncalibrated_abstain`` (default: mask_failure).
* ``B2.4`` is written by T4.A3 (scripts/t4a3_b24.py), not here.

Levels: models in the T4.A1 bundle are used at the bundle's alpha. At another alpha each model is
refitted with the T4.A1 rule and the frozen T4.A1 LightGBM parameters (reference and B2.1-B2.3 on fit
stable rows, B2.0 on val stable rows); B2.3 keeps its fitted mean/variance models and only changes z.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from cxr.paper2.baselines import GlobalThreshold, Unconditional, ViewOnly
from cxr.paper2.conformal import MondrianConformal
from cxr.paper2.decide import decide, descriptor_bounds, known_absent, to_c13
from cxr.paper2.inputs import descriptor_columns
from cxr.paper2.reference import QuantileReference

METHODS = ("ours", "B2.0", "B2.1", "B2.2", "B2.3")
BUNDLE_KEY = {"ours": "reference_lgbm", "B2.0": "B2.0", "B2.1": "B2.1", "B2.2": "B2.2", "B2.3": "B2.3"}


def slug(method: str) -> str:
    return method.lower().replace(".", "_")


def models_at(bundle: dict, alpha: float, table: pd.DataFrame, descriptors: list[str], seed: int) -> tuple[
        dict, bool]:
    """Models for ``alpha``: the bundle's if it was fitted at ``alpha``, else refitted (see module doc).
    Returns (models by method id, refitted?)."""
    if abs(bundle["alpha"] - alpha) < 1e-12:
        return {m: bundle["models"][BUNDLE_KEY[m]] for m in METHODS}, False
    st = table[table["stable"]]
    fit, val = st[st["split"] == "fit"], st[st["split"] == "val"]
    if fit.empty or val.empty:
        raise ValueError("refitting at another alpha needs fit and val stable rows")
    p = dict(bundle.get("lgbm_params", {}))
    d = tuple(descriptors)
    return {"ours": QuantileReference(alpha, "lgbm", p, d, seed, "reference_lgbm").fit(fit),
            "B2.0": GlobalThreshold(alpha).fit(val),
            "B2.1": Unconditional(alpha).fit(fit),
            "B2.2": ViewOnly(alpha).fit(fit),
            "B2.3": dataclasses.replace(bundle["models"]["B2.3"], alpha=alpha)}, True


def threshold_decide(rows: pd.DataFrame, iv: pd.DataFrame, absent_threshold: dict,
                     abstain: tuple[str, ...] = ("mask_failure",)) -> pd.DataFrame:
    """Plain rule for the uncalibrated baselines: outside [q_lo, q_hi] is a change."""
    ds = rows["delta_s"].to_numpy(float)
    lo, hi = iv["q_lo"].to_numpy(float), iv["q_hi"].to_numpy(float)
    up, down = ds > hi, ds < lo
    prior_abs = known_absent(rows["prior_state"], rows["s0"], rows["finding"], absent_threshold).to_numpy()
    cur_abs = known_absent(rows["current_state"], rows["s1"], rows["finding"], absent_threshold).to_numpy()
    dec = np.full(len(rows), "stable", dtype=object)
    dec[up] = np.where(prior_abs[up], "new", "worse")
    dec[down] = np.where(cur_abs[down], "resolved", "improved")
    reason = np.full(len(rows), None, dtype=object)
    if "mask_failure" in abstain:
        bad = ~rows["mask_ok"].to_numpy(bool)
        dec[bad], reason[bad] = "indeterminate", "mask_failure"
    if "ood_descriptor" in abstain:
        bad = rows["ood"].to_numpy(bool)
        dec[bad] = "indeterminate"
        reason[bad] = [";".join(x for x in (r, "ood_descriptor") if x) for r in reason[bad]]
    vt = rows["v0"].astype(str) + ">" + rows["v1"].astype(str)
    return pd.DataFrame({"stratum": vt.to_numpy(), "Q_k": 0.0, "p_plus": np.nan, "p_minus": np.nan,
                         "decision": dec, "reason": reason}, index=rows.index)


@dataclasses.dataclass
class RuleSettings:
    """T4.A2 settings (configs/paper2/t4a2_decision.yaml)."""

    n_min: int
    strata_mode: str
    strata_by_finding: bool
    q_bh: float
    ood_percentiles: tuple[float, float]
    w_max: dict
    absent_threshold: dict
    descriptors: list[str]
    seed: int
    uncalibrated_abstain: tuple[str, ...] = ("mask_failure",)


def decide_method(method: str, model, alpha: float, cal: pd.DataFrame, rows: pd.DataFrame, rs: RuleSettings,
                  run_id: str) -> pd.DataFrame:
    """C13 rows of ``rows`` for one method at one alpha."""
    iv = model.interval(rows)
    if method in ("B2.0", "B2.3"):
        return to_c13(rows, iv, threshold_decide(rows, iv, rs.absent_threshold, rs.uncalibrated_abstain), run_id)
    mode = {"ours": rs.strata_mode, "B2.1": "none", "B2.2": "view"}[method]
    by_f = rs.strata_by_finding if method == "ours" else False
    mc = MondrianConformal(alpha, rs.n_min, mode, by_f, rs.seed).calibrate(cal, model.interval(cal))
    bounds = descriptor_bounds(cal, descriptor_columns(rs.descriptors), *rs.ood_percentiles)
    dec = decide(rows, iv, mc.apply(rows, iv), bounds, rs.w_max, rs.absent_threshold, rs.q_bh)
    return to_c13(rows, iv, dec, run_id)
