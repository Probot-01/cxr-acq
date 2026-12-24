"""Mondrian conformalised quantile regression, directional conformal p-values and
Benjamini-Hochberg (T4.A2, methodology Section 6.4).

* Conformity score (eq. 10): E_i = max(q_lo(x_i) - ds_i, ds_i - q_hi(x_i)).
* Stratum k: view transition (PA>PA, AP>AP, PA>AP, AP>PA), crossed with posture where that finer
  stratum keeps at least n_min calibration patients; otherwise the row falls back to its view
  transition (whose calibration set then excludes the finer strata that were kept, so strata
  stay a partition).
* Calibration uses one randomly chosen row per patient per stratum (seeded), so calibration
  points are exchangeable across patients.
* Q_k is the ceil((n_k + 1)(1 - alpha))-th smallest E_i in stratum k (+inf if that exceeds n_k);
  the calibrated stable interval is C(x) = [q_lo(x) - Q_k, q_hi(x) + Q_k].
* Directional p-values (eq. 11): E+ = ds - q_hi, p+ = (1 + #{i in cal_k : E+_i >= E+}) / (n_k + 1);
  symmetrically p- with E- = q_lo - ds.
* Strata with fewer than n_min calibration patients are flagged ``small``; their Q and p-values
  come from the pooled calibration set and are for display only (the decision is indeterminate).

Guarantee (stated scope): under exchangeability of stable pairs within a stratum,
P(ds in C(x) | stratum k) >= 1 - alpha, marginally within stratum and relative to the
stable-pair labeller. It is not conditional on rotation or inspiration and says nothing about
missed changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

STRATA_MODES = ("none", "view", "view_posture")
POOLED = "pooled"


def conformity(y, q_lo, q_hi) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (E, E_plus, E_minus) for observed changes y and reference bounds (score units)."""
    y, lo, hi = (np.asarray(a, float) for a in (y, q_lo, q_hi))
    ep, em = y - hi, lo - y
    return np.maximum(ep, em), ep, em


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf if that rank exceeds n."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    r = math.ceil((n + 1) * (1 - alpha))
    return float(s[r - 1]) if 1 <= r <= n else math.inf


def conformal_pvalue(cal_sorted: np.ndarray, e: np.ndarray) -> np.ndarray:
    """p = (1 + #{cal >= e}) / (n + 1) for each test score e; ``cal_sorted`` ascending."""
    n = len(cal_sorted)
    ge = n - np.searchsorted(cal_sorted, np.asarray(e, float), side="left")
    return (1.0 + ge) / (n + 1.0)


def bh_reject(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg step-up at level q. Returns a boolean array (True = rejected).
    NaN p-values are never rejected and do not count towards m."""
    p = np.asarray(p, float)
    out = np.zeros(len(p), bool)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv, kind="stable")
    below = pv[order] <= q * np.arange(1, m + 1) / m
    if below.any():
        kmax = int(np.nonzero(below)[0].max())
        rej = np.zeros(m, bool)
        rej[order[: kmax + 1]] = True
        out[np.nonzero(ok)[0]] = rej
    return out


def stratum_labels(table: pd.DataFrame, mode: str, by_finding: bool = False) -> tuple[pd.Series, pd.Series]:
    """(fine, coarse) stratum labels. ``none``: 'all'; ``view``: 'v0>v1'; ``view_posture``: fine
    'v0>v1|o0>o1', coarse 'v0>v1'. ``by_finding`` prefixes 'finding:'."""
    if mode not in STRATA_MODES:
        raise ValueError(f"strata mode must be one of {STRATA_MODES}")
    if mode == "none":
        coarse = pd.Series("all", index=table.index)
        fine = coarse
    else:
        coarse = table["v0"].astype(str) + ">" + table["v1"].astype(str)
        fine = coarse + "|" + table["o0"].astype(str) + ">" + table["o1"].astype(str) if mode == "view_posture" \
            else coarse
    if by_finding:
        fine, coarse = table["finding"] + ":" + fine, table["finding"] + ":" + coarse
    return fine, coarse


def one_per_patient(df: pd.DataFrame, key: str, rng: np.random.Generator) -> pd.DataFrame:
    """Keep one random row per (subject_id, key)."""
    if df.empty:
        return df
    r = df.assign(_u=rng.random(len(df)))
    idx = r.groupby(["subject_id", key], sort=True)["_u"].idxmin()
    return df.loc[np.sort(idx.to_numpy())]


@dataclass
class _Stratum:
    n: int
    Q: float
    e_plus: np.ndarray
    e_minus: np.ndarray


@dataclass
class MondrianConformal:
    """Mondrian split-conformal calibration of a quantile reference.

    alpha: miscoverage; n_min: minimum calibration patients per stratum; mode: see
    ``stratum_labels``; seed: for the one-row-per-patient draw.
    """

    alpha: float = 0.1
    n_min: int = 200
    mode: str = "view_posture"
    by_finding: bool = False
    seed: int = 0
    kept_fine_: set = field(default_factory=set)
    strata_: dict = field(default_factory=dict)
    pooled_: _Stratum | None = None
    cal_rows_: pd.DataFrame | None = field(default=None, repr=False)

    def assign(self, table: pd.DataFrame) -> pd.Series:
        """Stratum of each row: the fine label if it was kept at calibration, else the coarse one."""
        fine, coarse = stratum_labels(table, self.mode, self.by_finding)
        return fine.where(fine.isin(self.kept_fine_), coarse)

    def calibrate(self, cal: pd.DataFrame, iv: pd.DataFrame) -> MondrianConformal:
        """cal: calibration stable rows (Paper 2 input table); iv: their reference interval (q_lo, q_hi)."""
        rng = np.random.default_rng(self.seed)
        fine, coarse = stratum_labels(cal, self.mode, self.by_finding)
        if self.mode == "view_posture":
            n_pat = cal.groupby(fine)["subject_id"].nunique()
            self.kept_fine_ = set(n_pat.index[n_pat >= self.n_min])
        else:
            self.kept_fine_ = set()
        d = cal[["subject_id"]].copy()
        d["stratum"] = self.assign(cal)
        _, d["e_plus"], d["e_minus"] = conformity(cal["delta_s"], iv["q_lo"], iv["q_hi"])
        d["e"] = np.maximum(d["e_plus"], d["e_minus"])
        rows = one_per_patient(d, "stratum", rng)
        self.cal_rows_ = rows
        self.strata_ = {k: self._summ(g) for k, g in rows.groupby("stratum")}
        pooled = one_per_patient(d.assign(_all="all"), "_all", rng)
        self.pooled_ = self._summ(pooled)
        return self

    def _summ(self, g: pd.DataFrame) -> _Stratum:
        return _Stratum(len(g), conformal_quantile(g["e"].to_numpy(), self.alpha),
                        np.sort(g["e_plus"].to_numpy(float)), np.sort(g["e_minus"].to_numpy(float)))

    def counts(self) -> pd.DataFrame:
        """Calibration size and Q_k per stratum."""
        return pd.DataFrame([{"stratum": k, "n_k": s.n, "Q_k": s.Q, "small": s.n < self.n_min}
                             for k, s in sorted(self.strata_.items())])

    def apply(self, table: pd.DataFrame, iv: pd.DataFrame) -> pd.DataFrame:
        """Calibrated interval and p-values for each row.

        Output columns: stratum, n_k (0 if the stratum has no calibration rows), small (n_k < n_min;
        Q_k and p-values then come from the pooled calibration, for display only), Q_k, lo, hi
        (calibrated interval), width, p_plus, p_minus.
        """
        k = self.assign(table)
        _, ep, em = conformity(table["delta_s"], iv["q_lo"], iv["q_hi"])
        out = pd.DataFrame({"stratum": k.to_numpy()}, index=table.index)
        n_k = np.zeros(len(table), int)
        Q = np.full(len(table), np.nan)
        pp = np.full(len(table), np.nan)
        pm = np.full(len(table), np.nan)
        pos = {lab: np.nonzero(k.to_numpy() == lab)[0] for lab in pd.unique(k)}
        for lab, ix in pos.items():
            s = self.strata_.get(lab)
            n_k[ix] = s.n if s is not None else 0
            src = s if (s is not None and s.n >= self.n_min) else self.pooled_
            Q[ix] = src.Q
            pp[ix] = conformal_pvalue(src.e_plus, ep[ix])
            pm[ix] = conformal_pvalue(src.e_minus, em[ix])
        out["n_k"] = n_k
        out["small"] = n_k < self.n_min
        out["Q_k"] = Q
        out["lo"] = iv["q_lo"].to_numpy(float) - Q
        out["hi"] = iv["q_hi"].to_numpy(float) + Q
        out["width"] = out["hi"] - out["lo"]
        out["p_plus"] = pp
        out["p_minus"] = pm
        return out
