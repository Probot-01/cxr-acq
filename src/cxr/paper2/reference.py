"""No-change reference (T4.A1, methodology Section 6.4): conditional quantiles of the score change
on stable pairs.

Covariates x = (v0, v1, o0, o1, g0, g1 - g0, s0, f, r, log(1 + dt)). The reference estimates
q_lo(x) and q_hi(x), the alpha/2 and 1 - alpha/2 quantiles of delta_s, by minimising the
pinball loss. Primary: LightGBM quantile regression; secondary: linear quantile regression
(statsmodels QuantReg).

Every interval method in Paper 2 (this reference and baselines B2.0-B2.3) has the same
interface:

* ``fit(table) -> self``: table is the Paper 2 input table (``cxr.paper2.inputs``), rows of
  stable pairs only; the target is the column ``delta_s``.
* ``interval(table) -> DataFrame``: columns ``q_lo, q_hi`` (score units), same index as table.

``evaluate`` is the one evaluation function used for all methods.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cxr.paper2.inputs import DEFAULT_DESCRIPTORS, descriptor_columns
from cxr.shared.contracts import get_contract

CATEGORICAL = ("v0", "v1", "o0", "o1", "finding", "zone")


def _allowed(contract: str, col: str) -> list[str]:
    c = get_contract(contract)
    return list(next(x for x in c.columns if x.name == col).allowed)


def category_levels() -> dict[str, list[str]]:
    """Fixed category levels taken from the contracts, so fit and predict encode identically."""
    views, postures = _allowed("acq", "view"), _allowed("acq", "posture")
    return {"v0": views, "v1": views, "o0": postures, "o1": postures,
            "finding": _allowed("scores", "finding"), "zone": _allowed("scores", "zone")}


def numeric_columns(descriptors=DEFAULT_DESCRIPTORS) -> list[str]:
    return descriptor_columns(descriptors) + ["s0", "log_dt"]


def design_frame(table: pd.DataFrame, descriptors=DEFAULT_DESCRIPTORS) -> pd.DataFrame:
    """Covariates for tree models: categoricals as pandas Categorical with contract levels."""
    lv = category_levels()
    X = pd.DataFrame(index=table.index)
    for c in CATEGORICAL:
        X[c] = pd.Categorical(table[c], categories=lv[c])
    for c in numeric_columns(descriptors):
        X[c] = table[c].astype(float)
    return X


def design_matrix(table: pd.DataFrame, descriptors=DEFAULT_DESCRIPTORS,
                  medians: pd.Series | None = None, keep: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Covariates for linear models: one-hot (contract levels, first level dropped), numeric
    columns with missing values imputed by ``medians`` (fit medians), and an intercept.
    ``keep``: restrict to these columns (the ones that varied on the fit data)."""
    lv = category_levels()
    num = numeric_columns(descriptors)
    if medians is None:
        medians = table[num].astype(float).median().fillna(0.0)
    parts = [pd.Series(1.0, index=table.index, name="const")]
    for c in CATEGORICAL:
        cat = pd.Categorical(table[c], categories=lv[c])
        d = pd.get_dummies(cat, prefix=c, drop_first=True, dtype=float)
        d.index = table.index
        parts.append(d)
    parts.append(table[num].astype(float).fillna(medians))
    X = pd.concat(parts, axis=1)
    if keep is not None:
        X = X.reindex(columns=keep, fill_value=0.0)
    return X, medians


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    """Mean pinball loss l_tau(u) = u (tau - 1[u < 0]), u = y - q (score units)."""
    u = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(u * (tau - (u < 0))))


@dataclass
class QuantileReference:
    """Conditional-quantile no-change reference.

    method: ``lgbm`` (primary) or ``linear`` (statsmodels QuantReg).
    params: LightGBM parameters (num_leaves, learning_rate, min_data_in_leaf, n_estimators, ...).
    """

    alpha: float = 0.1
    method: str = "lgbm"
    params: dict = field(default_factory=dict)
    descriptors: tuple[str, ...] = DEFAULT_DESCRIPTORS
    seed: int = 0
    name: str = "reference"
    _models: dict = field(default_factory=dict, repr=False)
    _medians: pd.Series | None = field(default=None, repr=False)
    _cols: list[str] | None = field(default=None, repr=False)

    @property
    def taus(self) -> tuple[float, float]:
        return self.alpha / 2, 1 - self.alpha / 2

    def fit(self, table: pd.DataFrame) -> QuantileReference:
        y = table["delta_s"].to_numpy(float)
        if self.method == "lgbm":
            import lightgbm as lgb

            X = design_frame(table, self.descriptors)
            base = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 50}
            base.update(self.params)
            for tau in self.taus:
                m = lgb.LGBMRegressor(objective="quantile", alpha=tau, random_state=self.seed,
                                      deterministic=True, force_col_wise=True, verbose=-1, n_jobs=1, **base)
                self._models[tau] = m.fit(X, y)
        elif self.method == "linear":
            from statsmodels.regression.quantile_regression import QuantReg

            X, self._medians = design_matrix(table, self.descriptors)
            X = X.loc[:, (X.std() > 0) | (X.columns == "const")]  # drop levels absent from fit data
            self._cols = list(X.columns)
            for tau in self.taus:
                self._models[tau] = QuantReg(y, X.to_numpy()).fit(q=tau, max_iter=5000)
        else:
            raise ValueError(f"unknown method {self.method!r}")
        return self

    def interval(self, table: pd.DataFrame) -> pd.DataFrame:
        lo_t, hi_t = self.taus
        if self.method == "lgbm":
            X = design_frame(table, self.descriptors)
            lo, hi = self._models[lo_t].predict(X), self._models[hi_t].predict(X)
        else:
            X, _ = design_matrix(table, self.descriptors, self._medians, self._cols)
            lo, hi = self._models[lo_t].predict(X.to_numpy()), self._models[hi_t].predict(X.to_numpy())
        # quantile crossing: sort so that q_lo <= q_hi
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return pd.DataFrame({"q_lo": lo, "q_hi": hi}, index=table.index)


def tune_lgbm(fit: pd.DataFrame, val: pd.DataFrame, grid: dict[str, list], alpha: float = 0.1,
              fixed: dict | None = None, descriptors=DEFAULT_DESCRIPTORS, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Small grid search on val pinball loss (mean of the two quantile levels).

    Inputs: fit and val stable rows; ``grid`` maps a LightGBM parameter to candidate values.
    Output: best parameter dict and the full table of (params, val pinball loss).
    """
    keys = sorted(grid)
    rows = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = {**(fixed or {}), **dict(zip(keys, values, strict=True))}
        m = QuantileReference(alpha, "lgbm", params, tuple(descriptors), seed).fit(fit)
        iv = m.interval(val)
        y = val["delta_s"].to_numpy(float)
        loss = 0.5 * (pinball(y, iv["q_lo"], alpha / 2) + pinball(y, iv["q_hi"], 1 - alpha / 2))
        rows.append({**params, "val_pinball": loss})
    res = pd.DataFrame(rows).sort_values("val_pinball", kind="stable").reset_index(drop=True)
    best = {k: res.loc[0, k] for k in keys}
    best = {k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, np.floating) else v)
            for k, v in best.items()}
    return {**(fixed or {}), **best}, res


def evaluate(method: str, y: np.ndarray | pd.Series, q_lo, q_hi, strata: pd.Series | np.ndarray,
             alpha: float = 0.1) -> pd.DataFrame:
    """The one evaluation function for every Paper 2 interval method.

    Inputs: observed delta_s, interval bounds, a stratum label per row, alpha.
    Output: one row per stratum plus ``ALL``: method, stratum, n, coverage (share of y inside
    [q_lo, q_hi]), mean_width (score units), pinball_lo / pinball_hi (at alpha/2, 1 - alpha/2)
    and their mean ``pinball``. For methods whose bounds are not quantile estimates (B2.0,
    B2.3), the pinball columns still score the bounds as quantile predictions.
    """
    d = pd.DataFrame({"y": np.asarray(y, float), "lo": np.asarray(q_lo, float), "hi": np.asarray(q_hi, float),
                      "stratum": np.asarray(strata)})
    out = []
    for name, g in [("ALL", d), *sorted(d.groupby("stratum"), key=lambda kv: str(kv[0]))]:
        pl, ph = pinball(g["y"], g["lo"], alpha / 2), pinball(g["y"], g["hi"], 1 - alpha / 2)
        out.append({"method": method, "stratum": str(name), "n": len(g),
                    "coverage": float(((g["y"] >= g["lo"]) & (g["y"] <= g["hi"])).mean()),
                    "mean_width": float((g["hi"] - g["lo"]).mean()),
                    "pinball_lo": pl, "pinball_hi": ph, "pinball": 0.5 * (pl + ph)})
    return pd.DataFrame(out)
