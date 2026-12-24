"""Paper 2 baselines B2.0-B2.3 (T4.A1, methodology Section 6.7), with the interface of
``cxr.paper2.reference``: ``fit(table) -> self`` and ``interval(table) -> DataFrame[q_lo, q_hi]``.

* B2.0 ``GlobalThreshold``: one threshold t_f per finding on |delta_s|, chosen on val stable
  pairs as their (1 - alpha) quantile; interval [-t_f, t_f]. Not conformalised.
* B2.1 ``Unconditional``: empirical alpha/2 and 1 - alpha/2 quantiles of delta_s, no covariates;
  conformalised with a single stratum (``conformal_strata = "none"``).
* B2.2 ``ViewOnly``: the same quantiles per view transition (no geometry, no prior score);
  conformalised per view transition (``conformal_strata = "view"``).
* B2.3 ``GaussianZ``: z-diff with acquisition covariates. LightGBM mean mu(x) and log-variance
  model; interval mu(x) +- z_{1-alpha/2} sigma(x), i.e. change iff |z| > z_{1-alpha/2}. Not
  conformalised (it is the published method as given).

``conformal_strata`` tells the conformal step how a method is calibrated (None = not calibrated).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

from cxr.paper2.inputs import DEFAULT_DESCRIPTORS
from cxr.paper2.reference import design_frame

# E[log chi^2_1] = psi(1/2) + log 2 = -1.2703628...; log r^2 underestimates log sigma^2 by this much
_LOG_CHI2_1_MEAN = -1.2703628454614782


def view_transition(table: pd.DataFrame) -> pd.Series:
    """Stratum label 'v0>v1' (e.g. 'PA>AP')."""
    return table["v0"].astype(str) + ">" + table["v1"].astype(str)


@dataclass
class GlobalThreshold:
    """B2.0: one global threshold per finding on |delta_s|. Fit on val stable rows."""

    alpha: float = 0.1
    name: str = "B2.0"
    conformal_strata: str | None = None
    thresholds_: dict = field(default_factory=dict)
    overall_: float = np.nan

    def fit(self, table: pd.DataFrame) -> GlobalThreshold:
        a = table["delta_s"].abs()
        self.overall_ = float(a.quantile(1 - self.alpha))
        self.thresholds_ = {f: float(g.quantile(1 - self.alpha)) for f, g in a.groupby(table["finding"])}
        return self

    def interval(self, table: pd.DataFrame) -> pd.DataFrame:
        t = table["finding"].map(self.thresholds_).fillna(self.overall_).to_numpy(float)
        return pd.DataFrame({"q_lo": -t, "q_hi": t}, index=table.index)


@dataclass
class Unconditional:
    """B2.1: unconditional quantiles of delta_s (conformalised with one stratum)."""

    alpha: float = 0.1
    name: str = "B2.1"
    conformal_strata: str | None = "none"
    lo_: float = np.nan
    hi_: float = np.nan

    def fit(self, table: pd.DataFrame) -> Unconditional:
        self.lo_ = float(table["delta_s"].quantile(self.alpha / 2))
        self.hi_ = float(table["delta_s"].quantile(1 - self.alpha / 2))
        return self

    def interval(self, table: pd.DataFrame) -> pd.DataFrame:
        n = len(table)
        return pd.DataFrame({"q_lo": np.full(n, self.lo_), "q_hi": np.full(n, self.hi_)}, index=table.index)


@dataclass
class ViewOnly:
    """B2.2: quantiles of delta_s per view transition (conformalised per view transition).
    Transitions not seen in fit use the pooled quantiles."""

    alpha: float = 0.1
    name: str = "B2.2"
    conformal_strata: str | None = "view"
    table_: pd.DataFrame | None = None
    pooled_: tuple[float, float] = (np.nan, np.nan)

    def fit(self, table: pd.DataFrame) -> ViewOnly:
        k = view_transition(table)
        g = table["delta_s"].groupby(k)
        self.table_ = pd.DataFrame({"q_lo": g.quantile(self.alpha / 2), "q_hi": g.quantile(1 - self.alpha / 2)})
        self.pooled_ = (float(table["delta_s"].quantile(self.alpha / 2)),
                        float(table["delta_s"].quantile(1 - self.alpha / 2)))
        return self

    def interval(self, table: pd.DataFrame) -> pd.DataFrame:
        k = view_transition(table)
        lo = k.map(self.table_["q_lo"]).fillna(self.pooled_[0]).to_numpy(float)
        hi = k.map(self.table_["q_hi"]).fillna(self.pooled_[1]).to_numpy(float)
        return pd.DataFrame({"q_lo": lo, "q_hi": hi}, index=table.index)


@dataclass
class GaussianZ:
    """B2.3: Gaussian residual model, z = (delta_s - mu(x)) / sigma(x), change iff |z| > z_{1-alpha/2}.

    mu: LightGBM (L2). log sigma^2: LightGBM on log(r^2) of out-of-fold residuals r (2-fold
    cross-fitting, so in-sample overfit does not shrink sigma), plus the known bias of log chi^2_1.
    """

    alpha: float = 0.1
    params: dict = field(default_factory=dict)
    descriptors: tuple[str, ...] = DEFAULT_DESCRIPTORS
    seed: int = 0
    name: str = "B2.3"
    conformal_strata: str | None = None
    _mu: object = field(default=None, repr=False)
    _lv: object = field(default=None, repr=False)

    def _reg(self):
        import lightgbm as lgb

        base = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 50}
        base.update(self.params)
        return lgb.LGBMRegressor(objective="regression", random_state=self.seed, deterministic=True,
                                 force_col_wise=True, verbose=-1, n_jobs=1, **base)

    def fit(self, table: pd.DataFrame) -> GaussianZ:
        X = design_frame(table, self.descriptors)
        y = table["delta_s"].to_numpy(float)
        self._mu = self._reg().fit(X, y)
        # own stream for the fold split (a bare default_rng(seed) can coincide with a data generator's stream)
        rng = np.random.default_rng([self.seed, 23])
        fold = rng.integers(0, 2, len(y))
        oof = np.empty(len(y))
        for k in (0, 1):
            m = self._reg().fit(X[fold != k], y[fold != k])
            oof[fold == k] = y[fold == k] - m.predict(X[fold == k])
        target = np.log(oof**2 + 1e-12) - _LOG_CHI2_1_MEAN
        self._lv = self._reg().fit(X, target)
        return self

    def mu_sigma(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = design_frame(table, self.descriptors)
        return self._mu.predict(X), np.exp(0.5 * self._lv.predict(X))

    def z(self, table: pd.DataFrame) -> np.ndarray:
        mu, sd = self.mu_sigma(table)
        return (table["delta_s"].to_numpy(float) - mu) / sd

    def interval(self, table: pd.DataFrame) -> pd.DataFrame:
        mu, sd = self.mu_sigma(table)
        zq = NormalDist().inv_cdf(1 - self.alpha / 2)
        return pd.DataFrame({"q_lo": mu - zq * sd, "q_hi": mu + zq * sd}, index=table.index)
