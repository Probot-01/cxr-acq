"""Figures for E2.2 to E2.4. matplotlib is imported lazily; without it the figure is skipped
with a warning (the tables and NUMBERS.md are still written)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        log.warning("matplotlib not installed: figure skipped")
        return None


def fcr_by_stratum(per: pd.DataFrame, alphas: list[float], population: str, path: str | Path) -> Path | None:
    """One panel per alpha: false-change rate per stratum and method, with the one-sided upper CP
    bound as an error bar and alpha as a dashed line. ``per`` has method, alpha, population, stratum,
    fcr, cp_upper."""
    plt = _plt()
    if plt is None:
        return None
    sub = per[(per["population"] == population) & (per["n_denominator"] > 0)]
    fig, axes = plt.subplots(1, len(alphas), figsize=(5 * len(alphas), 3.6), squeeze=False, sharey=True)
    methods = list(dict.fromkeys(sub["method"]))
    for ax, a in zip(axes[0], alphas, strict=True):
        g = sub[sub["alpha_block"] == a]
        strata = list(dict.fromkeys(g["stratum"]))
        width = 0.8 / max(1, len(methods))
        for i, m in enumerate(methods):
            gm = g[g["method"] == m].set_index("stratum").reindex(strata)
            x = [j + (i - (len(methods) - 1) / 2) * width for j in range(len(strata))]
            err = (gm["cp_upper"] - gm["fcr"]).clip(lower=0).fillna(0)
            ax.errorbar(x, gm["fcr"], yerr=[[0] * len(strata), err], fmt="o", capsize=3, label=m)
        ax.axhline(a, ls="--", lw=1, color="grey")
        ax.set_xticks(range(len(strata)), strata, rotation=30, ha="right")
        ax.set_title(f"alpha = {a} ({population})")
        ax.set_ylabel("false-change rate")
    axes[0][-1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p


def risk_coverage_plot(curves: pd.DataFrame, path: str | Path) -> Path | None:
    """One panel per benchmark: risk against coverage, one line per method."""
    plt = _plt()
    if plt is None:
        return None
    benches = list(dict.fromkeys(curves["benchmark"]))
    fig, axes = plt.subplots(1, max(1, len(benches)), figsize=(5 * max(1, len(benches)), 3.6), squeeze=False)
    for ax, bch in zip(axes[0], benches, strict=False):
        g = curves[curves["benchmark"] == bch]
        for m, gm in g.groupby("method", sort=False):
            ax.plot(gm["coverage"], gm["risk"], marker=".", label=m)
        ax.set_xlabel("coverage")
        ax.set_ylabel("risk (error rate)")
        ax.set_title(bch)
        ax.set_xlim(0, 1)
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p
