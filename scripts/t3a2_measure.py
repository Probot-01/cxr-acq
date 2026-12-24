"""T3.A2 / E2.1 (and E2.0b): acquisition-only pseudo-change among stable pairs.

Usage: python scripts/t3a2_measure.py [--config configs/paper2/measure.yaml] [--record]

Writes reports/tables/e2_1_measurement.csv (per population, finding, zone, transition),
e2_1_comparisons.csv (mismatched vs matched, permutation p-values, Holm), e2_0b_taix.csv
(when the TAIX-Ray table exists), one violin figure per population and finding, and
e2_1_decision.md with the reframing rule's outcome. --record appends that text to DECISIONS.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from cxr.config import load_config
from cxr.paper2.measure import (
    MeasureConfig,
    compare,
    delta_table,
    permutation_tests,
    reframing_rule,
    summarise,
    taix_check,
)
from cxr.paper2.pairs import TRANSITIONS, c1_frame, c2_frame
from cxr.runs import end_run, start_run
from cxr.shared.io import read_table, split_hash
from cxr.utils import set_seed

log = logging.getLogger("t3a2")


def violin_figures(d: pd.DataFrame, out_dir: str) -> list[Path]:
    """One PNG per (population, finding): a violin per transition, one panel per zone."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed: figures skipped")
        return []
    paths = []
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for (pop, f), g in d.groupby(["population", "finding"], sort=True):
        zones = sorted(g["zone"].unique())
        fig, axes = plt.subplots(1, len(zones), figsize=(3.2 * len(zones), 3.2), sharey=True, squeeze=False)
        for ax, z in zip(axes[0], zones, strict=True):
            gz = g[g["zone"] == z]
            ks = [k for k in TRANSITIONS if (gz["transition"] == k).sum() >= 2]
            if ks:
                ax.violinplot([gz.loc[gz["transition"] == k, "delta_s"] for k in ks], showmedians=True)
                ax.set_xticks(range(1, len(ks) + 1), ks, rotation=45)
            ax.axhline(0, lw=0.5, color="grey")
            ax.set_title(z)
        axes[0][0].set_ylabel("delta s (clipped logit)")
        fig.suptitle(f"{pop} {f}")
        fig.tight_layout()
        p = Path(out_dir) / f"e2_1_{pop}_{f}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def decision_text(outcome: str, comp: pd.DataFrame, run_id: str, date: str) -> str:
    ev = comp[comp["evaluable"]]
    lines = [f"## D-P3-E2.1 ({date}) Paper 2 measurement (M2): {outcome}",
             f"Run `{run_id}`. Evaluable cells: {len(ev)} of {len(comp)}; cells that justify conditioning "
             f"(mismatched median outside matched central band, or width ratio at or above threshold): "
             f"{int(ev['justifies'].sum())}.",
             "Rule (Document 2, Section 6.3): if no cell justifies conditioning, Paper 2 is reframed as "
             "calibrated change triage at G-P3.", "Sign-off: Saad, KVS (pending).", ""]
    return "\n".join(lines)


def main(config: str, record: bool = False, decisions_md: str = "DECISIONS.md") -> str:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(config, MeasureConfig)
    st = cfg.settings
    set_seed(cfg.seed)
    split_df = read_table("split", cfg.split)
    h = split_hash(split_df)
    run = start_run(cfg.model_dump(), cfg.paper, cfg.experiment, cfg.seed, split_hash=h,
                    scorer_version=cfg.scorer_version)
    try:
        images = read_table("images", cfg.images, split_df=split_df)
        pairs = read_table("pairs", cfg.pairs, split_df=split_df)
        retakes = read_table("retakes", cfg.retakes)
        retakes = retakes[retakes["dicom_a"].isin(images["dicom_id"])]
        stable = read_table("stable_pairs", cfg.stable_pairs, current_split_hash=h)
        scores = read_table("scores", cfg.scores, current_split_hash=h)
        rows = pd.concat([c1_frame(retakes, images, split_df, cfg.splits),
                          c2_frame(stable, pairs, split_df, cfg.splits)], ignore_index=True)
        d = delta_table(rows, scores, st.logit_clip, cfg.scorer_version)
        summary = summarise(d, st, cfg.seed)
        comp = compare(d, st, cfg.seed)
        perm = permutation_tests(d, st, cfg.seed)
        comp = comp.merge(perm, on=["population", "finding"], how="left")
        outcome = reframing_rule(comp)
        for p, df in ((cfg.out_table, summary), (cfg.out_comparisons, comp)):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(p, index=False)
        metrics = {"reframing_rule": outcome, "n_delta_rows": len(d),
                   "n_cells_evaluable": int(comp["evaluable"].sum()),
                   "n_cells_justifying": int(comp["justifies"].sum())}
        if cfg.taix and Path(cfg.taix).exists():
            taix = taix_check(pd.read_csv(cfg.taix), st)
            taix.to_csv(cfg.out_taix, index=False)
            metrics["e2_0b_excluded"] = sorted(taix.loc[taix["excluded"], "finding"])
        else:
            log.warning("TAIX-Ray table not found (%s): E2.0b skipped", cfg.taix)
            metrics["e2_0b_excluded"] = None
        figs = violin_figures(d, cfg.fig_dir) if cfg.fig_dir else []
        metrics["figures"] = [str(p) for p in figs]
        text = decision_text(outcome, comp, run.run_id, dt.date.today().isoformat())
        Path(cfg.out_table).with_name("e2_1_decision.md").write_text(text)
        if record:
            with open(decisions_md, "a") as f:
                f.write("\n" + text)
        end_run(run, metrics)
        print(f"E2.1 reframing rule: {outcome} ({metrics['n_cells_justifying']} of "
              f"{metrics['n_cells_evaluable']} evaluable cells justify conditioning)")
        return outcome
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/measure.yaml")
    ap.add_argument("--record", action="store_true", help="append the rule outcome to DECISIONS.md")
    a = ap.parse_args()
    main(a.config, a.record)
