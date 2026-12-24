"""E2.8 metrics, paired patient-bootstrap comparisons and the pre-registered keep rule for the change
graph (T4.A4 on val, T5.A3 on test, T6.A4 ablations; methodology Section 6.5, H2.6, H2.7).

Inputs are C13-format decision tables (the calibrated rule's, or a graph model's from
``graph_train.graph_decisions``), so every model is scored by the same code:

* false-progression rate (FPR) on stable rows: share of stable rows called worse or new, per view
  transition stratum and overall (denominator "all" or "decided", as in E2.2);
* three-class metrics on labelled rows (zone-level ImaGenome labels on val, finding-level expert
  labels on test via ``evaluation.finding_level``): macro-F1, balanced accuracy, per-class recall,
  worse<->improved confusions;
* paired comparisons with a patient-cluster bootstrap over the union of stable and labelled rows.

Keep rule (methodology 6.5, pre-registered): the graph stays in the main method only if C or D
(i) beats A on FPR or macro-F1 with a bootstrap CI excluding zero, (ii) keeps worse and improved
recall within ``recall_tolerance`` of A, (iii) beats B, and (iv) the gain survives the
parameter-matched no-edge control (same metric, CI excluding zero against the control).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cxr.paper2.evaluation import CLASSES, TO_THREE
from cxr.stats.binomial import cp_upper
from cxr.stats.resampling import cluster_weights

PROGRESSION = ("worse", "new")
RELATION_TO_THREE = {"worsened": "worse", "improved": "improved", "no_change": "stable", "stable": "stable"}
METRICS = ("fpr", "macro_f1", "balanced_accuracy", "recall_worse", "recall_improved", "recall_stable")
LOWER_IS_BETTER = {"fpr"}


# ---------------------------------------------------------------- point metrics

def fpr_rows(decisions: pd.Series, denominator: str = "all", confidence: float = 0.95) -> dict:
    """False-progression rate of stable rows: worse or new; indeterminate counted per ``denominator``."""
    d = np.asarray(decisions)
    n = len(d)
    ind = int(np.sum(d == "indeterminate"))
    x = int(np.isin(d, PROGRESSION).sum())
    den = n if denominator == "all" else n - ind
    return {"n_rows": n, "n_indeterminate": ind, "n_false_progression": x,
            "fpr": x / den if den else float("nan"),
            "cp_upper": cp_upper(x, den, confidence) if den else float("nan")}


def fpr_by_stratum(stable_dec: pd.DataFrame, strata: list[str], denominator: str = "all",
                   confidence: float = 0.95) -> pd.DataFrame:
    """Per stratum (and ALL): FPR on stable rows. ``stable_dec`` has columns decision and stratum."""
    rows = []
    for s in [*strata, "ALL"]:
        g = stable_dec if s == "ALL" else stable_dec[stable_dec["stratum"] == s]
        rows.append({"stratum": s, **fpr_rows(g["decision"], denominator, confidence)})
    return pd.DataFrame(rows)


def three_class(label: np.ndarray, call: np.ndarray, w: np.ndarray | None = None) -> dict:
    """Weighted three-class metrics (abstention = indeterminate counts as a miss, as in E2.3).

    label in CLASSES; call in CLASSES or "indeterminate"; w: per-row weights (bootstrap), default 1.
    Also returns worse<->improved confusion counts (unweighted when w is None).
    """
    label, call = np.asarray(label), np.asarray(call)
    w = np.ones(len(label)) if w is None else np.asarray(w, float)
    out, rec, f1 = {}, [], []
    for c in CLASSES:
        tp = float(np.sum(w * ((label == c) & (call == c))))
        pos = float(np.sum(w * (label == c)))
        pred = float(np.sum(w * (call == c)))
        r = tp / pos if pos > 0 else float("nan")
        p = tp / pred if pred > 0 else float("nan")
        f = 2 * p * r / (p + r) if pos > 0 and pred > 0 and (p + r) > 0 else (0.0 if pos > 0 else float("nan"))
        out[f"recall_{c}"] = r
        rec.append(r)
        f1.append(f)
    out["macro_f1"] = float(np.nanmean(f1)) if not all(np.isnan(f1)) else float("nan")
    out["balanced_accuracy"] = float(np.nanmean(rec)) if not all(np.isnan(rec)) else float("nan")
    out["worse_as_improved"] = float(np.sum(w * ((label == "worse") & (call == "improved"))))
    out["improved_as_worse"] = float(np.sum(w * ((label == "improved") & (call == "worse"))))
    out["indeterminate_rate"] = float(np.sum(w * (call == "indeterminate")) / w.sum()) if w.sum() > 0 else float("nan")
    out["n"] = int(len(label))
    return out


def weighted_fpr(dec: np.ndarray, w: np.ndarray, denominator: str = "all") -> float:
    dec = np.asarray(dec)
    flag = np.isin(dec, PROGRESSION)
    den = w.sum() if denominator == "all" else w[dec != "indeterminate"].sum()
    return float((w * flag).sum() / den) if den > 0 else float("nan")


def zone_labels(nodes: pd.DataFrame, sources: tuple[str, ...] | list[str] = ("imagenome",)) -> pd.DataFrame:
    """Zone-level labelled rows (pair_id, finding, zone, label3, subject_id) from C16 nodes."""
    n = nodes[nodes["label"].notna() & nodes["label_source"].isin(list(sources))]
    return pd.DataFrame({"pair_id": n["pair_id"], "finding": n["finding"], "zone": n["zone"],
                         "label": n["label"].map(RELATION_TO_THREE), "subject_id": n["subject_id"]}
                        ).reset_index(drop=True)


def calls_for(labelled: pd.DataFrame, decisions: pd.DataFrame) -> np.ndarray:
    """Three-class calls of ``decisions`` (C13 format) for zone-level labelled rows, in row order."""
    m = labelled[["pair_id", "finding", "zone"]].merge(decisions[["pair_id", "finding", "zone", "decision"]],
                                                       on=["pair_id", "finding", "zone"], how="left")
    if m["decision"].isna().any():
        raise ValueError(f"{int(m['decision'].isna().sum())} labelled rows have no decision")
    return m["decision"].map(TO_THREE).to_numpy()


def stable_decisions(stable: pd.DataFrame, decisions: pd.DataFrame, strata: pd.Series,
                     strict: bool = True) -> pd.DataFrame:
    """Decisions of the stable rows (C11 keys), with stratum and population.

    ``strict``: every stable row needs a decision (else ValueError); otherwise rows without one are
    dropped (their number is in ``attrs["n_missing"]``).
    """
    m = stable[["pair_id", "finding", "zone", "population"]].merge(
        decisions[["pair_id", "finding", "zone", "decision"]], on=["pair_id", "finding", "zone"], how="left")
    miss = m["decision"].isna()
    if miss.any() and strict:
        raise ValueError(f"{int(miss.sum())} stable rows have no decision")
    m = m[~miss].reset_index(drop=True)
    m.attrs["n_missing"] = int(miss.sum())
    m["stratum"] = m["pair_id"].map(strata).fillna("other")
    return m


# ---------------------------------------------------------------- comparisons

def model_table(models: dict[str, dict], strata: list[str], denominator: str, confidence: float) -> pd.DataFrame:
    """One row per model: FPR overall and per stratum, three-class metrics.

    ``models[name]`` = {"stable": stable_decisions(...) frame, "label": array, "call": array}.
    """
    rows = []
    for name, m in models.items():
        r = {"model": name}
        per = fpr_by_stratum(m["stable"], strata, denominator, confidence).set_index("stratum")
        r["fpr"] = per.loc["ALL", "fpr"]
        r["fpr_cp_upper"] = per.loc["ALL", "cp_upper"]
        for s in strata:
            r[f"fpr[{s}]"] = per.loc[s, "fpr"]
        r.update(three_class(m["label"], m["call"]))
        rows.append(r)
    return pd.DataFrame(rows)


def paired_bootstrap(models: dict[str, dict], comparisons: list[tuple[str, str]], stable_subjects: np.ndarray,
                     label_subjects: np.ndarray, label: np.ndarray, denominator: str, n_boot: int, seed: int,
                     ci_level: float = 0.95) -> pd.DataFrame:
    """Differences a - b for every metric in METRICS and every (a, b) in ``comparisons``.

    One patient-cluster bootstrap over the union of stable and labelled rows (the same weights for
    every model, so comparisons are paired). Rows must be aligned across models.
    """
    subj = np.concatenate([np.asarray(stable_subjects), np.asarray(label_subjects)])
    W = cluster_weights(subj, n_boot, seed)
    ns = len(stable_subjects)

    def stats(name: str, ws: np.ndarray, wl: np.ndarray) -> dict:
        m = models[name]
        return {"fpr": weighted_fpr(m["stable"]["decision"].to_numpy(), ws, denominator),
                **{k: v for k, v in three_class(label, m["call"], wl).items() if k in METRICS}}

    names = sorted({x for c in comparisons for x in c})
    point = {n: stats(n, np.ones(ns), np.ones(len(label))) for n in names}
    boot = {n: {k: np.empty(n_boot) for k in METRICS} for n in names}
    for r in range(n_boot):
        for n in names:
            s = stats(n, W[r, :ns], W[r, ns:])
            for k in METRICS:
                boot[n][k][r] = s[k]
    lo_q, hi_q = (1 - ci_level) / 2, 1 - (1 - ci_level) / 2
    rows = []
    for a, b in comparisons:
        for k in METRICS:
            d = boot[a][k] - boot[b][k]
            d = d[~np.isnan(d)]
            lo = float(np.quantile(d, lo_q)) if len(d) else float("nan")
            hi = float(np.quantile(d, hi_q)) if len(d) else float("nan")
            better = (hi < 0) if k in LOWER_IS_BETTER else (lo > 0)
            rows.append({"a": a, "b": b, "metric": k, "a_value": point[a][k], "b_value": point[b][k],
                         "diff": point[a][k] - point[b][k], "ci_low": lo, "ci_high": hi,
                         "a_better_ci": bool(better), "n_boot_valid": int(len(d))})
    return pd.DataFrame(rows)


def _row(comp: pd.DataFrame, a: str, b: str, metric: str) -> pd.Series | None:
    r = comp[(comp["a"] == a) & (comp["b"] == b) & (comp["metric"] == metric)]
    return r.iloc[0] if len(r) else None


def keep_rule(comp: pd.DataFrame, candidates: list[str], base: str = "A", rule_model: str = "B",
              control: str = "control", recall_tolerance: float = 0.03, beat_b: str = "ci",
              gain_metrics: tuple[str, ...] = ("fpr", "macro_f1")) -> tuple[bool, str | None, pd.DataFrame]:
    """Apply the pre-registered keep rule mechanically.

    For each candidate (C, D): ``gain`` = metrics where the candidate beats ``base`` with the CI
    excluding zero; ``recall_ok`` = worse and improved recall within ``recall_tolerance`` of base
    (point estimates); ``beats_b`` = better than ``rule_model`` on a gain metric (CI excluding zero if
    ``beat_b == "ci"``, point estimate if "point"); ``beats_control`` = better than the no-edge
    control on a gain metric with the CI excluding zero. Kept if all hold for some candidate; if both
    pass, the one with the larger macro-F1 gain over base is named.
    Returns (keep, kept model or None, per-candidate table).
    """
    rows = []
    for c in candidates:
        gain = [m for m in gain_metrics if (r := _row(comp, c, base, m)) is not None and r["a_better_ci"]]
        rw, ri = _row(comp, c, base, "recall_worse"), _row(comp, c, base, "recall_improved")
        recall_ok = rw is not None and ri is not None and rw["diff"] >= -recall_tolerance and \
            ri["diff"] >= -recall_tolerance
        bb = []
        for m in gain:
            r = _row(comp, c, rule_model, m)
            if r is None:
                continue
            point_better = r["diff"] < 0 if m in LOWER_IS_BETTER else r["diff"] > 0
            if (beat_b == "ci" and r["a_better_ci"]) or (beat_b == "point" and point_better):
                bb.append(m)
        bc = [m for m in gain if (r := _row(comp, c, control, m)) is not None and r["a_better_ci"]]
        mf = _row(comp, c, base, "macro_f1")
        rows.append({"candidate": c, "gain_vs_base": ";".join(gain), "recall_ok": bool(recall_ok),
                     "beats_b": ";".join(bb), "beats_control": ";".join(bc),
                     "macro_f1_gain": float(mf["diff"]) if mf is not None else float("nan"),
                     "passes": bool(gain and recall_ok and bb and bc)})
    t = pd.DataFrame(rows)
    passing = t[t["passes"]]
    if passing.empty:
        return False, None, t
    return True, str(passing.sort_values("macro_f1_gain", ascending=False).iloc[0]["candidate"]), t
