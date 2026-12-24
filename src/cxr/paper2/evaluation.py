"""Paper 2 evaluation metrics (experiments E2.2, E2.3, E2.4; tasks T5.A1, T5.A2).

Units: one *row* is a (pair_id, finding, zone) decision from contract C13. A *false change* on a
stable row is any decision in {worse, new, improved, resolved}. For three-class benchmarks
(MS-CXR-T, ImaGenome gold) new maps to worse and resolved to improved, and indeterminate is an
abstention (methodology, Section 6.4).

All functions are pure: they take DataFrames and numbers and return DataFrames or dicts. Levels,
margins and seeds are passed in by the scripts from prereg.yaml.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cxr.stats.binomial import cp_lower, cp_upper
from cxr.stats.resampling import cluster_weights, holm

KEY = ["pair_id", "finding", "zone"]
CHANGE = frozenset({"worse", "new", "improved", "resolved"})
TO_THREE = {"stable": "stable", "worse": "worse", "new": "worse", "improved": "improved",
            "resolved": "improved", "indeterminate": "indeterminate"}
CLASSES = ("improved", "stable", "worse")
OTHER = "other"


class EvaluationInputError(ValueError):
    """Inputs do not fit together (missing decisions, duplicate keys, unknown labels)."""


# ---------------------------------------------------------------- strata and joins

def pair_strata(pairs: pd.DataFrame, strata: list[str], cross_posture: bool) -> pd.Series:
    """Evaluation stratum per pair_id from C03: "v0>v1" (and "|o0>o1" if ``cross_posture``).

    Pairs whose view transition is not in ``strata`` get "other" (reported, never the worst stratum).
    """
    view = pairs["v0"].astype(str) + ">" + pairs["v1"].astype(str)
    s = view.where(view.isin(strata), OTHER)
    if cross_posture:
        post = pairs["o0"].astype(str) + ">" + pairs["o1"].astype(str)
        s = s.where(s == OTHER, s + "|" + post)
    return pd.Series(s.to_numpy(), index=pairs["pair_id"].to_numpy(), name="stratum")


def select_run(decisions: pd.DataFrame, run_id: str | None) -> pd.DataFrame:
    """Rows of one run; a file holding several runs needs ``run_id``. Checks the key is unique."""
    d = decisions
    if run_id is not None:
        d = d[d["run_id"] == run_id]
        if d.empty:
            raise EvaluationInputError(f"no rows with run_id {run_id!r}")
    elif d["run_id"].nunique() > 1:
        raise EvaluationInputError(f"decisions hold several runs {sorted(d['run_id'].unique())}: name run_id")
    if d.duplicated(KEY).any():
        raise EvaluationInputError("decisions have duplicate (pair_id, finding, zone) rows")
    return d.reset_index(drop=True)


def join_stable(stable: pd.DataFrame, decisions: pd.DataFrame, strata: pd.Series) -> pd.DataFrame:
    """Attach each stable row's decision and evaluation stratum. Every stable row must have a decision."""
    m = stable[KEY + ["population"]].merge(decisions, on=KEY, how="left", validate="one_to_one")
    miss = m["decision"].isna()
    if miss.any():
        ex = m.loc[miss, KEY].head(3).to_dict("records")
        raise EvaluationInputError(f"{int(miss.sum())} stable rows have no decision, e.g. {ex}")
    m["stratum"] = m["pair_id"].map(strata)
    if m["stratum"].isna().any():
        raise EvaluationInputError("stable rows whose pair_id is not in the pairs table")
    return m


# ---------------------------------------------------------------- E2.2: false-change rate

def _rate_row(dec: pd.Series, denominator: str, confidence: float) -> dict:
    n = len(dec)
    n_ind = int((dec == "indeterminate").sum())
    n_chg = int(dec.isin(CHANGE).sum())
    den = n if denominator == "all" else n - n_ind
    return {
        "n_rows": n, "n_indeterminate": n_ind, "n_denominator": den, "n_false_change": n_chg,
        "fcr": n_chg / den if den else float("nan"),
        "cp_upper": cp_upper(n_chg, den, confidence) if den else float("nan"),
        "cp_lower": cp_lower(n_chg, den, confidence) if den else float("nan"),
        "indeterminate_rate": n_ind / n if n else float("nan"),
    }


def false_change_by_stratum(joined: pd.DataFrame, populations: list[str], strata: list[str],
                            denominator: str, confidence: float) -> pd.DataFrame:
    """Per population and stratum: counts, false-change rate and one-sided CP bounds.

    Inputs: output of ``join_stable``; populations among "C1", "C2", "C1+C2"; the prereg strata
    (crossed strata are found from the data); "all" or "decided" denominator; CP confidence.
    Output: one row per (population, stratum); strata with no rows are listed with n_rows = 0.
    """
    rows = []
    for pop in populations:
        keep = {"C1", "C2"} if pop == "C1+C2" else {pop}
        sub = joined[joined["population"].isin(keep)]
        seen = sorted(set(sub["stratum"]) - {OTHER})
        base = [s for s in strata if not any(x.startswith(s + "|") for x in seen)]
        for s in sorted(set(base) | set(seen), key=lambda x: (x.split("|")[0] not in strata, x)) + [OTHER]:
            r = _rate_row(sub.loc[sub["stratum"] == s, "decision"], denominator, confidence)
            if s == OTHER and r["n_rows"] == 0:
                continue
            rows.append({"population": pop, "stratum": s, **r})
    return pd.DataFrame(rows)


def worst_stratum(per_stratum: pd.DataFrame, alpha: float, max_upper_bound: float) -> pd.DataFrame:
    """Per population: the stratum with the highest false-change rate (ties: higher upper bound).

    "other" and empty strata are skipped. ``all_strata_within_bound`` is H2.2's criterion (upper
    bound <= ``max_upper_bound`` in every stratum); ``exceeds_alpha`` = worst rate > alpha;
    ``exceeds_alpha_sig`` = worst stratum's lower bound > alpha.
    """
    out = []
    for pop, g in per_stratum.groupby("population", sort=False):
        g = g[(g["stratum"] != OTHER) & (g["n_denominator"] > 0)]
        if g.empty:
            out.append({"population": pop, "worst_stratum": None, "n_strata": 0})
            continue
        w = g.sort_values(["fcr", "cp_upper"], ascending=False).iloc[0]
        out.append({
            "population": pop, "n_strata": len(g), "worst_stratum": w["stratum"], "worst_fcr": w["fcr"],
            "worst_cp_upper": w["cp_upper"], "worst_n": int(w["n_denominator"]),
            "max_cp_upper": float(g["cp_upper"].max()),
            "all_strata_within_bound": bool((g["cp_upper"] <= max_upper_bound).all()),
            "exceeds_alpha": bool(w["fcr"] > alpha),
            "exceeds_alpha_sig": bool((g["cp_lower"] > alpha).any()),
        })
    return pd.DataFrame(out)


# ---------------------------------------------------------------- E2.3: scores and calls

def directional_scores(d: pd.DataFrame, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Continuous change scores (larger = more change) for worsening and for improvement.

    ``margin``: s+ = delta_s - (q_hi + Q_k), s- = (q_lo - Q_k) - delta_s, i.e. how far delta_s lies
    outside the calibrated stable interval (Q_k = 0 when null). ``delta_s``: s+ = delta_s,
    s- = -delta_s. Indeterminate rows get -inf (never called a change by a threshold).
    """
    ds = d["delta_s"].to_numpy(float)
    if kind == "margin":
        if d[["q_lo", "q_hi"]].isna().any().any():
            raise EvaluationInputError("score 'margin' needs q_lo and q_hi on every row")
        qk = d["Q_k"].fillna(0.0).to_numpy(float)
        sp = ds - (d["q_hi"].to_numpy(float) + qk)
        sm = (d["q_lo"].to_numpy(float) - qk) - ds
    elif kind == "delta_s":
        sp, sm = ds.copy(), -ds
    else:
        raise EvaluationInputError(f"method with score {kind!r} has no continuous score")
    ind = (d["decision"] == "indeterminate").to_numpy()
    sp[ind] = -np.inf
    sm[ind] = -np.inf
    return sp, sm


def finding_level(d: pd.DataFrame, sp: np.ndarray | None = None, sm: np.ndarray | None = None) -> pd.DataFrame:
    """Collapse zone rows to one row per (pair_id, finding) for three-class benchmarks.

    Rule (stated in docs/t5_evaluation.md): worse if some zone is worse and none improved;
    improved symmetrically; both directions -> indeterminate ("conflict"); otherwise any
    indeterminate zone -> indeterminate; otherwise stable. With scores, also returns
    ``a`` = max s+ over zones whose larger score is s+, ``b`` = max s- over the other zones,
    and ``any_ind`` (some zone indeterminate), so calls can be recomputed for any threshold.
    """
    x = d[["pair_id", "finding"]].copy()
    c3 = d["decision"].map(TO_THREE)
    x["w"], x["i"], x["n"] = c3.eq("worse"), c3.eq("improved"), c3.eq("indeterminate")
    if sp is not None:
        up = sp >= sm
        x["a"] = np.where(up, sp, -np.inf)
        x["b"] = np.where(~up, sm, -np.inf)
    agg = {"w": "any", "i": "any", "n": "any"} | ({"a": "max", "b": "max"} if sp is not None else {})
    g = x.groupby(["pair_id", "finding"], sort=True).agg(agg).reset_index()
    g["call"] = _combine(g["w"].to_numpy(), g["i"].to_numpy(), g["n"].to_numpy())
    g = g.rename(columns={"n": "any_ind"}).drop(columns=["w", "i"])
    if sp is not None:
        g["conf"] = np.abs(np.maximum(g["a"], g["b"]))
    return g


def _combine(w: np.ndarray, i: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.select([w & i, w, i, n], ["indeterminate", "worse", "improved", "indeterminate"], "stable")


def calls_at(a: np.ndarray, b: np.ndarray, any_ind: np.ndarray, t: float) -> np.ndarray:
    """Finding-level three-class calls when every zone is re-thresholded at t."""
    return _combine(a > t, b > t, any_ind)


def match_labels(labels: pd.DataFrame, decisions: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Join expert change labels to decisions.

    ``labels``: pair_id, finding, label in {improved, stable, worse}, benchmark, and optional zone
    (null = finding-level label, matched to the zone-collapsed decision). Output columns: benchmark,
    pair_id, finding, label, subject_id, call, plus a/b/any_ind/conf when present in ``decisions``.
    Labels without a decision raise.
    """
    bad = set(labels["label"]) - set(CLASSES)
    if bad:
        raise EvaluationInputError(f"unknown change labels {bad}")
    lab = labels.copy()
    if "zone" in lab.columns and lab["zone"].notna().any():
        raise EvaluationInputError("zone-level labels are not supported yet; give finding-level labels")
    lab = lab.drop(columns=[c for c in ("zone",) if c in lab.columns])
    if lab.duplicated(["benchmark", "pair_id", "finding"]).any():
        raise EvaluationInputError("duplicate labels")
    m = lab.merge(decisions, on=["pair_id", "finding"], how="left", validate="many_to_one")
    if m["call"].isna().any():
        n = int(m["call"].isna().sum())
        raise EvaluationInputError(f"{n} labelled (pair, finding) have no decision")
    m["subject_id"] = m["pair_id"].map(pairs.set_index("pair_id")["subject_id"])
    if m["subject_id"].isna().any():
        raise EvaluationInputError("labelled pairs missing from the pairs table")
    return m


# ---------------------------------------------------------------- E2.3: metrics

def detection_metrics(label: np.ndarray, call: np.ndarray) -> dict:
    """Three-class metrics with abstention.

    Main metrics count an abstention (indeterminate) as a miss for recall and leave it out of
    precision: per-class recall, balanced accuracy (mean recall), macro-F1. ``*_decided`` versions
    use only decided items. Also returns the indeterminate rate and n.
    """
    label, call = np.asarray(label), np.asarray(call)
    ind_rate = float(np.mean(call == "indeterminate")) if len(call) else float("nan")
    out: dict = {"n": int(len(label)), "indeterminate_rate": ind_rate}
    dec = call != "indeterminate"
    for suffix, mask in (("", np.ones_like(dec)), ("_decided", dec)):
        rec, f1 = [], []
        for c in CLASSES:
            tp = int(np.sum((label == c) & (call == c) & mask))
            pos = int(np.sum((label == c) & mask))
            pred = int(np.sum((call == c) & mask))
            r = tp / pos if pos else float("nan")
            p = tp / pred if pred else float("nan")
            f = 2 * p * r / (p + r) if pos and pred and (p + r) > 0 else (0.0 if pos else float("nan"))
            out[f"recall_{c}{suffix}"] = r
            rec.append(r)
            f1.append(f)
        out[f"balanced_accuracy{suffix}"] = float(np.nanmean(rec)) if not all(np.isnan(rec)) else float("nan")
        out[f"macro_f1{suffix}"] = float(np.nanmean(f1)) if not all(np.isnan(f1)) else float("nan")
    return out


def risk_coverage(label: np.ndarray, call: np.ndarray, conf: np.ndarray, points: int) -> tuple[pd.DataFrame, float]:
    """Risk–coverage curve: decided items sorted by confidence (high first); risk = error rate of the
    top fraction. Coverage is relative to all items, so it stops at 1 - indeterminate rate.

    Returns (curve with ``points`` rows: coverage, risk), area under the full step curve (AURC,
    over decided items, normalised by their count).
    """
    label, call, conf = np.asarray(label), np.asarray(call), np.asarray(conf, float)
    dec = call != "indeterminate"
    n = len(label)
    if n == 0 or not dec.any():
        return pd.DataFrame(columns=["coverage", "risk"]), float("nan")
    order = np.argsort(-conf[dec], kind="stable")
    err = (label[dec] != call[dec])[order].astype(float)
    k = np.arange(1, len(err) + 1)
    risk = np.cumsum(err) / k
    aurc = float(risk.mean())
    idx = np.unique(np.linspace(1, len(err), points).round().astype(int)) - 1
    return pd.DataFrame({"coverage": (idx + 1) / n, "risk": risk[idx]}), aurc


# ---------------------------------------------------------------- E2.3: matched operating point

def stable_change_scores(joined_stable: pd.DataFrame, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Per stable row: max(s+, s-) (the score a threshold acts on) and whether it is indeterminate."""
    sp, sm = directional_scores(joined_stable, kind)
    return np.maximum(sp, sm), (joined_stable["decision"] == "indeterminate").to_numpy()


def matched_threshold(score: np.ndarray, indeterminate: np.ndarray, target: float, denominator: str,
                      weights: np.ndarray | None = None) -> float:
    """Smallest threshold t whose (weighted) false-change rate on stable rows, P(score > t), is <= target.

    Indeterminate rows are never flagged; with ``denominator == "decided"`` they are also left out of
    the denominator. Returns +inf if no finite threshold is needed (nothing may be flagged).
    """
    w = np.ones(len(score)) if weights is None else np.asarray(weights, float)
    den = w.sum() if denominator == "all" else w[~indeterminate].sum()
    if den <= 0:
        return float("inf")
    budget = target * den
    s = score[~indeterminate]
    ws = w[~indeterminate]
    if ws.sum() <= budget + 1e-12:  # every decided row may be flagged
        return float("-inf")
    order = np.argsort(-s, kind="stable")
    s, ws = s[order], ws[order]
    # t must sit at a value where the weight strictly above it fits the budget
    uniq_vals, first = np.unique(-s, return_index=True)  # descending distinct values
    cum = np.concatenate([[0.0], np.cumsum(ws)])
    above = cum[first]  # weight strictly greater than each distinct value
    ok = above <= budget + 1e-12
    vals = -uniq_vals
    # last distinct value (in descending order) whose strictly-above weight fits -> threshold there
    j = np.nonzero(ok)[0]
    if len(j) == 0:
        return float("inf")
    return float(vals[j[-1]])


def weighted_fcr(score: np.ndarray, indeterminate: np.ndarray, t: float, denominator: str,
                 weights: np.ndarray | None = None) -> float:
    w = np.ones(len(score)) if weights is None else np.asarray(weights, float)
    flag = (score > t) & ~indeterminate
    den = w.sum() if denominator == "all" else w[~indeterminate].sum()
    return float((w * flag).sum() / den) if den > 0 else float("nan")


def observed_fcr(decisions: pd.Series, denominator: str, weights: np.ndarray | None = None) -> float:
    w = np.ones(len(decisions)) if weights is None else np.asarray(weights, float)
    chg = decisions.isin(CHANGE).to_numpy()
    ind = (decisions == "indeterminate").to_numpy()
    den = w.sum() if denominator == "all" else w[~ind].sum()
    return float((w * chg).sum() / den) if den > 0 else float("nan")


def _sens(label: np.ndarray, call: np.ndarray, cls: str, w: np.ndarray) -> float:
    pos = (label == cls)
    den = (w * pos).sum()
    return float((w * (pos & (call == cls))).sum() / den) if den > 0 else float("nan")


def matched_comparison(ref_stable: pd.Series, ref_lab: pd.DataFrame,
                       cmp_score: np.ndarray, cmp_ind: np.ndarray, cmp_lab: pd.DataFrame,
                       stable_subjects: np.ndarray, denominator: str, margin: float,
                       n_boot: int, seed: int, ci_level: float) -> pd.DataFrame:
    """Sensitivity for worse and for improved: reference method vs a comparator at matched FCR.

    The reference keeps its own decisions; its false-change rate on stable rows is the target, and
    the comparator's threshold is set to the smallest one whose rate on the same rows does not
    exceed it. Non-inferiority: H0 diff = sens_ref - sens_cmp <= -margin; one-sided bootstrap
    p-value from a patient-cluster bootstrap that redoes the matching in every replicate; Holm over
    the two directions.

    Inputs: reference decisions on stable rows (aligned with ``cmp_score``/``cmp_ind`` and
    ``stable_subjects``); labelled tables from ``match_labels`` for both methods, aligned row by row
    (same benchmark, pair_id, finding order) with ``a``, ``b``, ``any_ind`` for the comparator.
    """
    if not (ref_lab[["pair_id", "finding"]].to_numpy() == cmp_lab[["pair_id", "finding"]].to_numpy()).all():
        raise EvaluationInputError("labelled tables of the two methods are not aligned")
    label = ref_lab["label"].to_numpy()
    ref_call = ref_lab["call"].to_numpy()
    a, b, ai = (cmp_lab[c].to_numpy() for c in ("a", "b", "any_ind"))

    def stat(ws: np.ndarray, wl: np.ndarray) -> tuple[float, float, dict]:
        target = observed_fcr(ref_stable, denominator, ws)
        t = matched_threshold(cmp_score, cmp_ind, target, denominator, ws)
        call = calls_at(a, b, ai, t)
        out = {}
        for cls in ("worse", "improved"):
            out[cls] = (_sens(label, ref_call, cls, wl), _sens(label, call, cls, wl))
        return target, t, out

    target, t, point = stat(np.ones(len(cmp_score)), np.ones(len(label)))
    cmp_fcr = weighted_fcr(cmp_score, cmp_ind, t, denominator)
    # one bootstrap over all patients of both tables
    subj = np.concatenate([np.asarray(stable_subjects), ref_lab["subject_id"].to_numpy()])
    W = cluster_weights(subj, n_boot, seed)
    ns = len(cmp_score)
    diffs = {"worse": np.empty(n_boot), "improved": np.empty(n_boot)}
    for r in range(n_boot):
        _, _, o = stat(W[r, :ns], W[r, ns:])
        for cls in diffs:
            diffs[cls][r] = o[cls][0] - o[cls][1]
    lo_q, hi_q = (1 - ci_level) / 2, 1 - (1 - ci_level) / 2
    rows = []
    for cls in ("worse", "improved"):
        d = diffs[cls][~np.isnan(diffs[cls])]
        sr, sc = point[cls]
        p = (1 + np.sum(d <= -margin)) / (len(d) + 1) if len(d) else float("nan")
        rows.append({"direction": cls, "target_fcr": target, "comparator_fcr": cmp_fcr, "threshold": t,
                     "sens_reference": sr, "sens_comparator": sc, "diff": sr - sc,
                     "ci_low": float(np.quantile(d, lo_q)) if len(d) else float("nan"),
                     "ci_high": float(np.quantile(d, hi_q)) if len(d) else float("nan"),
                     "p_noninferiority": float(p), "n_boot_valid": int(len(d))})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_noninferiority"].to_numpy())
    return out
