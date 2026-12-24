"""E2.6 robustness (and the optional E2.7 prior-mention masking) on the frozen decision path (T6.A3).

Every perturbation reruns the T4.A2 path (frozen T4.A1 reference, Mondrian CQR on cal_p2 stable
rows, BH, six-way decision) on a perturbed copy of the Paper 2 input table, then scores the
decisions with the T5 evaluation code (E2.2 false-change rate per stratum on stable pairs, E2.3
three-class detection on expert labels). Results are reported next to the unperturbed baseline from
the same run, so each number is a change relative to E2.2/E2.3.

Perturbations (one config file each, ``kind``):

* ``none``: baseline.
* ``descriptor_noise``: Gaussian noise with sd = ``level`` x (sd of the descriptor over cal_p2 films)
  added per film to the raw descriptors (g0 and dg recomputed), on ``apply_to`` = eval | cal | both.
* ``changed_injection``: changed (pair, finding, zone) rows from ``changed_rows`` (cal_p2 pairs with a
  known change, e.g. ImaGenome worsened/improved) are added to the calibration set so that they make
  up ``level`` (0.05, 0.10, 0.20) of it.
* ``cal_subsample``: keep a share ``level`` of calibration patients (``repeats`` draws).
* ``scorer_swap``: Delta s from another scorer (``scores`` file and ``score_col``); the reference is
  refitted on fit stable rows with the frozen T4.A1 LightGBM parameters, then recalibrated.
* ``c1_only_apap``: the AP>AP stratum is calibrated on C1 (same-session retake) rows only.
* ``mask_prior_mentions`` (E2.7): a share ``level`` of prior POS mentions on eval rows become UNM.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cxr.paper2.conformal import MondrianConformal, stratum_labels
from cxr.paper2.decide import decide, descriptor_bounds, to_c13
from cxr.paper2.evaluation import (
    detection_metrics,
    false_change_by_stratum,
    finding_level,
    join_stable,
    match_labels,
    pair_strata,
    worst_stratum,
)
from cxr.paper2.inputs import descriptor_columns
from cxr.paper2.reference import QuantileReference

KINDS = ("none", "descriptor_noise", "changed_injection", "cal_subsample", "scorer_swap", "c1_only_apap",
         "mask_prior_mentions")
KEY = ["pair_id", "finding", "zone"]


class Perturbation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    kind: str = Field(pattern="^(" + "|".join(KINDS) + ")$")
    experiment: str = Field("E2.6", pattern="^E2\\.[67]$")
    levels: list[float] = [0.0]
    repeats: int = Field(1, ge=1)
    apply_to: str = Field("eval", pattern="^(eval|cal|both)$")      # descriptor_noise only
    changed_rows: str | None = None                                  # changed_injection only
    scores: str | None = None                                        # scorer_swap only
    score_col: str = Field("prob", pattern="^(prob|logit)$")         # scorer_swap only
    absent_threshold: dict[str, float] | None = None                 # scorer_swap: thresholds in the new score units
    apap_stratum: str = "AP>AP"                                      # c1_only_apap only
    description: str = ""

    @model_validator(mode="after")
    def _needs(self):
        if self.kind == "changed_injection" and not self.changed_rows:
            raise ValueError("changed_injection needs changed_rows")
        if self.kind == "scorer_swap" and not self.scores:
            raise ValueError("scorer_swap needs scores")
        if self.kind in ("changed_injection", "cal_subsample", "mask_prior_mentions", "descriptor_noise"):
            if any(not 0 <= x <= 1 and self.kind != "descriptor_noise" for x in self.levels):
                raise ValueError(f"{self.kind}: levels are shares in [0, 1]")
        if self.kind == "mask_prior_mentions" and self.experiment != "E2.7":
            raise ValueError("mask_prior_mentions is E2.7")
        return self


@dataclass
class Frozen:
    """What stays fixed across perturbations: the T4.A2 settings and the T4.A1 reference bundle."""

    alpha: float
    n_min: int
    strata_mode: str
    strata_by_finding: bool
    q_bh: float
    ood_percentiles: tuple[float, float]
    w_max: dict
    absent_threshold: dict
    descriptors: list[str]
    reference: QuantileReference
    lgbm_params: dict
    seed: int


def decide_rows(fz: Frozen, cal: pd.DataFrame, rows: pd.DataFrame, reference: QuantileReference | None = None,
                absent_threshold: dict | None = None, run_id: str = "e2_6") -> pd.DataFrame:
    """T4.A2 path: calibrate on ``cal`` stable rows, decide ``rows``; returns C13 rows."""
    ref = reference or fz.reference
    mc = MondrianConformal(fz.alpha, fz.n_min, fz.strata_mode, fz.strata_by_finding, fz.seed)
    mc.calibrate(cal, ref.interval(cal))
    iv = ref.interval(rows)
    bounds = descriptor_bounds(cal, descriptor_columns(fz.descriptors), *fz.ood_percentiles)
    thr = fz.absent_threshold if absent_threshold is None else absent_threshold
    dec = decide(rows, iv, mc.apply(rows, iv), bounds, fz.w_max, thr, fz.q_bh)
    return to_c13(rows, iv, dec, run_id)


# ------------------------------------------------------------------------------------ perturbations

def _film_noise(t: pd.DataFrame, descriptors: list[str], sd: dict[str, float], level: float,
                rng: np.random.Generator) -> pd.DataFrame:
    """Add per-film noise to the raw descriptors behind g0_<d> and dg_<d>."""
    t = t.copy()
    films = pd.unique(pd.concat([t["prior_dicom"], t["current_dicom"]]))
    for d in descriptors:
        e = pd.Series(rng.normal(0.0, level * sd[d], len(films)), index=films)
        e0, e1 = t["prior_dicom"].map(e).to_numpy(), t["current_dicom"].map(e).to_numpy()
        t[f"g0_{d}"] = t[f"g0_{d}"] + e0
        t[f"dg_{d}"] = t[f"dg_{d}"] + (e1 - e0)
    return t


def film_sd(cal: pd.DataFrame, descriptors: list[str]) -> dict[str, float]:
    """sd of each raw descriptor over the prior films of the calibration rows (one value per film)."""
    f = cal.drop_duplicates("prior_dicom")
    return {d: float(np.nanstd(f[f"g0_{d}"].to_numpy(float))) for d in descriptors}


def inject_changed(cal: pd.DataFrame, changed: pd.DataFrame, share: float, rng: np.random.Generator) -> tuple[
        pd.DataFrame, int]:
    """Add changed rows so that they are ``share`` of the calibration set. Returns (cal, n added);
    fewer are added (and the shortfall is visible in n added) when not enough changed rows exist."""
    if share <= 0:
        return cal, 0
    n_target = int(round(share / (1 - share) * len(cal)))
    pool = changed.reset_index(drop=True)
    k = min(n_target, len(pool))
    add = pool.iloc[np.sort(rng.choice(len(pool), size=k, replace=False))].assign(stable=True, population="C2")
    return pd.concat([cal, add], ignore_index=True), k


def subsample_patients(cal: pd.DataFrame, share: float, rng: np.random.Generator) -> pd.DataFrame:
    subj = np.sort(cal["subject_id"].unique())
    k = max(1, int(round(share * len(subj))))
    keep = set(rng.choice(subj, size=k, replace=False))
    return cal[cal["subject_id"].isin(keep)]


def c1_only(cal: pd.DataFrame, fz: Frozen, stratum: str) -> pd.DataFrame:
    _, coarse = stratum_labels(cal, fz.strata_mode, fz.strata_by_finding)
    in_s = coarse.str.endswith(stratum) if fz.strata_by_finding else coarse.eq(stratum)
    return cal[~in_s | cal["population"].eq("C1")]


def mask_prior(rows: pd.DataFrame, share: float, rng: np.random.Generator) -> tuple[pd.DataFrame, int]:
    rows = rows.copy()
    pos = np.nonzero(rows["prior_state"].eq("POS").to_numpy())[0]
    k = int(round(share * len(pos)))
    if k:
        ix = rng.choice(pos, size=k, replace=False)
        rows.iloc[ix, rows.columns.get_loc("prior_state")] = "UNM"
    return rows, k


# ------------------------------------------------------------------------------------ evaluation

@dataclass
class EvalTargets:
    """Eval-split pairs (C03 rows), their stable rows (C11 key + population) and expert labels."""

    pairs: pd.DataFrame
    stable: pd.DataFrame
    labels: pd.DataFrame
    strata: list[str]
    cross_posture: bool
    populations: list[str]
    denominator: str
    cp_confidence: float
    max_upper_bound: float
    benchmarks: list[str]


def score(c13: pd.DataFrame, tg: EvalTargets, alpha: float) -> dict:
    """E2.2 worst-stratum FCR (population C1+C2, else the first listed) and E2.3 metrics per benchmark."""
    st = pair_strata(tg.pairs, tg.strata, tg.cross_posture)
    have = tg.stable.merge(c13[KEY], on=KEY)   # a scorer swap can lose rows without a score on both films
    joined = join_stable(have, c13, st)
    per = false_change_by_stratum(joined, tg.populations, tg.strata, tg.denominator, tg.cp_confidence)
    worst = worst_stratum(per, alpha, tg.max_upper_bound)
    pop = "C1+C2" if "C1+C2" in tg.populations else tg.populations[0]
    w = worst[worst["population"] == pop].iloc[0]
    out = {"n_stable_rows": len(have), "population": pop, "worst_stratum": w["worst_stratum"],
           "worst_fcr": float(w["worst_fcr"]),
           "worst_cp_upper": float(w["worst_cp_upper"]), "bound_met": bool(w["all_strata_within_bound"])}
    p = per[per["population"] == pop]
    for r in p.itertuples(index=False):
        out[f"fcr[{r.stratum}]"] = getattr(r, "fcr", np.nan)
    lab = match_labels(tg.labels, finding_level(c13), tg.pairs) if len(tg.labels) else pd.DataFrame()
    for b in tg.benchmarks:
        g = lab[lab["benchmark"] == b] if len(lab) else lab
        m = detection_metrics(g["label"].to_numpy(), g["call"].to_numpy()) if len(g) else {}
        for k in ("recall_worse", "recall_improved", "macro_f1", "indeterminate_rate"):
            out[f"{b}.{k}"] = m.get(k, np.nan)
    return out


def run_perturbation(p: Perturbation, fz: Frozen, table: pd.DataFrame, eval_split: str, tg: EvalTargets,
                     load_table: Callable[[str, str], pd.DataFrame] | None = None,
                     changed: pd.DataFrame | None = None) -> list[dict]:
    """All levels x repeats of one perturbation. ``table``: unperturbed input table (fit, cal_p2 and
    the eval split). ``load_table(scores_path, score_col)`` rebuilds it for a scorer swap."""
    rows = []
    cal0 = table[(table["split"] == "cal_p2") & table["stable"]]
    ev0 = table[table["split"] == eval_split]
    if cal0.empty or ev0.empty:
        raise ValueError(f"need cal_p2 stable rows and {eval_split} rows")
    sd = film_sd(cal0, fz.descriptors)
    for level in p.levels:
        for rep in range(p.repeats):
            rng = np.random.default_rng([fz.seed, rep, int(round(level * 1e6))])
            cal, ev, ref, thr, info = cal0, ev0, None, None, {}
            if p.kind == "descriptor_noise":
                if p.apply_to in ("cal", "both"):
                    cal = _film_noise(cal, fz.descriptors, sd, level, rng)
                if p.apply_to in ("eval", "both"):
                    ev = _film_noise(ev, fz.descriptors, sd, level, rng)
            elif p.kind == "changed_injection":
                cand = table[table["split"] == "cal_p2"].merge(changed[KEY].drop_duplicates(), on=KEY)
                cal, k = inject_changed(cal, cand[~cand["stable"]], level, rng)
                info = {"n_injected": k, "n_injected_target": int(round(level / (1 - level) * len(cal0)))
                        if level < 1 else None}
            elif p.kind == "cal_subsample":
                cal = subsample_patients(cal, level, rng)
            elif p.kind == "scorer_swap":
                t2 = load_table(p.scores, p.score_col)
                fit = t2[(t2["split"] == "fit") & t2["stable"]]
                ref = QuantileReference(fz.alpha, "lgbm", fz.lgbm_params, tuple(fz.descriptors), fz.seed,
                                        f"reference_lgbm[{p.name}]").fit(fit)
                cal = t2[(t2["split"] == "cal_p2") & t2["stable"]]
                ev = t2[t2["split"] == eval_split]
                thr = p.absent_threshold if p.absent_threshold is not None else {}
            elif p.kind == "c1_only_apap":
                cal = c1_only(cal, fz, p.apap_stratum)
            elif p.kind == "mask_prior_mentions":
                ev, k = mask_prior(ev, level, rng)
                info = {"n_masked": k}
            c13 = decide_rows(fz, cal.reset_index(drop=True), ev.reset_index(drop=True), ref, thr)
            res = score(c13, tg, fz.alpha)
            dist = c13["decision"].value_counts(normalize=True)
            rows.append({"perturbation": p.name, "kind": p.kind, "experiment": p.experiment, "level": level,
                         "repeat": rep, "n_cal_rows": len(cal), "n_cal_patients": cal["subject_id"].nunique(),
                         **info, **res, **{f"share_{d}": float(dist.get(d, 0.0)) for d in
                                           ("stable", "worse", "new", "improved", "resolved", "indeterminate")}})
    return rows


def relative(results: pd.DataFrame, baseline: pd.Series, metrics: list[str]) -> pd.DataFrame:
    """Mean (and range over repeats) per perturbation and level, with the change from baseline."""
    g = results.groupby(["perturbation", "kind", "experiment", "level"], sort=False)
    rows = []
    for (name, kind, exp, level), d in g:
        r = {"perturbation": name, "kind": kind, "experiment": exp, "level": level, "repeats": len(d)}
        for m in metrics:
            if m not in d:
                continue
            v = pd.to_numeric(d[m], errors="coerce")
            r[m] = float(v.mean())
            r[f"{m}_min"], r[f"{m}_max"] = float(v.min()), float(v.max())
            r[f"d_{m}"] = r[m] - float(baseline.get(m, np.nan))
        r["bound_met_all"] = bool(d["bound_met"].all())
        rows.append(r)
    return pd.DataFrame(rows)
