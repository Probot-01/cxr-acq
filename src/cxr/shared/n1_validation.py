"""N1 against the gold sets of T1.B2: labels, scores, intervals, disagreements and the proposal for the finding list.

Rules: DECISIONS.md, D-T1B2-2. Everything here works on tables in memory; the script reads and writes the files.

A *case* is one study and finding (study level), or one study, finding and zone (zone level), with a gold state and a
state of N1. The bar uses the gold states POS, NEG and UNM. Cases with gold UNC are left out of it and reported beside
it. UNM is a state of its own and never NEG.

These scores measure the reader N1 on the text alone. They say nothing about the MIMIC labels after the ImaGenome
override of T1.B1.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

import cxr.shared.reports_n1 as n1

STATES = n1.STATE_ORDER                                # the order of the rows (gold) and columns (N1) of every table
AT = {s: i for i, s in enumerate(STATES)}
BAR = ("POS", "NEG", "UNM")                            # the states of the bar
MEASURES = ("macro_f1", *(f"{m}_{s.lower()}" for s in BAR for m in ("precision", "recall", "f1")), "neg_as_unm",
            "unm_as_neg")
SPLIT_MEASURES = ("precision_pos", "precision_neg")    # all that the split by zone_inferred can show (R14)
IMAGENOME = "imagenome"
OPACITY = "lung_opacity"
VARIANTS = {"lunguage": ("with_resolved", "without_marked"),            # the bar without one rule, shown beside it
            IMAGENOME: ("strict_unc", "with_opacity")}
ALL = "all"                                            # the row of the overall macro-F1
REACHED, BELOW, TOO_FEW = "reaches the bar", "below the bar", "not enough gold"
NOT_VALIDATED = "keep, not validated"                  # the proposal for a finding with too little gold in every set
EPS = 1e-9                                             # rounding only: a macro-F1 of exactly the bar reaches it
STATEMENT = ("These scores measure N1 on the report text alone. They do not measure the MIMIC labels after the "
             "ImaGenome override of T1.B1.")
OPACITY_NOTE = ("the rule for lung opacity can only lower its POS precision here: true positives are set aside, false "
                "positives stay (Q5)")


class NothingReadError(RuntimeError):
    """No report of a gold study could be read, so there is nothing to score."""


# ---------------------------------------------------------------------------------------------
# N1 on the gold studies
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class N1Labels:
    """``rows``: C06 rows of the studies that could be read. ``lost``: (study, finding) -> mentions lost because their
    zone is not valid for the finding (R15). ``no_report``: study -> why there is nothing to read (R6)."""

    rows: pd.DataFrame
    lost: dict[tuple[str, str], int]
    no_report: dict[str, str]


def _lost(text: n1.StudyText, labels: Sequence[Mapping[str, str]]) -> Counter:
    """finding -> mentions that N1 dropped in this report. The same steps as ``reports_n1.label_study``."""
    out: Counter = Counter()
    for (_, side, clause), states in zip(text.clauses, labels, strict=True):
        named = [f for f, s in states.items() if f in n1.valid_pairs() and s != "UNM"]
        out.update(f for f, hit in n1.assign_zone(clause, named, side).items() if hit.rule == "invalid_zone")
    return out


def label_gold_studies(studies: pd.DataFrame,
                       read: Callable[[str | None], tuple[str | None, str | None]]) -> N1Labels:
    """Label the reports of ``studies`` (study_id, report_path) with N1, one at a time, without an ImaGenome table.

    ``read(report_path)`` gives (raw text, None) or (None, reason). Text is not kept and never appears in an error.
    """
    rows: list[dict] = []
    lost: dict[tuple[str, str], int] = {}
    no_report: dict[str, str] = {}
    for study, path in zip(studies["study_id"], studies["report_path"], strict=True):
        raw, reason = read(path)
        text = n1.study_clauses(raw) if raw is not None else None
        if text is None or text.reason:
            no_report[study] = reason or text.reason
            continue
        labels = n1.label_clauses([c for _, _, c in text.clauses])
        try:
            result = n1.label_study(study, text, labels)
        except n1.UnmentionedError:                    # its message names the study
            raise n1.UnmentionedError("N1 gave a row whose state does not fit its sentences") from None
        rows += result.rows
        if n := result.counts["invalid_zone"]:
            here = _lost(text, labels)
            if here.total() != n:
                raise RuntimeError(f"lost mentions per finding do not add up: {here.total()} instead of {n}")
            lost |= {(study, f): k for f, k in here.items()}
    if not rows:
        raise NothingReadError(f"none of {len(studies)} reports of gold studies could be read")
    table = pd.DataFrame(rows)
    if set(table["source"]) != {"text"}:
        raise RuntimeError("N1 used another source than the report text")
    return N1Labels(table, lost, no_report)


def study_cases(gold: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """``n1_gold.study_states`` with N1's strongest state over the zones. Studies without N1 rows are left out."""
    best = rows["state"].map(AT).groupby([rows["study_id"], rows["finding"]]).max()
    t = gold.rename(columns={"state": "gold"}).join(best.rename("n1"), on=["study_id", "finding"], how="inner")
    return t.assign(n1=t["n1"].map(dict(enumerate(STATES)))).reset_index(drop=True)


def zone_cases(gold: pd.DataFrame, subjects: Mapping[str, str], rows: pd.DataFrame) -> pd.DataFrame:
    """``n1_gold.zone_states`` with N1's state and zone_inferred. ``gold`` is None where a zone is not scored."""
    theirs = rows[["study_id", "finding", "zone", "state", "zone_inferred"]].rename(columns={"state": "n1"})
    t = gold.rename(columns={"state": "gold"}).merge(theirs, on=["study_id", "finding", "zone"], validate="1:1")
    return t.assign(subject_id=t["study_id"].map(subjects), marked=False)


# ---------------------------------------------------------------------------------------------
# scores and intervals
# ---------------------------------------------------------------------------------------------

def count_tables(cases: pd.DataFrame, patients: Sequence[str]) -> np.ndarray:
    """(patients, 4, 4): for each patient, how often gold state (row) and N1 state (column) meet."""
    out = np.zeros((len(patients), len(STATES), len(STATES)), dtype=np.int64)
    who = cases["subject_id"].map({p: i for i, p in enumerate(patients)})
    if who.isna().any():
        raise ValueError(f"{int(who.isna().sum())} cases of patients who are not in the list")
    np.add.at(out, (who.to_numpy(dtype=np.int64), cases["gold"].map(AT).to_numpy(dtype=np.int64),
                    cases["n1"].map(AT).to_numpy(dtype=np.int64)), 1)
    return out


def resample(tables: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(resamples, 4, 4): the tables of the patients drawn, added up. ``weights``: (resamples, patients)."""
    return np.tensordot(weights, tables, axes=1)


def scores(tables: np.ndarray) -> dict[str, np.ndarray]:
    """Every measure of MEASURES for tables of shape (..., 4, 4).

    F1 is 2TP / (2TP + FP + FN). A state without gold cases has no recall and no F1, a state that N1 never gives has no
    precision (nan). A UNC of N1 is wrong here; ``fold_unc`` decides before whether it counts as POS.
    """
    t = tables[..., [AT[s] for s in BAR], :].astype(float)              # gold UNC is left out
    out: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, s in enumerate(BAR):
            hit, gold, given = t[..., i, AT[s]], t[..., i, :].sum(-1), t[..., :, AT[s]].sum(-1)
            low = s.lower()
            out[f"precision_{low}"], out[f"recall_{low}"] = hit / given, hit / gold
            out[f"f1_{low}"] = np.where(gold > 0, 2 * hit / (gold + given), np.nan)
        neg, unm = t[..., BAR.index("NEG"), :], t[..., BAR.index("UNM"), :]
        out["neg_as_unm"] = neg[..., AT["UNM"]] / neg.sum(-1)
        out["unm_as_neg"] = unm[..., AT["NEG"]] / unm.sum(-1)
    out["macro_f1"] = sum(out[f"f1_{s.lower()}"] for s in BAR) / len(BAR)
    return out


def interval(values: np.ndarray, ci: float) -> tuple[float, float, int]:
    """(low, high, usable resamples): percentile interval over the resamples that have a value."""
    ok = values[np.isfinite(values)]
    if len(ok) < 2:
        return float("nan"), float("nan"), len(ok)
    low, high = np.quantile(ok, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(low), float(high), len(ok)


# ---------------------------------------------------------------------------------------------
# rules of D-T1B2-2
# ---------------------------------------------------------------------------------------------

def fold_unc(gold_set: str, unc_is_pos: bool, rules: str = "bar") -> bool:
    """True if a UNC of N1 counts as POS: ImaGenome counts probable findings as present (Q3)."""
    return unc_is_pos and gold_set == IMAGENOME and rules != "strict_unc"


def select(cases: pd.DataFrame, rules: str, fold: bool) -> pd.DataFrame:
    """The cases that count under ``rules``: "bar", or the bar without one of its rules."""
    keep = cases["aside"] == ""
    if rules == "with_resolved":
        keep |= cases["aside"] == "resolved"
    elif rules == "with_opacity":
        keep |= cases["aside"] == "opacity"
    elif rules == "without_marked":
        keep &= ~cases["marked"].astype(bool)
    t = cases[keep & cases["gold"].notna()]
    return t.assign(n1=t["n1"].where(t["n1"] != "UNC", "POS")) if fold else t


def _counts(t: pd.DataFrame) -> dict[str, int]:
    """Cases, studies and patients for each gold state, what N1 gave, and how N1 read the cases with gold UNC."""
    bar, unc = t[t["gold"] != "UNC"], t[t["gold"] == "UNC"]
    out: dict[str, int] = {}
    for s in (*BAR, "UNC"):
        mine, low = t[t["gold"] == s], s.lower()
        out |= {low: len(mine), f"studies_{low}": mine["study_id"].nunique(),
                f"patients_{low}": mine["subject_id"].nunique()}
    out |= {f"n1_{s.lower()}": int((bar["n1"] == s).sum()) for s in STATES}
    return out | {f"unc_as_{s.lower()}": int((unc["n1"] == s).sum()) for s in STATES}


def metric_table(gold_set: str, cases: pd.DataFrame, zones: pd.DataFrame, patients: Sequence[str],
                 weights: np.ndarray, *, unc_is_pos: bool, min_gold: int, bar: float, ci: float) -> pd.DataFrame:
    """One row per level, set of rules and finding, with every measure and its interval.

    level "study": rules "bar" (decides), and the bar without each rule. level "zone": rules "bar", "place stated" and
    "place inferred" (the split by zone_inferred, precision only). The row with finding "all" holds the mean macro-F1
    of the findings with enough gold. ``patients``: every patient with a scored study; ``weights``: (resamples,
    patients), the same for all rows. The macro-F1 is empty where a state has fewer than ``min_gold`` studies.
    """
    out: list[dict] = []
    overall: list[tuple[float, np.ndarray]] = []
    findings = list(dict.fromkeys(cases["finding"]))

    def add(level: str, rules: str, finding: str, every: pd.DataFrame, only: Sequence[str] = MEASURES) -> None:
        t = select(every, rules, fold_unc(gold_set, unc_is_pos, rules))
        tables = count_tables(t, patients)
        point, boot = scores(tables.sum(axis=0)), scores(resample(tables, weights))
        n = _counts(t)
        enough = all(n[f"studies_{s.lower()}"] >= min_gold for s in BAR)
        decides = level == "study" and rules == "bar"
        result = "" if not decides else TOO_FEW if not enough else (
            REACHED if point["macro_f1"] >= bar - EPS else BELOW)
        row = {"gold_set": gold_set, "level": level, "rules": rules, "finding": finding, "result": result, **n,
               "set_aside": int((every["aside"] != "").sum() - (t["aside"] != "").sum()),
               "marked": int(t["marked"].sum()),
               "not_scored": int((every["gold"].isna() & (every["aside"] == "")).sum())}
        for m in MEASURES:
            shown = m in only and (enough or m != "macro_f1")
            low, high, usable = interval(boot[m], ci) if shown else (np.nan, np.nan, 0)
            row |= {m: float(point[m]) if shown else np.nan, f"{m}_low": low, f"{m}_high": high}
            if m == "macro_f1":
                row["macro_f1_resamples"] = usable
        row["note"] = OPACITY_NOTE if (gold_set, finding, level, rules) == (IMAGENOME, OPACITY, "study", "bar") else ""
        out.append(row)
        if decides and enough:
            overall.append((row["macro_f1"], boot["macro_f1"]))

    for f in findings:
        mine = cases[cases["finding"] == f]
        add("study", "bar", f, mine)
        for rules in VARIANTS[gold_set]:
            if (rules == "with_opacity" and f != OPACITY) or (rules == "strict_unc" and not unc_is_pos):
                continue
            add("study", rules, f, mine)
    for f in dict.fromkeys(zones["finding"]):
        mine = zones[zones["finding"] == f]
        add("zone", "bar", f, mine)
        for rules, inferred in (("place stated", False), ("place inferred", True)):
            given = mine[(mine["n1"] != "UNM") & (mine["zone_inferred"].astype(bool) == inferred)]
            add("zone", rules, f, given, only=SPLIT_MEASURES)
    row = {"gold_set": gold_set, "level": "study", "rules": "bar", "finding": ALL, "result": "", "note": "",
           "n_findings": len(overall), "macro_f1": np.nan}
    if overall:
        low, high, usable = interval(np.mean([b for _, b in overall], axis=0), ci)
        row |= {"macro_f1": float(np.mean([p for p, _ in overall])), "macro_f1_low": low, "macro_f1_high": high,
                "macro_f1_resamples": usable}
    return pd.DataFrame([*out, row])


def _decisive(table: pd.DataFrame) -> pd.DataFrame:
    return table[(table["level"] == "study") & (table["rules"] == "bar")]


def propose(table: pd.DataFrame) -> dict[str, str]:
    """finding -> "keep", "remove" or NOT_VALIDATED. A finding must reach the bar in every gold set that has enough
    gold for it; without enough gold in any set it stays, marked. This is a proposal: nothing here changes the finding
    list."""
    t = _decisive(table)
    out = {}
    for f, results in t[t["finding"] != ALL].groupby("finding", sort=False)["result"]:
        got = set(results)
        out[f] = "remove" if BELOW in got else "keep" if REACHED in got else NOT_VALIDATED
    return out


def gate(table: pd.DataFrame, wanted: float) -> dict:
    """The overall macro-F1 for G-P1: the lower gold set decides. A gold set without a value is named, never skipped
    silently."""
    t = _decisive(table)
    t = t[t["finding"] == ALL].set_index("gold_set")["macro_f1"].astype(float)
    has = t.dropna()
    lowest = str(has.idxmin()) if len(has) else None
    value = float(has.min()) if len(has) else None
    return {"wanted": wanted, "value": value, "gold_set": lowest,
            "reached": value is not None and value >= wanted - EPS,
            "without_enough_gold": [str(s) for s in t.index[t.isna()]]}


# ---------------------------------------------------------------------------------------------
# disagreements, for KVS to read
# ---------------------------------------------------------------------------------------------

def _kind(gold: str, state: str) -> int:
    """0: POS against NEG. 1: NEG against UNM. 2: everything else."""
    return {frozenset(("POS", "NEG")): 0, frozenset(("NEG", "UNM")): 1}.get(frozenset((gold, state)), 2)


def _wrong(cases: pd.DataFrame, fold: bool) -> pd.DataFrame:
    """The cases of the bar that N1 got wrong. ``n1`` keeps N1's own word; ``as_scored`` is what was compared."""
    t = select(cases, "bar", fold)
    t = t.assign(as_scored=t["n1"], n1=cases.loc[t.index, "n1"])
    return t[(t["gold"] != "UNC") & (t["gold"] != t["as_scored"])]


def disagreements(cases: Mapping[str, pd.DataFrame], zones: Mapping[str, pd.DataFrame], rows: pd.DataFrame, *,
                  unc_is_pos: bool, size: int, per_set: int) -> pd.DataFrame:
    """At most ``size`` cases where gold and N1 differ, ``per_set`` from each gold set; the other set fills up (Q6).

    Order: POS against NEG, then NEG against UNM, then the rest; within each by the number of wrong zones, then by ids
    (A6). ``zones`` shows the wrong zones as gold/N1. Holds ids, so for a local file only. No report text.
    """
    support = rows.set_index(["study_id", "finding", "state"])["sentence_ids"].sort_index()
    columns = ["gold_set", "rank", "study_id", "subject_id", "finding", "gold", "n1", "n_wrong_zones", "zones",
               "sentence_ids"]
    each = []
    for name, c in cases.items():
        fold = fold_unc(name, unc_is_pos)
        t = _wrong(c.reset_index(drop=True), fold)
        z = _wrong(zones[name].reset_index(drop=True), fold)
        text = (z["zone"] + " " + z["gold"].astype(str) + "/" + z["n1"]).groupby([z["study_id"], z["finding"]])
        places = {k: list(v) for k, v in text}
        keys = list(zip(t["study_id"], t["finding"], strict=True))
        t = t.assign(gold_set=name, zones=["; ".join(places.get(k, ())) for k in keys],
                     n_wrong_zones=[len(places.get(k, ())) for k in keys],
                     kind=[_kind(a, b) for a, b in zip(t["gold"], t["as_scored"], strict=True)],
                     sentence_ids=[" ".join(map(str, sorted({i for ids in support.loc[[(*k, s)]] for i in ids})))
                                   if s != "UNM" else "" for k, s in zip(keys, t["n1"], strict=True)])
        t = t.sort_values(["kind", "n_wrong_zones", "study_id", "finding"], ascending=[True, False, True, True])
        each.append(t.assign(rank=range(1, len(t) + 1)))
    free = size - sum(min(len(t), per_set) for t in each)
    picked = []
    for t in each:
        extra = min(max(len(t) - per_set, 0), free)
        free -= extra
        picked.append(t.head(per_set + extra))
    return pd.concat(picked, ignore_index=True)[columns].astype({"rank": int, "n_wrong_zones": int})


# ---------------------------------------------------------------------------------------------
# text for DECISIONS.md
# ---------------------------------------------------------------------------------------------

def shown(row: Mapping, measure: str = "macro_f1") -> str:
    """"0.91 [0.85, 0.95]", or the reason why there is no value."""
    if not np.isfinite(row[measure]):
        return str(row.get("result") or "") or "no value"
    return f"{row[measure]:.3f} [{row[measure + '_low']:.3f}, {row[measure + '_high']:.3f}]"


def decision_text(table: pd.DataFrame, info: Mapping) -> str:
    """The entry that KVS and Saad may put into DECISIONS.md. Counts and scores only."""
    t = _decisive(table)
    sets = list(dict.fromkeys(t["gold_set"]))
    of = {(r["gold_set"], r["finding"]): r for r in t.to_dict("records")}
    g = gate(table, info["gate"])
    kind = "" if info["run_type"] == "real" else f" ({info['run_type']} data, NOT a result)"
    lines = [f"## D-T1B2-? (date) Finding list after the validation of N1, round {info['round']} - PROPOSED{kind}",
             f"- Measured: backend {info['backend']['name']} {info['backend']['version']}, mapping "
             f"{info['map_status']}, split hash {info['split_hash']}.",
             *(f"- SHA-256 of {name}: {sha}" for name, sha in info["sha256"].items()),
             f"- {info['statement']}",
             f"- Bar: macro-F1 of at least {info['bar']:.2f} in every gold set with enough gold. In brackets: "
             f"{info['ci']:.0%} interval over resampled patients.",
             "", "| Finding | Proposal | " + " | ".join(f"Macro-F1, {s}" for s in sets) + " |",
             "|---|---|" + "---|" * len(sets)]
    lines += [f"| {f} | {p} | " + " | ".join(shown(of[(s, f)]) for s in sets) + " |"
              for f, p in propose(table).items()]
    lines += ["", *(f"- Overall macro-F1, {s}: {shown(of[(s, ALL)])} over {int(of[(s, ALL)]['n_findings'])} findings "
                    "with enough gold." for s in sets)]
    lines.append(f"- Gate G-P1 (at least {g['wanted']:.2f}, lower gold set): "
                 + (f"{'reached' if g['reached'] else 'NOT reached'}, {g['value']:.3f} in {g['gold_set']}."
                    if g["value"] is not None else "no value, KVS and Saad decide."))
    if g["without_enough_gold"]:
        lines.append(f"- Without enough gold for any finding: {', '.join(g['without_enough_gold'])}. "
                     + ("KVS and Saad decide." if g["value"] is None else "The other gold set decides alone."))
    return "\n".join([*lines, "Sign-off: KVS: not yet. Saad: not yet.", ""])
