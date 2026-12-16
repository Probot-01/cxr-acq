"""The seven leakage controls of the implementation plan (Section 5). Each check returns a list of
problems (empty = pass); ``run_all`` runs those whose inputs are given and raises on any failure.

Checks 4 and 5 need tables that exist only later (retrieval neighbours in P4, bank and
calibration tables); they are implemented now so the bank and gate code can call them.
Check 6 (test lock) is enforced in ``cxr.shared.io`` and tested there.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


class LeakageError(AssertionError):
    pass


def check_one_split_per_subject(split: pd.DataFrame) -> list[str]:
    """1. No subject_id in more than one split."""
    n = split.groupby("subject_id")["split"].nunique()
    bad = list(n[n > 1].index)
    return [f"check1: {len(bad)} patients in more than one split, e.g. {bad[:3]}"] if bad else []


def check_benchmarks_in_test(split: pd.DataFrame, benchmark_subjects: Iterable[str]) -> list[str]:
    """2. Every benchmark patient is in test with held_out_benchmark=True."""
    bench = set(benchmark_subjects)
    s = split.set_index("subject_id")
    missing = sorted(bench - set(s.index))
    inb = s.loc[sorted(bench & set(s.index))]
    wrong = list(inb.index[(inb["split"] != "test") | (~inb["held_out_benchmark"].astype(bool))])
    out = []
    if missing:
        out.append(f"check2: {len(missing)} benchmark patients missing from the split")
    if wrong:
        out.append(f"check2: {len(wrong)} benchmark patients not in test/flagged, e.g. {wrong[:3]}")
    return out


def check_pairs_and_retakes(pairs: pd.DataFrame, retakes: pd.DataFrame, images: pd.DataFrame) -> list[str]:
    """3. No pair within one study; every retake inside one study; pairs never cross patients."""
    out = []
    n = int((pairs["prior_study"] == pairs["current_study"]).sum())
    if n:
        out.append(f"check3: {n} pairs with prior_study == current_study")
    study_of = images.set_index("dicom_id")["study_id"]
    subj_of = images.set_index("dicom_id")["subject_id"]
    if len(retakes):
        bad = (retakes["dicom_a"].map(study_of) != retakes["study_id"]) | \
              (retakes["dicom_b"].map(study_of) != retakes["study_id"])
        if bad.any():
            out.append(f"check3: {int(bad.sum())} retakes with an image outside their study")
    if len(pairs):
        cross = (pairs["prior_dicom"].map(subj_of) != pairs["subject_id"]) | \
                (pairs["current_dicom"].map(subj_of) != pairs["subject_id"])
        if cross.any():
            out.append(f"check3: {int(cross.sum())} pairs whose images belong to another patient")
    return out


def check_no_own_patient_neighbours(neighbours: pd.DataFrame) -> list[str]:
    """4. A retrieval query never returns its own patient (columns query_subject, neighbour_subject)."""
    n = int((neighbours["query_subject"] == neighbours["neighbour_subject"]).sum())
    return [f"check4: {n} neighbours from the query's own patient"] if n else []


ROLE_SPLIT = {"scorer_train": {"fit"}, "bank": {"fit"}, "gate_cal": {"cal_p1"}, "p2_cal": {"cal_p2"},
              "threshold_tuning": {"val"}}


def check_roles(usage: pd.DataFrame, split: pd.DataFrame) -> list[str]:
    """5. Each table role reads only its split (columns subject_id, role); cal_p1 and cal_p2 are disjoint."""
    out = []
    m = split.set_index("subject_id")["split"]
    u = usage.assign(split=usage["subject_id"].map(m))
    for role, allowed in ROLE_SPLIT.items():
        bad = u[(u["role"] == role) & ~u["split"].isin(allowed)]
        if len(bad):
            out.append(f"check5: role {role} uses {len(bad)} rows outside {sorted(allowed)}")
    both = set(split.loc[split["split"] == "cal_p1", "subject_id"]) & set(split.loc[split["split"] == "cal_p2",
                                                                                     "subject_id"])
    if both:
        out.append(f"check5: {len(both)} patients in both cal_p1 and cal_p2")
    return out


def check_external_not_in_training(table: pd.DataFrame, id_column: str, allowed_sources: Iterable[str]) -> list[str]:
    """7. External sets (by source prefix) never appear in a training, bank or calibration table."""
    allowed = set(allowed_sources)
    src = table[id_column].astype(str).str.split(":", n=1).str[0]
    bad = sorted(set(src) - allowed)
    return [f"check7: sources {bad} found in {id_column}; allowed {sorted(allowed)}"] if bad else []


def run_all(split: pd.DataFrame, benchmark_subjects: Iterable[str] | None = None,
            pairs: pd.DataFrame | None = None, retakes: pd.DataFrame | None = None,
            images: pd.DataFrame | None = None, raise_on_fail: bool = True) -> list[str]:
    problems = check_one_split_per_subject(split)
    if benchmark_subjects is not None:
        problems += check_benchmarks_in_test(split, benchmark_subjects)
    if pairs is not None and retakes is not None and images is not None:
        problems += check_pairs_and_retakes(pairs, retakes, images)
    if problems and raise_on_fail:
        raise LeakageError("; ".join(problems))
    return problems
