"""Leakage suite (T1.A2). Run on fixtures here; on the approved machine the same checks run in
scripts/t1a2_build_split.py on real tables and at every gate."""

import pandas as pd
import pytest

from cxr.shared import leakage
from cxr.shared import manifest as mf
from cxr.shared.split import assign_split, move_benchmarks
from tests.synthetic_mimic import metadata


@pytest.fixture
def world():
    images = mf.build_images(metadata(), "mimic")
    studies = mf.build_studies(images)
    pairs = mf.build_pairs(images, studies)
    retakes = mf.build_retakes(images, 60)
    bench = {"mimic:10000002"}
    split = move_benchmarks(assign_split(images["subject_id"], "salt", {"fit": (0, 59), "val": (60, 69),
                                         "cal_p1": (70, 74), "cal_p2": (75, 79), "test": (80, 99)}), bench)
    return split, bench, pairs, retakes, images


def test_clean_world_passes(world):
    assert leakage.run_all(*world) == []


def test_patient_in_two_splits_fails(world):
    split, bench, pairs, retakes, images = world
    dup = split.iloc[[0]].assign(split="test" if split.iloc[0]["split"] != "test" else "fit")
    with pytest.raises(leakage.LeakageError, match="check1"):
        leakage.run_all(pd.concat([split, dup]), bench, pairs, retakes, images)


def test_benchmark_outside_test_fails(world):
    split, bench, pairs, retakes, images = world
    bad = split.copy()
    bad.loc[bad["subject_id"] == "mimic:10000002", "split"] = "fit"
    with pytest.raises(leakage.LeakageError, match="check2"):
        leakage.run_all(bad, bench, pairs, retakes, images)


def test_same_study_pair_fails(world):
    split, bench, pairs, retakes, images = world
    bad = pairs.copy()
    bad.loc[0, "current_study"] = bad.loc[0, "prior_study"]
    with pytest.raises(leakage.LeakageError, match="check3"):
        leakage.run_all(split, bench, bad, retakes, images)


def test_retake_across_studies_fails(world):
    split, bench, pairs, retakes, images = world
    bad = retakes.copy()
    bad.loc[0, "dicom_b"] = "mimic:d2a"
    assert leakage.check_pairs_and_retakes(pairs, bad, images)


def test_own_patient_neighbour_fails():
    nb = pd.DataFrame({"query_subject": ["mimic:1", "mimic:1"], "neighbour_subject": ["mimic:2", "mimic:1"]})
    assert leakage.check_no_own_patient_neighbours(nb)


def test_roles_and_calibration_disjoint(world):
    split = world[0]
    fit_id = split.loc[split["split"] == "fit", "subject_id"].iloc[0]
    usage = pd.DataFrame({"subject_id": [fit_id], "role": ["gate_cal"]})
    assert leakage.check_roles(usage, split)
    assert leakage.check_roles(pd.DataFrame({"subject_id": [fit_id], "role": ["bank"]}), split) == []


def test_external_source_in_training_fails():
    t = pd.DataFrame({"dicom_id": ["mimic:a", "vindr:b"]})
    assert leakage.check_external_not_in_training(t, "dicom_id", {"mimic"})
    assert leakage.check_external_not_in_training(t.iloc[[0]], "dicom_id", {"mimic"}) == []
