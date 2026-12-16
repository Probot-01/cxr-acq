import pandas as pd
import pytest

from cxr.config import SplitConfig, load_config
from cxr.shared.split import assign_split, bucket, check_buckets, move_benchmarks, split_report

CFG = load_config("configs/shared/split.yaml", SplitConfig)


def test_bucket_deterministic():
    assert bucket("mimic:1", "s") == bucket("mimic:1", "s")
    assert 0 <= bucket("mimic:1", "s") < 100


def test_proportions_within_one_point():
    ids = [f"mimic:{i}" for i in range(50_000)]
    sh = assign_split(ids, CFG.salt, CFG.buckets)["split"].value_counts(normalize=True)
    target = {"fit": 0.60, "val": 0.10, "cal_p1": 0.05, "cal_p2": 0.05, "test": 0.20}
    for k, v in target.items():
        assert abs(sh[k] - v) < 0.01, (k, sh[k])


def test_bad_buckets_rejected():
    with pytest.raises(ValueError):
        check_buckets({"fit": (0, 59), "test": (60, 98)})
    with pytest.raises(ValueError):
        check_buckets({"fit": (0, 59), "train": (60, 99)})


def test_benchmarks_moved_to_test():
    s = assign_split([f"mimic:{i}" for i in range(200)], CFG.salt, CFG.buckets)
    bench = {"mimic:1", "mimic:2", "mimic:999"}
    out = move_benchmarks(s, bench)
    b = out.set_index("subject_id").loc[sorted(bench)]
    assert (b["split"] == "test").all() and b["held_out_benchmark"].all()
    assert len(out) == 201
    assert out.loc[~out["subject_id"].isin(bench), "held_out_benchmark"].sum() == 0


def test_split_report():
    s = assign_split([f"mimic:{i}" for i in range(100)], CFG.salt, CFG.buckets)
    studies = pd.DataFrame({"subject_id": s["subject_id"]})
    rep = split_report(s, studies)
    assert rep["patients"].sum() == 100 and rep["studies"].sum() == 100
