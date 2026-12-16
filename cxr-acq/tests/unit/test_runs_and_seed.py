import csv
import json

import numpy as np
import pytest
from pydantic import ValidationError

from cxr.config import BaseConfig, SplitConfig, load_config
from cxr.runs import end_run, start_run
from cxr.utils import set_seed


def test_set_seed_reproducible():
    set_seed(1)
    a = np.random.rand(3)
    set_seed(1)
    assert np.array_equal(a, np.random.rand(3))


def test_set_seed_rejects_negative():
    with pytest.raises(ValueError):
        set_seed(-1)


def test_run_record_written(tmp_path):
    run = start_run({"seed": 0, "q": 0.1}, "p2", "E2.0", 0, split_hash="abc", runs_dir=tmp_path)
    reg = end_run(run, {"fcr": 0.05})
    assert json.loads((run.dir / "metrics.json").read_text()) == {"fcr": 0.05}
    assert (run.dir / "config.yaml").exists() and (run.dir / "env.json").exists()
    rows = list(csv.DictReader(reg.open()))
    assert rows[0]["run_id"] == run.run_id and rows[0]["status"] == "ok" and rows[0]["split_hash"] == "abc"


def test_second_run_same_day_not_overwritten(tmp_path):
    a = start_run({}, "p1", "E1.1", 0, runs_dir=tmp_path)
    b = start_run({}, "p1", "E1.1", 0, runs_dir=tmp_path)
    assert a.dir != b.dir


def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seed: 0\npaper: p2\nexperiment: E2.0\ntypo_threshold: 3\n")
    with pytest.raises(ValidationError):
        load_config(p, BaseConfig)


def test_split_config_loads():
    cfg = load_config("configs/shared/split.yaml", SplitConfig)
    assert cfg.buckets["test"] == (80, 99)
