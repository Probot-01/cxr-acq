"""Runs the T1.A1 and T1.A2 scripts on invented MIMIC-format metadata in a temporary folder."""

import os
import subprocess
import sys
from pathlib import Path

import yaml

from cxr.shared.io import read_table
from tests.synthetic_mimic import metadata, posture

ROOT = Path(__file__).resolve().parents[2]


def test_manifest_then_split(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    metadata().to_csv(raw / "meta.csv", index=False)
    posture().to_csv(raw / "posture.csv", index=False)
    mcfg = yaml.safe_load((ROOT / "configs/shared/manifest.yaml").read_text())
    mcfg.update(metadata_csv=str(raw / "meta.csv"), posture_csv=str(raw / "posture.csv"), out_dir="manifest")
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(mcfg))
    bdir = tmp_path / "bench"
    bdir.mkdir()
    lists = {}
    for name, ids in {"ms_cxr": ["10000002"], "ms_cxr_t": ["10000003"], "imagenome_gold": [], "lunguage": []}.items():
        (bdir / f"{name}.txt").write_text("\n".join(ids))
        lists[name] = str(bdir / f"{name}.txt")
    scfg = {"split_config": str(ROOT / "configs/shared/split.yaml"), "images": "manifest/images.parquet",
            "studies": "manifest/studies.parquet", "pairs": "manifest/pairs.parquet",
            "retakes": "manifest/retakes.parquet", "source": "mimic", "benchmark_lists": lists,
            "out": "split/split.parquet"}
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(scfg))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT)}
    for script, cfg in (("t1a1_build_manifest.py", "m.yaml"), ("t1a2_build_split.py", "s.yaml")):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", cfg], cwd=tmp_path,
                           capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
    split = read_table("split", tmp_path / "split/split.parquet")
    s = split.set_index("subject_id")
    assert s.loc["mimic:10000002", "split"] == "test" and s.loc["mimic:10000003", "held_out_benchmark"]
    assert (tmp_path / "split/split.sha256").exists()
    assert (tmp_path / "reports/tables/p1_counts.csv").exists()
    reg = (tmp_path / "runs/registry.csv").read_text()
    assert "T1.A1" in reg and "T1.A2" in reg
