"""T1.A2: master split, benchmark moves, leakage checks, split hash.

Usage: python scripts/t1a2_build_split.py [--config configs/shared/split_build.yaml]
After a successful run, copy the printed hash into DECISIONS.md; from then on the split is frozen.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from cxr.config import SplitConfig, load_config
from cxr.runs import end_run, start_run
from cxr.shared import leakage
from cxr.shared.io import read_table, split_hash, write_table
from cxr.shared.split import assign_split, move_benchmarks, split_report


def read_benchmarks(lists: dict[str, str], source: str) -> dict[str, set[str]]:
    out = {}
    for name, path in lists.items():
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"benchmark list {name} missing: {p} (all four are required)")
        out[name] = {f"{source}:{line.strip()}" for line in p.read_text().splitlines() if line.strip()}
    return out


def main(config: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = yaml.safe_load(Path(config).read_text())
    scfg = load_config(cfg["split_config"], SplitConfig)
    run = start_run({**cfg, "split": scfg.model_dump()}, "shared", "T1.A2", 0)
    try:
        images = read_table("images", cfg["images"])
        studies = read_table("studies", cfg["studies"])
        pairs = read_table("pairs", cfg["pairs"])
        retakes = read_table("retakes", cfg["retakes"])
        bench = read_benchmarks(cfg["benchmark_lists"], cfg["source"])
        all_bench = set().union(*bench.values())
        base = assign_split(images["subject_id"], scfg.salt, scfg.buckets)
        before = base["split"].value_counts(normalize=True)
        split = move_benchmarks(base, all_bench)
        leakage.run_all(split, all_bench, pairs, retakes, images)
        h = split_hash(split)
        write_table("split", split, cfg["out"])
        Path(cfg["out"]).with_suffix(".sha256").write_text(h + "\n")
        rep = split_report(split, studies, pairs)
        rep["share_before_benchmark_moves"] = rep["split"].map(before).fillna(0)
        Path("reports/tables").mkdir(parents=True, exist_ok=True)
        rep.to_csv("reports/tables/split_report.csv", index=False)
        metrics = {"split_hash": h, "benchmark_patients": len(all_bench),
                   **{f"benchmark_{k}": len(v) for k, v in bench.items()},
                   **{f"patients_{r.split}": int(r.patients) for r in rep.itertuples()}}
        run.split_hash = h
        end_run(run, metrics)
        print(rep.to_string(index=False))
        print("split hash:", h)
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shared/split_build.yaml")
    main(ap.parse_args().config)
