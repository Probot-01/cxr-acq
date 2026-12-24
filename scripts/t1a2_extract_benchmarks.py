"""T1.A2 input: the four benchmark patient lists (MS-CXR, MS-CXR-T, Chest ImaGenome gold, Lunguage).

Usage: python scripts/t1a2_extract_benchmarks.py [--config configs/shared/benchmarks.yaml]
Reads each benchmark's files, pulls raw MIMIC subject_ids and writes one list per benchmark to the paths in
``benchmark_lists`` of the split-build config. Nothing is written unless every benchmark passes its checks
(no unresolved rows unless allowed, expected patient count if given). Also writes
reports/tables/p1_benchmark_patients.csv and a run record. Run on the approved machine only.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

from cxr.runs import end_run, start_run
from cxr.shared import benchmarks as bm


def main(config: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = yaml.safe_load(Path(config).read_text())
    run = start_run(cfg, "shared", "T1.A2-benchmarks", 0)
    try:
        lists = yaml.safe_load(Path(cfg["split_build"]).read_text())["benchmark_lists"]
        sources = cfg["sources"]
        if set(sources) != set(lists):
            raise ValueError(f"benchmarks in {config} {sorted(sources)} differ from split-build lists {sorted(lists)}")
        dmap = None
        if cfg.get("metadata_csv"):
            dmap = bm.dicom_map(pd.read_csv(cfg["metadata_csv"], usecols=["dicom_id", "subject_id"], dtype=str))
        rules = cfg["rules"]
        results, rows = {}, []
        for name, src in sources.items():
            ids, unresolved = bm.extract_benchmark(src["files"], rules, dmap)
            if unresolved > cfg.get("max_unresolved_rows", 0):
                raise ValueError(f"{name}: {unresolved} rows with no resolvable subject (a missed benchmark "
                                 "patient could leak into fitting)")
            exp = src.get("expected_patients")
            if exp is not None and len(ids) != exp:
                raise ValueError(f"{name}: {len(ids)} patients found, expected {exp}")
            if not ids:
                raise ValueError(f"{name}: no patients found")
            results[name] = ids
            rows.append({"benchmark": name, "patients": len(ids), "unresolved_rows": unresolved,
                         "expected_patients": exp, "files": len(src["files"])})
        for name, ids in results.items():  # write only after every benchmark passed
            bm.write_list(ids, lists[name])
        all_ids = set().union(*results.values())
        rows.append({"benchmark": "all (union)", "patients": len(all_ids), "unresolved_rows": None,
                     "expected_patients": None, "files": None})
        table = pd.DataFrame(rows)
        Path("reports/tables").mkdir(parents=True, exist_ok=True)
        table.to_csv("reports/tables/p1_benchmark_patients.csv", index=False)
        end_run(run, {f"patients_{r['benchmark']}": r["patients"] for r in rows})
        print(table.to_string(index=False))
    except Exception:
        end_run(run, {}, status="failed")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shared/benchmarks.yaml")
    main(ap.parse_args().config)
