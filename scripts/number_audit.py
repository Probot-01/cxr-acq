"""T7.A1 number audit (both papers).

  python scripts/number_audit.py registry [--numbers NUMBERS.md] [--runs runs]
      every NUMBERS.md block points at an ok run of its experiment; values equal the run's metrics.json
  python scripts/number_audit.py compare ORIGINAL_NUMBERS.md RERUN_NUMBERS.md [--pipeline configs/reproduce/paper2.yaml]
      independent rerun (fresh clone) against the original; tolerances from the pipeline file
  python scripts/number_audit.py manuscript paper2/main.tex [more files] [--numbers NUMBERS.md]
      every \\nb{key}{shown} must match NUMBERS.md at the shown precision; other decimals listed

Writes CSVs to reports/audit/ and exits 1 when a check fails (unchecked manuscript numbers do not fail).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from cxr.repro import Pipeline, audit_manuscript, audit_registry, compare_numbers, parse_numbers


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("registry")
    r.add_argument("--numbers", default="NUMBERS.md")
    r.add_argument("--runs", default="runs")
    c = sub.add_parser("compare")
    c.add_argument("original")
    c.add_argument("rerun")
    c.add_argument("--pipeline", default=None, help="pipeline file whose 'tolerance' applies")
    m = sub.add_parser("manuscript")
    m.add_argument("files", nargs="+")
    m.add_argument("--numbers", default="NUMBERS.md")
    for p in (r, c, m):
        p.add_argument("--out-dir", default="reports/audit")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "registry":
        res = audit_registry(parse_numbers(a.numbers), a.runs)
        res.to_csv(out / "number_audit_registry.csv", index=False)
        bad = res[~res["ok"]]
        print(f"{len(res)} numbers, {len(bad)} with problems")
        print(bad.to_string(index=False) if len(bad) else "")
        return 1 if len(bad) else 0
    if a.cmd == "compare":
        tol = {}
        if a.pipeline:
            tol = Pipeline.model_validate(yaml.safe_load(Path(a.pipeline).read_text())).tolerance
        res = compare_numbers(parse_numbers(a.original), parse_numbers(a.rerun), tol)
        res.to_csv(out / "number_audit_rerun.csv", index=False)
        counts = res["status"].value_counts().to_dict()
        print(counts)
        bad = res[~res["status"].isin(["same", "within_tolerance"])]
        print(bad.to_string(index=False) if len(bad) else "all numbers reproduced")
        return 1 if len(bad) else 0
    checked, unchecked = audit_manuscript(a.files, parse_numbers(a.numbers))
    checked.to_csv(out / "number_audit_manuscript.csv", index=False)
    unchecked.to_csv(out / "number_audit_manuscript_unchecked.csv", index=False)
    bad = checked[~checked["ok"]]
    print(f"{len(checked)} tagged numbers, {len(bad)} wrong; {len(unchecked)} untagged numbers to check by hand")
    print(bad.to_string(index=False) if len(bad) else "")
    return 1 if len(bad) else 0


if __name__ == "__main__":
    sys.exit(main())
