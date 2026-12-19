"""Regenerate the 100 invented T0.B1 reports and categories.csv under tests/fixtures/reports/."""

from __future__ import annotations

import argparse

from cxr.shared.devkit import write_synthetic_reports


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="tests/fixtures/reports")
    p.add_argument("--n", type=int, default=100)
    a = p.parse_args()
    m = write_synthetic_reports(a.out, a.n)
    print(m["state"].value_counts().to_dict())


if __name__ == "__main__":
    main()
