"""Pre-commit hook: refuse files under data/, image/array files, and CSVs larger than 1 MB."""

import sys
from pathlib import Path

BLOCKED_SUFFIXES = {".dcm", ".jpg", ".jpeg", ".npy", ".npz", ".pt", ".pth", ".h5"}
MAX_CSV = 1_000_000


def main(paths: list[str]) -> int:
    bad = []
    for p in map(Path, paths):
        if p.parts and p.parts[0] == "data" and p.name != ".gitkeep":
            bad.append(f"{p}: files under data/ are never committed")
        elif p.suffix.lower() in BLOCKED_SUFFIXES:
            bad.append(f"{p}: image/array/model files are not committed")
        elif p.suffix.lower() == ".csv" and p.exists() and p.stat().st_size > MAX_CSV:
            bad.append(f"{p}: CSV larger than 1 MB")
    for b in bad:
        print(b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
