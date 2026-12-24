# cxr-acq

One code base for two chest X-ray papers that share the theme "acquisition (view, posture,
rotation, inspiration) is a hidden confounder in chest X-ray AI":

- **Paper 1** (lead: KVS): region-level finding detection with reliability-gated,
  mention-aware case (kNN) evidence.
- **Paper 2** (lead: Saad): change between two chest X-rays judged against a no-change
  reference conditioned on acquisition, calibrated per view transition, with an explicit
  "indeterminate" output.

The full plan (phases P0 to P7, task cards, contracts, gates) is the implementation plan
document, `research-plan-2026-12/03-implementation-plan`.

## Status

Phase P0/P1. Done on synthetic data: T0.A2 (repository, contracts, I/O, run registry) and the code for
T1.A1 (manifest: images, studies, pairs, retakes) and T1.A2 (master split, benchmark moves, leakage
checks). T1.A1/T1.A2 still have to be run on MIMIC-CXR-JPG once access arrives:

```bash
python scripts/t1a1_read_posture.py     # posture from DICOM headers -> data/interim/mimic_posture_codes.csv
python scripts/t1a1_build_manifest.py   # configs/shared/manifest.yaml
python scripts/t1a2_extract_benchmarks.py  # benchmark patient lists (configs/shared/benchmarks.yaml)
python scripts/t1a2_build_split.py      # configs/shared/split_build.yaml; then record the hash in DECISIONS.md
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install-dev        # or: pip install -e ".[dev]" && pre-commit install
make test               # or: pytest
```

The full research environment (PyTorch, RAD-DINO, faiss, ...) is in `environment.yml`;
see `docs/setup.md`.

## Layout

| Path | What it holds |
|---|---|
| `contracts/` | JSON schemas for the exchange tables C01 to C14 (C15 `prereg.yaml` comes at gate G-P4) |
| `src/cxr/shared/` | contracts, I/O with split-hash and test-lock checks; later manifest, split, N1, zones, features, scorer |
| `src/cxr/paper1/`, `src/cxr/paper2/` | paper-specific methods |
| `src/cxr/runs.py` | run records and `runs/registry.csv` |
| `configs/` | YAML configs, validated with pydantic |
| `scripts/` | one entry point per task (`t1a1_build_manifest.py`, ...) |
| `tests/fixtures/` | synthetic data only (ids start with `fx:`) |
| `data/` | raw, interim, processed data; never committed |

## Rules (short version)

1. Raw data is read-only; every derived table is rebuilt by a script.
2. Tables are read and written only through `cxr.shared.io`, which validates the contract.
3. Test patients stay locked until gate G-P4 (`CXR_UNLOCK_TEST`; every unlock is logged).
4. "Not mentioned" (UNM) is never stored as "negative" (NEG).
5. No credentialed data or report text goes to online AI services; coding agents see code and fixtures only.
6. Every result comes from a script that writes a run record; no hand-typed numbers.

See `AGENT_BRIEF.md`, `DECISIONS.md`, `docs/`.
