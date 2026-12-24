# T0.B1 Execution Plan: Open-Data Development Kit

## 1. Files to Create or Modify

### Create
- `configs/shared/devkit.yaml` `[AGENT]` — config for input/output paths, seed, subset size (2,000), `rca_dice` threshold (`0.7`), and figure count (`20`).
- `src/cxr/shared/zones.py` `[AGENT]` — reusable RLE encode/decode + T2.B1 anatomical zone splitting (`RUZ`, `RMZ`, `RLZ`, `RCP`, `LUZ`, `LMZ`, `LLZ`, `LCP`, `CS`) + `quality_ok = rca_dice >= threshold`.
- `src/cxr/shared/devkit.py` `[AGENT]` — pure functions for NIH & TAIX-Ray metadata conversion (`C01`–`C03`), longitudinal pair ordering, whole-patient seeded subsetting, and counts summary.
- `scripts/t0b1_devkit.py` `[AGENT]` — CLI entrypoint reading `configs/shared/devkit.yaml`, writing `C01`–`C03` & `C07` via `src/cxr/shared/io.py`, writing `reports/tables/devkit_counts.json`, `reports/figures/devkit_masks.png`, and logging run via `cxr.runs`.
- `tests/fixtures/reports/` `[AGENT]` — 100 invented synthetic report `.txt` files covering `POS`, `NEG`, `UNC`, `UNM`, laterality, `"unchanged"`, and `"AP portable"`.
- `tests/unit/test_zones.py` `[AGENT]` — unit tests for RLE round-trip on non-square arrays and T2.B1 zone splitting.
- `tests/unit/test_devkit.py` `[AGENT]` — unit tests for NIH/TAIX conversion, `nih:`/`taix:` prefixes, null `dt_days`, pair invariants, seeded subset repeatability, and 100 synthetic reports.
- `tests/integration/test_t0b1_end_to_end.py` `[AGENT]` — end-to-end synthetic fixture test for `scripts/t0b1_devkit.py` (`write_table`/`read_table`, counts, run record).

### Modify
- `KNOWN_ISSUES.md` `[AGENT]` — document that `C07` is NIH-only in `T0.B1` because CheXmask v1.0.0 does not cover TAIX-Ray.
- `docs/datasets.md` `[MANUAL - KVS + AGENT]` — record actual versions, licences, and download dates once KVS verifies them.
- `DECISIONS.md` `[MANUAL - KVS + AGENT]` — record TAIX-Ray licence check (`CC BY 4.0` vs `CC BY-NC 4.0`) once KVS verifies the Hugging Face card.

### Must Remain Unchanged
- `contracts/*.schema.json` and `contracts/CONTRACTS.md`
- `src/cxr/shared/io.py`, `src/cxr/runs.py`, `src/cxr/utils.py`, `src/cxr/config.py`
- Existing `tests/fixtures/*.parquet` and `tests/fixtures/split.sha256`

## 2. Execution Sequence
1. `[MANUAL - KVS]` **M1**: Pre-flight check (confirm `T0.A2` tests pass, check free disk space ~10 GB, confirm OS/tools).
2. `[AGENT]` Create branch `t0-b1-devkit` (after plan approvals) and write tests first (`test_zones.py`, `test_devkit.py`, `test_t0b1_end_to_end.py`).
3. `[AGENT]` Implement `configs/shared/devkit.yaml`, `src/cxr/shared/zones.py`, `src/cxr/shared/devkit.py`, `scripts/t0b1_devkit.py`, `tests/fixtures/reports/` (100 synthetic reports), and update `KNOWN_ISSUES.md`.
4. `[AGENT]` Run `pytest` / `make test` on synthetic fixtures.
5. `[MANUAL - KVS]` **M2**: Check dataset terms, Hugging Face & Kaggle accounts, and TAIX-Ray licence (`CC BY 4.0` vs `CC BY-NC 4.0`).
6. `[MANUAL - KVS]` **M3**: Download NIH `Data_Entry_2017.csv` and CheXmask `ChestX-Ray8.csv` only.
7. `[MANUAL - KVS]` **M4–M6**: Run metadata conversion & subset selection locally, fetch 2,000-image NIH & TAIX-Ray subsets on Kaggle, run `scripts/t0b1_devkit.py` on real data, and bring processed tables + subsets locally.
8. `[MANUAL - KVS]` **M7**: Visually inspect `reports/figures/devkit_masks.png` (20 images) for alignment, orientation, and patient left/right.
9. `[MANUAL - KVS]` **M8**: Approve final validation, audit/state update, and commit.

## 3. Explicit Exclusions
- No report reader, stable-pair miner, or positioning-cue lexicon.
- No MIMIC or credentialed data; no master split (`C05`); no RAD-DINO features (`C08`); no scorer (`C09`); no acquisition descriptors (`C10`); no segmentation model.

