# T0.B1 Code Generation & Test Plan

## Test Plan (Criteria -> Tests)
| Criterion | Test File | Fixture | Command | Expected Evidence |
|---|---|---|---|---|
| A. Tables pass schema validation (`C01`–`C03`, `C07`) | `tests/integration/test_t0b1_end_to_end.py` | Synthetic NIH & TAIX DataFrames | `pytest tests/integration/test_t0b1_end_to_end.py` | `write_table` & `read_table` pass with `nih:`/`taix:` prefixes, null NIH `dt_days`, no `prior_study == current_study`, no cross-patient pairs |
| B. Mask RLE decoding on non-square image & T2.B1 zone rule | `tests/unit/test_zones.py` | Hand-made non-square RLE & synthetic lung/heart masks | `pytest tests/unit/test_zones.py` | Exact array match on RLE decode/encode; 9 valid zones (`RUZ`..`LCP`, `CS`); `quality_ok = rca_dice >= 0.7` |
| C. Counts recorded & run record | `tests/integration/test_t0b1_end_to_end.py` | Synthetic NIH & TAIX DataFrames | `pytest tests/integration/test_t0b1_end_to_end.py` | `devkit_counts.json` matches known fixture totals; `cxr.runs` registry entry created |
| E. Reproducible 2,000-image whole-patient subsets | `tests/unit/test_devkit.py` | Synthetic multi-patient NIH/TAIX tables | `pytest tests/unit/test_devkit.py` | Same seed produces identical patient/image subset |
| F. 100 synthetic reports with category counts | `tests/unit/test_devkit.py` | `tests/fixtures/reports/` | `pytest tests/unit/test_devkit.py` | 100 `.txt` files exist; all required categories (`POS`, `NEG`, `UNC`, `UNM`, laterality, `"unchanged"`, `"AP portable"`) present |
| Real-data checks (A, B, C, D, E, G) | Manual (`M1`–`M8`) | Real NIH, CheXmask, TAIX-Ray | `python scripts/t0b1_devkit.py` | **PASSED** (`devkit_counts.json` & `devkit_masks.png` verified) |

## Implementation Steps (Checkbox Plan)
- [x] **Step 0 (Pre-flight & Branch):** Confirm `T0.A2` tests pass (`pytest`), create branch `t0-b1-devkit`.
- [x] **Step 1 (Tests First):** Write `tests/unit/test_zones.py`, `tests/unit/test_devkit.py`, and `tests/integration/test_t0b1_end_to_end.py`; run `pytest` to confirm they fail before implementation.
- [x] **Step 2 (Config):** Create `configs/shared/devkit.yaml` with all paths, seed, subset size (`2000`), `rca_dice_threshold` (`0.7`), and `figure_n_images` (`20`).
- [x] **Step 3 (Zones & RLE):** Implement `src/cxr/shared/zones.py` (RLE decode/encode + T2.B1 zone rule); run `pytest tests/unit/test_zones.py`.
- [x] **Step 4 (Devkit Core):** Implement `src/cxr/shared/devkit.py` (NIH & TAIX conversion to `C01`–`C03`, follow-up pair ordering, whole-patient seeded subsetting, counts); run `pytest tests/unit/test_devkit.py`.
- [x] **Step 5 (Synthetic Reports):** Generate 100 invented report `.txt` files under `tests/fixtures/reports/`.
- [x] **Step 6 (CLI & Figure):** Implement `scripts/t0b1_devkit.py` (reads config, writes `C01`–`C03` & `C07` via `io.py`, writes `devkit_counts.json`, `devkit_masks.png`, and `cxr.runs` record) and update `KNOWN_ISSUES.md`; run `pytest tests/integration/test_t0b1_end_to_end.py`.
- [x] **Step 7 (Full Fixture Suite):** Run full `pytest` suite and verify all fixture tests pass.
- [x] **Step 8 (Manual Real-Data Steps M1–M8):** Guide KVS one manual step at a time for Kaggle/local real-data execution, visual check, `docs/datasets.md`, and `DECISIONS.md`.
  - M7 (manual visual check of `devkit_masks.png`) found 90°-transposed masks; fixed by switching CheXmask RLE to row-major `order="C"` and re-verified by eye.
  - `view` missing values normalize to uppercase `UNKNOWN` (C01).
  - CI follow-up: Ruff I001/B905 fixed; `decode_rle` uses `zip(strict=True)` and a unit test covers odd-length RLE. Final: `ruff check src tests scripts` clean, `pytest` 73 passed.

