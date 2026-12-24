# T0.B1 Requirements: Open-Data Development Kit

## Goal
Convert open chest X-ray metadata and masks (NIH ChestX-ray14, CheXmask v1.0.0, TAIX-Ray) into schema-valid contract tables (`C01`–`C03`, `C07`) under `data/processed/devkit/`, create reproducible 2,000-image subsets, and generate 100 synthetic clinical reports for downstream development.

## Functional Requirements
1. **Metadata Conversion (`C01`–`C03`)**: `scripts/t0b1_devkit.py` converts NIH (`Data_Entry_2017.csv`) and TAIX-Ray metadata into `C01` (`images`), `C02` (`studies`), and `C03` (`pairs`) via `src/cxr/shared/io.py`. Identifiers use `nih:` and `taix:` prefixes. NIH `study_id` is deterministic (`nih:<patient_id>_fu<follow_up_idx>`); missing `posture`/`view` use `"unknown"`; missing dates/times and NIH `dt_days` are `null`; NIH pairs are ordered by follow-up index within each patient.
2. **Mask Decoding & Zone Mapping (`C07`)**: Decode CheXmask RLE lung/heart masks for NIH and apply the T2.B1 zone rule (`RUZ`, `RMZ`, `RLZ`, `RCP`, `LUZ`, `LMZ`, `LLZ`, `LCP`, `CS`; `quality_ok = rca_dice >= 0.7`) via a shared helper in `src/cxr/shared/zones.py`. `C07` is NIH-only; record the TAIX-Ray mask gap in `KNOWN_ISSUES.md`.
3. **Reproducible Subsets**: Sample whole patients using `cxr.utils.set_seed` and the config seed up to 2,000 images per dataset, keeping full-metadata tables separately.
4. **Synthetic Reports**: Generate 100 invented report texts under `tests/fixtures/reports/` covering `POS`, `NEG`, `UNC`, `UNM`, laterality, `"unchanged"`, and `"AP portable"`.
5. **Visual Check, Counts & Docs**: Produce `reports/figures/devkit_masks.png` (20 decoded mask overlays), record counts in `reports/tables/devkit_counts.json` (and run record via `cxr.runs`), and record versions, licences, and download dates in `docs/datasets.md` (and TAIX-Ray licence check in `DECISIONS.md`).

## Guardrails
- All paths, seeds, subset sizes, and thresholds live in config (`configs/shared/devkit.yaml`).
- Never modify `contracts/`, never invent clinical values, never bypass `CXR_UNLOCK_TEST`, and never commit `data/`.
- `UNM` is never treated as `NEG`; no pair has `prior_study == current_study` or crosses patients.

## Verification
- **Unit & Integration (`pytest` / `make test`)**: Synthetic NIH/TAIX fixture conversion (`C01`–`C03`, `C07` round-trip via `write_table`/`read_table`), hand-made non-square RLE decoding, whole-patient subsetting repeatability with same seed, 100 synthetic reports category counts, and counts/run-record output.
- **Developer-Only (Real Data)**: KVS verifies real-data `C01`–`C03`/`C07` validation output, `devkit_masks.png` alignment/orientation, real counts, and TAIX-Ray licence/download sizes.

