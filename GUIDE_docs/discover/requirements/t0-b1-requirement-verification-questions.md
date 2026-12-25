# T0.B1 Requirement Verification Questions

*(Note: Q3 from the prompt—how `write_table` handles `split_hash` for unsplit tables—is already answered by `DECISIONS.md` D-P0-2 and `src/cxr/shared/io.py`: `C01`, `C02`, `C03`, and `C07` have `split_dependent: false`, so `write_table` does not require `split_hash`.)*

## Q1. How should CheXmask lung/heart masks be mapped to C07 zones?
`C07_zones.schema.json` only allows the 9 zone names (`RUZ`, `RMZ`, `RLZ`, `RCP`, `LUZ`, `LMZ`, `LLZ`, `LCP`, `CS`) and never allows raw lung/heart names.
- A. **(Recommended)** Apply the T2.B1 zone rule to NIH CheXmask lung/heart masks inside `T0.B1` (using a shared helper) so `C07` is populated with valid zones. *Reason: `C07` cannot be populated with valid rows without splitting the lungs into zones.*
- B. Store raw structure masks outside `C07` (e.g., `data/interim/devkit/`) and defer `C07` to `T2.B1`.
- C. Store only `CS` (heart) in `C07` and defer lung zones.
- D. Other (please describe).

[Answer]:Apply the T2.B1 zone rule to NIH CheXmask lung/heart masks inside `T0.B1` (using a shared helper) so `C07` is populated with valid zones. *Reason: `C07` cannot be populated with valid rows without splitting the lungs into zones.*

## Q2. How should we handle TAIX-Ray not being covered by CheXmask?
- A. **(Recommended)** Keep `C07` NIH-only for `T0.B1` and record the gap in `KNOWN_ISSUES.md`. *Reason: CheXmask v1.0.0 only provides masks for ChestX-ray14, not TAIX-Ray.*
- B. Generate placeholder/empty `C07` rows for TAIX-Ray.
- C. Defer `C07` completely until a segmentation model is available.
- D. Other (please describe).

[Answer]:Keep `C07` NIH-only for `T0.B1` and record the gap in `KNOWN_ISSUES.md`. *Reason: CheXmask v1.0.0 only provides masks for ChestX-ray14, not TAIX-Ray.*

## Q3. How should missing fields and un-downloaded image metadata be stored in C01–C03?
(NIH has no `study_id`, `posture`, `study_date`, `study_time`; TAIX-Ray may lack `view`; full-metadata tables may include rows whose images are not downloaded.)
- A. **(Recommended)** Use deterministic synthetic `study_id` for NIH (e.g., `nih:<patient_id>_fu<follow_up_idx>`), `"unknown"` for missing `posture`/`view` (never assuming AP), `null` for missing dates/times, and `0` / `""` (or `null` if nullable) for `rows`/`cols`/`path` on non-downloaded images. *Reason: Keeps `C01`–`C03` schema-valid without inventing clinical values.*
- B. Drop non-downloaded images from `C01`–`C03` completely (only write subset tables).
- C. Require image headers to be read for all rows before writing `C01`.
- D. Other (please describe).

[Answer]:Use option A, following the actual schema's data types and nullable rules. Never invent missing clinical information.

## Q4. How should the 2,000-image NIH and 2,000-image TAIX-Ray subsets be sampled?
- A. **(Recommended)** Seeded sampling of whole patients (via `cxr.utils.set_seed` and config seed) up to 2,000 images, while keeping full-metadata tables separately. *Reason: Whole-patient sampling preserves longitudinal pairs within each patient and is reproducible.*
- B. Seeded random sampling of individual images up to 2,000 images.
- C. Take the first 2,000 rows in file order.
- D. Other (please describe).

[Answer]:Use seeded, reproducible sampling of whole patients, up to 2,000 images per dataset. Keep full metadata tables separately and record the sampling seed.

## Q5. Where should the real-data subsetting and script execution run?
- A. **(Recommended)** Run subset selection and image fetching on Kaggle (where NIH/TAIX-Ray can be accessed without filling local disk), then keep a local copy of the 2,000-image subsets and processed tables. *Reason: Respects the ~20 GB local disk limit while keeping the same config-driven script.*
- B. Run everything locally on the laptop.
- C. Run metadata conversion locally and image subsetting on Kaggle.
- D. Other (please describe).

[Answer]:Use option C. Perform metadata conversion locally and image subsetting on Kaggle, provided dataset availability and storage are verified first. Keep final subsets and processed tables locally.

## Assumptions
1. `tests/fixtures/` already contains `C01`–`C13` parquets; we will not overwrite existing fixture files, and will add 100 synthetic reports under `tests/fixtures/reports/`.
2. The classroom-only checks (`uv run check.py`, chat-page route test) do not apply to this repository; `pytest` / `make test` will be used instead.
3. No application code or branch creation (`t0-b1-devkit`) will happen until requirements, execution plan, and code generation plan are approved.

