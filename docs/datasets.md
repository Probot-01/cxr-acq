# Datasets

Versions as planned in December 2026. Record the version and download date of what is actually
downloaded in the last two columns.

| Dataset | Access | Paper 1 | Paper 2 | Where | Version used | Downloaded |
|---|---|---|---|---|---|---|
| MIMIC-CXR v2.1.0 | Credentialed | report labels | reports (N1/N2/N3/N5), DICOM view/posture | PhysioNet | | |
| MIMIC-CXR-JPG v2.1.0 | Credentialed | images | images | PhysioNet | | |
| Chest ImaGenome v1.0.0 | Credentialed | region labels; gold = test | comparison relations; gold = test | PhysioNet | | |
| MS-CXR v1.1.0 | Credentialed | test | - | PhysioNet | | |
| MS-CXR-T v1.0.0 | Credentialed | - | main test | PhysioNet | | |
| Lunguage v1.0.0 | Credentialed | N1 validation | N1 validation | PhysioNet | | |
| VinDr-CXR v1.0.0 | Credentialed | external test | - | PhysioNet | | |
| CheXmask v1.0.0 | Open CC BY 4.0 | zones | zones, descriptors | PhysioNet (open) | v1.0.0 (`ChestX-Ray8.csv`) | 2026-12-18; 2026-12-28 on Kaggle, see below |
| CheXpert test + CheXlocalize | Registration | external test | - | Stanford AIMI | | |
| CheXpert Plus | Registration | - | order-only external check | Stanford AIMI | | |
| PadChest | Registration | secondary external | external stable pairs | BIMCV | | |
| NIH ChestX-ray14 | Open | dev kit | dev kit (pairs by follow-up index) | NIH | `Data_Entry_2017_v2020.csv` | 2026-12-18; 2026-12-28 on Kaggle, see below |
| TAIX-Ray | Open CC BY 4.0 | - | E2.0b; dev kit | Hugging Face | `taix_metadata.csv` = shard 1 of 37 only (`train-00000-of-00037.parquet`, fold 0, 3,719 images) | 2026-12-18 |
| CheXTemporal gold | CC BY-NC (check) | - | external test if released | not released | | |

## Notes from T0.B1 (open-data dev kit)

- **CheXmask RLE is row-major.** The RLE strings in `ChestX-Ray8.csv` are 1-indexed and row-major
  (`order="C"`), not column-major. Decoding with `order="F"` gave masks transposed by 90 degrees,
  which the manual M7 visual check of `reports/figures/devkit_masks.png` caught. `encode_rle` and
  `decode_rle` (`src/cxr/shared/zones.py`) use `order="C"`. An RLE string with an odd number of
  values is malformed and `decode_rle` raises `ValueError`.
- **Missing view is `UNKNOWN`.** For TAIX-Ray (no view column), `_norm_view`
  (`src/cxr/shared/devkit.py`) returns uppercase `UNKNOWN`, as C01 requires.
- **Manual M7 check.** The zone masks were checked by eye on `devkit_masks.png` after the
  `order="C"` fix; the zone bounding boxes in `zones.parquet` were re-checked too.
- **TAIX-Ray scope (verified 2026-12-19).** The dev kit uses `data/raw/taix/taix_metadata.csv`
  (3,719 rows, 841 patients, `Split=train`, `Fold=0`). All 3,719 UIDs are exactly the UIDs in
  `train-00000-of-00037.parquet`, so the entry covers **one shard of 37, not the whole dataset**.
  Whether the CSV was meant to cover more is not verified.
- **TAIX-Ray ids (fixed 2026-12-19).** The CSV columns are `UID` and `PatientID`. An earlier version
  read non-existent `image_id`/`patient_id` columns and fell back to row numbers (3,719 "patients").
  Now `dicom_id = taix:<UID>`, `subject_id = taix:<PatientID>` (841 patients), one study per image
  (`taix:<UID>`), view `UNKNOWN` (no view column), no pairs and no study dates.
- **NIH filename suffix is not always chronological (verified).** In 24,106 of 112,120 images
  (3,154 patients) the `Image Index` suffix differs from `Follow-up #`. Pairs follow `Follow-up #`.
  See DECISIONS D-T0B1-2.
- Synthetic reports: `tests/fixtures/reports/` has 100 invented reports (25 each of POS, NEG, UNC,
  UNM) and `categories.csv` mapping each report to its state; regenerate with
  `scripts/t0b1_make_reports.py`. They are invented templates. UNM reports do not mention the target
  finding at all (one UNM report never mentions the heart: target `cardiac silhouette`).
  "Effusions have resolved." is NEG with `phrase_type=resolved`: current absence with a historical
  resolution qualifier. C06 is unchanged and has no separate state for it.
- Raw data stays under `data/raw/` and is never committed.

## Downloads on Kaggle for T2.B1 (2026-12-28)

Three open files for the NIH check of the zones (`docs/t2b1_runs.md`, cell 6), all from Hugging Face.

| File | Dataset and version | Source | Size (bytes) | SHA-256 |
|---|---|---|---|---|
| `ChestX-Ray8.csv`, folder `OriginalResolution` | CheXmask 1.0.0 | `ming0100/chexmask`, a community copy | 2,192,460,565 | `48766ab0268235d63666bb2bacbd9f642b33fce7c1be40b9e1ecb381605545fa` |
| `images_001.zip`, 4,999 images | NIH ChestX-ray14 | `alkzar90/NIH-Chest-X-ray-dataset` | 2,010,553,014 | not taken |
| `Data_Entry_2017_v2020.csv` | NIH ChestX-ray14 | `alkzar90/NIH-Chest-X-ray-dataset` | 9,003,499 | not taken |

The SHA-256 of `ChestX-Ray8.csv` equals the line in PhysioNet's `SHA256SUMS.txt` for CheXmask 1.0.0. The two NIH files were not
compared with the originals.

## PadChest pairs for E2.4 (T5.A2)

`scripts/t5a2_prepare_padchest.py` (config `configs/paper2/t5a2_padchest.yaml`) reads the
PadChest label CSV and, per patient, orders studies by `StudyDate_DICOM`, keeps one frontal
image per study (projections PA, AP -> AP_erect, AP_horizontal -> AP_supine; lateral and other
projections dropped), and forms consecutive pairs. Studies on the same day are not paired. A
pair is `unchanged` when the current study's `Labels` list contains `unchanged`. Patients are
split by a salted hash into a recalibration part (`role = recal`, the only data any fit may use
on PadChest: label-free recalibration) and an evaluation part (`role = eval`). Nothing is fitted
by the script. Identifiers carry the `padchest:` prefix. Check the CSV column names against
the field description shipped with the download before the first run.
