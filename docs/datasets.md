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
| CheXmask v1.0.0 | Open CC BY 4.0 | zones | zones, descriptors | PhysioNet (open) | v1.0.0 (`ChestX-Ray8.csv`) | 2026-12-18 |
| CheXpert test + CheXlocalize | Registration | external test | - | Stanford AIMI | | |
| CheXpert Plus | Registration | - | order-only external check | Stanford AIMI | | |
| PadChest | Registration | secondary external | external stable pairs | BIMCV | | |
| NIH ChestX-ray14 | Open | dev kit | dev kit (pairs by follow-up index) | NIH | `Data_Entry_2017_v2020.csv` | 2026-12-18 |
| TAIX-Ray | Open CC BY 4.0 | - | E2.0b; dev kit | Hugging Face | `train-00000-of-00037.parquet` (metadata) | 2026-12-18 |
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
- Raw data stays under `data/raw/` and is never committed.
