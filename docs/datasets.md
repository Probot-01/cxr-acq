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
| CheXmask v1.0.0 | Open CC BY 4.0 | zones | zones, descriptors | PhysioNet (open) | | |
| CheXpert test + CheXlocalize | Registration | external test | - | Stanford AIMI | | |
| CheXpert Plus | Registration | - | order-only external check | Stanford AIMI | | |
| PadChest | Registration | secondary external | external stable pairs | BIMCV | | |
| NIH ChestX-ray14 | Open | dev kit | dev kit (pairs by follow-up index) | NIH | | |
| TAIX-Ray | Open CC BY 4.0 | - | E2.0b; dev kit | Hugging Face | | |
| CheXTemporal gold | CC BY-NC (check) | - | external test if released | not released | | |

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
