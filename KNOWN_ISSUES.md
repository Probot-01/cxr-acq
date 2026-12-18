# Known issues

- C15 `prereg.yaml` schema is written at T4.J1, not in P0.
- CheXbert weights availability is to be checked in P0 (T1.B1 needs them).
- `environment.yml` is not yet locked with conda-lock; do this on the approved machine.
- T1.A1 posture: the script expects data/interim/mimic_posture_codes.csv (dicom_id, posture_raw) read from
  DICOM headers (PatientOrientationCodeSequence) on the approved machine; that header-reading step is not
  written yet. Without it, posture is "unknown" for all images.
- T1.A1 acceptance on real data (377,110 images, 227,827 studies; 60-minute cut checked on the histogram)
  is to be verified by the developer.
- T1.A2 needs the four benchmark patient lists in data/interim/benchmarks/ (one raw subject_id per line).
- T0.B1 `C07` zones: CheXmask v1.0.0 covers NIH ChestX-ray14 only, not TAIX-Ray; `C07` in `data/processed/devkit/` is therefore NIH-only.
