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
- T0.B1 NIH pair order is an assumption: pairs follow `Follow-up #` because NIH has no acquisition dates. The `Image Index` filename suffix differs from `Follow-up #` for 24,106 of 112,120 images (3,154 patients), so 4,479 of 81,315 pairs have a prior filename suffix above the current one. KVS decision (2026-12-19): keep `Follow-up #`; not verified against NIH's official README.
- T0.B1 TAIX-Ray covers shard 1 of 37 only (`train-00000-of-00037.parquet`, fold 0, 3,719 images, 841 patients). The full dataset is needed later for E2.0b. TAIX has no view column (view is UNKNOWN), one study per image, no study dates and no pairs in the dev kit.
- T0.B1 synthetic reports (`tests/fixtures/reports/`) are invented templates, not realistic reports. "Effusions have resolved." is state NEG with `phrase_type=resolved` in `categories.csv` (C06 has no separate state).
- T0.B1 mask/image overlay alignment is not verified. Only orientation (no 90-degree transpose) was checked by eye on `reports/figures/devkit_masks.png`, which shows masks without the X-rays. No NIH images are available locally, so an overlay on real X-rays is still to be done by the developer.
- T0.B1 `runs/registry.csv`: the row from the `--taix-only` run has `git_commit` `f2e2ee3-dirty` and a Windows absolute path in `config_path`. Re-record the run after the commit. Whether `runs/registry.csv` should stay tracked (`.gitignore` un-ignores it) is for Saad (owner of `runs.py`).
- `make` is not available on this machine, so tests were run directly with `PYTHONPATH=src python -m pytest` (the `make test` target is `$(PY) -m pytest`).
