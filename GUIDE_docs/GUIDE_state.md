# GUIDE State

- **Active Task:** T1.B1 — Four-state report reader N1 (S2)
- **Branch:** `t1-b1-n1`
- **Current Stage:** Stage 1 (Start), sync with `origin/main` paused at the data safety check; Stage 2 not started, not approved
- **Stages Completed:**
  - Stage 1 — Start (completed)
- **Upstream sync:** `origin/main` is at 133fb97 (pull request #1; contains `t0-b1-devkit`, `open-data-run`, `t0-b1-image-size`). Not merged into `t1-b1-n1` yet: `src/cxr/shared/benchmarks.py` has five public-example MIMIC ids in a docstring; KVS to decide. Local `main` (3e5b123) has diverged from `origin/main`; left alone.
- **Test command:** `python -m pytest` (editable install repaired). After the merge, tests need packages that are not installed here (torch, scikit-learn, scipy, statsmodels, lightgbm, matplotlib, pydicom).
- **Open items for KVS:** the merge decision above; approved machine (not known yet); CheXbert weights and licence (not known yet).

## Previous task
- **T0.B1 — Open-data development kit:** finished and merged into local `main`. Open items then recorded: overlay alignment on real NIH X-rays; NIH chronology (assumption); TAIX shard 1 of 37; `runs/registry.csv` handling (Saad).
