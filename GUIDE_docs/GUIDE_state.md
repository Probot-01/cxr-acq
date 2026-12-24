# GUIDE State

- **Active Task:** T1.B1 — Four-state report reader N1 (S2)
- **Branch:** `t1-b1-n1`
- **Current Stage:** Stage 1 (Start) complete, including the sync with Saad's work; Stage 2 (Requirements) not started, awaiting KVS's reviewed plan and approval
- **Stages Completed:**
  - Stage 1 — Start (completed)
- **Upstream sync:** `origin/main` (133fb97) merged into `t1-b1-n1` (ad59b5f). Branch `chore-lock-and-example-ids` (5ac2de1, 44d332a) is local, not pushed and not merged here; sync after its pull request is merged. Local `main` (3e5b123) has diverged from `origin/main`; left alone.
- **Test command:** `python -m pytest`. 79 baseline tests pass; 25 Paper 2 tests fail or error here only because lightgbm, scipy, statsmodels, scikit-learn and matplotlib are not installed (torch and pydicom tests are skipped). T1.B1 needs none of these for fixture work.
- **Open items for KVS:** push the chore branch and open its pull request; upload `t1b1_review.zip` for review; approved machine (not known yet); CheXbert weights and licence (not known yet); real split hash (Saad, T1.A2).

## Previous task
- **T0.B1 — Open-data development kit:** finished and merged into local `main`. Open items then recorded: overlay alignment on real NIH X-rays; NIH chronology (assumption); TAIX shard 1 of 37; `runs/registry.csv` handling (Saad).
