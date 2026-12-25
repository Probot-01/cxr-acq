# GUIDE State

- **Active Task:** T1.B1 — Four-state report reader N1 (S2)
- **Branch:** `t1-b1-n1`
- **Current Stage:** Stage 7 (Finish). Units 1 and 2 and the fixes H1 to H3 are committed on `t1-b1-n1` (591d4e3, f8864d2, 07e578e), followed by the Finish documents. Nothing is pushed. Next: KVS pushes the branch and opens the pull request for Saad (step 3.4), then the Kaggle checks (3.5, 3.6).
- **Stages Completed:**
  - Stage 1 — Start (completed)
  - Stage 2 — Requirements (approved by KVS, 2026-12-25)
  - Stage 3 — User stories (skipped on KVS's instruction)
  - Stage 4 — Execution plan (approved by KVS with changes, 2026-12-25)
  - Stage 5 — Code generation plan (approved by KVS with a change to A14, 2026-12-25)
- **Upstream sync:** `docs-n1-decisions` (3fc0e78) merged into `t1-b1-n1` (bc9baad). It is now `origin/main`. Local `main` (3e5b123) has diverged from `origin/main`; left alone.
- **Test command:** `python -m pytest`. All packages listed in `pyproject.toml` are installed. Last full run: 1202 passed, 0 failed, 0 errors, 0 skipped (run in 14 groups, two at a time), and ruff is clean.
- **Open items for KVS:** push and pull request; the MIMIC version at download; approved machine (not known yet); CheXbert weights and licence (not known yet); real split hash (Saad, T1.A2); how T1.B2 gets gold patients (KVS and Saad).

## Previous task
- **T0.B1 — Open-data development kit:** finished and merged into local `main`. Open items then recorded: overlay alignment on real NIH X-rays; NIH chronology (assumption); TAIX shard 1 of 37; `runs/registry.csv` handling (Saad).
