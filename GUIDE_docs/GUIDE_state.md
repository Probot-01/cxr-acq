# GUIDE State

- **Active Task:** T1.B1 — Four-state report reader N1 (S2)
- **Branch:** `t1-b1-n1`
- **Current Stage:** Stage 6 (Code and test run). Unit 1 approved by KVS with fixes F1 to F8, which are done and tested. Unit 2 (steps 2.1 to 2.11) approved to start.
- **Stages Completed:**
  - Stage 1 — Start (completed)
  - Stage 2 — Requirements (approved by KVS, 2026-12-25)
  - Stage 3 — User stories (skipped on KVS's instruction)
  - Stage 4 — Execution plan (approved by KVS with changes, 2026-12-25)
  - Stage 5 — Code generation plan (approved by KVS with a change to A14, 2026-12-25)
- **Upstream sync:** `docs-n1-decisions` (3fc0e78, based on `origin/main` 1db9322) merged into `t1-b1-n1` (bc9baad). `docs-n1-decisions` is local until KVS pushes it. Local `main` (3e5b123) has diverged from `origin/main`; left alone.
- **Test command:** `python -m pytest`. All packages listed in `pyproject.toml` are installed. Last full run: 1028 passed, 0 failed, 0 errors, 0 skipped (run in two parallel parts: 1003 and 25), and ruff is clean.
- **Open items for KVS:** push `docs-n1-decisions`; the uncommitted addition to D-T1B1-1 in `DECISIONS.md`; approved machine (not known yet); CheXbert weights and licence (not known yet); real split hash (Saad, T1.A2); how T1.B2 gets gold patients (KVS and Saad).

## Previous task
- **T0.B1 — Open-data development kit:** finished and merged into local `main`. Open items then recorded: overlay alignment on real NIH X-rays; NIH chronology (assumption); TAIX shard 1 of 37; `runs/registry.csv` handling (Saad).
