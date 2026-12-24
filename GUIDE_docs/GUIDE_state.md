# GUIDE State

- **Active Task:** T1.B1 — Four-state report reader N1 (S2)
- **Branch:** `t1-b1-n1`
- **Current Stage:** Stage 5 (Code generation plan), draft written; awaiting KVS's approval of the plan and of A14 to A17. No application code yet.
- **Stages Completed:**
  - Stage 1 — Start (completed)
  - Stage 2 — Requirements (approved by KVS, 2026-12-25)
  - Stage 3 — User stories (skipped on KVS's instruction)
  - Stage 4 — Execution plan (approved by KVS with changes, 2026-12-25)
- **Upstream sync:** `docs-n1-decisions` (064c86b, based on `origin/main` 1db9322) merged into `t1-b1-n1` (316e568). This includes pull request 3. `docs-n1-decisions` is local until KVS pushes it. Local `main` (3e5b123) has diverged from `origin/main`; left alone.
- **Test command:** `python -m pytest`. All packages listed in `pyproject.toml` are installed. Last full run: 321 passed, 0 failed, 0 errors, 0 skipped (run in two parallel parts: 296 and 25), and ruff is clean.
- **Open items for KVS:** approve the code generation plan and A14 to A17; push `docs-n1-decisions`; decide on the uncommitted `.gitignore` edit; approved machine (not known yet); CheXbert weights and licence (not known yet); real split hash (Saad, T1.A2); how T1.B2 gets gold patients (KVS and Saad).

## Previous task
- **T0.B1 — Open-data development kit:** finished and merged into local `main`. Open items then recorded: overlay alignment on real NIH X-rays; NIH chronology (assumption); TAIX shard 1 of 37; `runs/registry.csv` handling (Saad).
