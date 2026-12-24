# GUIDE State

- **Active Task:** T1.B1 — Four-state report reader N1 (S2)
- **Branch:** `t1-b1-n1`
- **Current Stage:** Stage 4 (Execution plan), draft written; awaiting KVS's approval, answers to Q5 and Q6, and approval of A11 to A13. The code generation plan is not started.
- **Stages Completed:**
  - Stage 1 — Start (completed)
  - Stage 2 — Requirements (approved by KVS, 2026-12-25)
  - Stage 3 — User stories (skipped on KVS's instruction)
- **Upstream sync:** `origin/main` (133fb97) merged into `t1-b1-n1` (ad59b5f). Pull request 3 (`chore-lock-and-example-ids`) is open; sync after it is merged. Local `main` (3e5b123) has diverged from `origin/main`; left alone.
- **Test command:** `python -m pytest`. All packages listed in `pyproject.toml` are installed. Last full run: 321 passed, 0 failed, 0 errors, 0 skipped (run in two parallel parts: 296 and 25), and ruff is clean.
- **Open items for KVS:** approve `execution-plan.md`; answer Q5 and Q6; Saad's review of pull request 3; approved machine (not known yet); CheXbert weights and licence (not known yet); real split hash (Saad, T1.A2).

## Previous task
- **T0.B1 — Open-data development kit:** finished and merged into local `main`. Open items then recorded: overlay alignment on real NIH X-rays; NIH chronology (assumption); TAIX shard 1 of 37; `runs/registry.csv` handling (Saad).
