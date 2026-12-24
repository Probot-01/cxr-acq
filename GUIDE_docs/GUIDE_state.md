# GUIDE State

- **Active Task:** T1.B1 — Four-state report reader N1 (S2)
- **Branch:** `t1-b1-n1`
- **Current Stage:** Stage 1 (Start) complete, including follow-up; awaiting KVS approval to begin Stage 2 (Requirements)
- **Stages Completed:**
  - Stage 1 — Start (completed)
- **Upstream sync:** `t0-b1-devkit` merged into local `main` (3e5b123) after Saad's review (as stated by KVS); `main` merged into `t1-b1-n1` (177d4e7). Not pushed. `open-data-run` and `t0-b1-image-size` not merged.
- **Test command:** `PYTHONPATH=src python -m pytest` (79 passed) until the editable install in `.venv` is repaired.
- **Open items for KVS:** push `main`; approved machine (not known yet); CheXbert weights and licence (not known yet).

## Previous task
- **T0.B1 — Open-data development kit:** finished and merged into local `main`. Open items then recorded: overlay alignment on real NIH X-rays; NIH chronology (assumption); TAIX shard 1 of 37; `runs/registry.csv` handling (Saad).
