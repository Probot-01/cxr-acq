# GUIDE State

- **Active Task:** T1.B2 — Validation of N1 and confirmation of the finding list (S2)
- **Developer:** KVS (reviewer: Saad)
- **Branch:** `t1-b2-n1-val`, created from `origin/main` (27a1620)
- **Current Stage:** Stage 7 (Finish), step 3.1 done. Unit 1 is committed (3a50034). Unit 2 is approved by KVS (2026-12-26) and committed (00fa1df). The last changes (F7, F8) are committed together with this file. Nothing is pushed. **Next: step 3.2, the real run by KVS on the approved machine**, with `docs/t1b2_real_run.md`. T1.B2 is not complete before that: there is no real score and no signed finding list yet.
- **Stages Completed:**
  - Stage 1 — Start (approved by KVS, 2026-12-25)
  - Stage 2a — Questions (answered by KVS, 2026-12-25: A to Q1 to Q6)
  - Stage 2b — Requirements (approved by KVS with three additions, 2026-12-25)
  - Stage 3 — User stories: skipped on KVS's instruction
  - Stage 4 — Execution plan (approved by KVS with four changes, 2026-12-25)
  - Stage 5 — Code generation plan (approved by KVS, 2026-12-25)
  - Stage 6 — Code and test run (Unit 1 approved with fixes, 2026-12-25; Unit 2 approved, 2026-12-26)
- **Carry into the requirements (KVS, 2026-12-25):** apply the test lock explicitly (`split_df`, plus an own check for C06, which has no `subject_id`), with D-T1B2-1 as the only exception; only counts in error messages, never patient ids; a config entry for the ImaGenome gold attributes file; real-run outputs and registry rows stay out of commits until KVS approves them; backend `patterns`, named in the results.
- **D-T1B2-2 is APPROVED (2026-12-26):** by KVS, with Saad's permission, relayed by KVS; Saad did not sign it himself. TO VALIDATE items stay open. The strongest state is kept, as in main3.pdf T1.B1, not the last annotation of the ImaGenome paper.
- **Upstream sync:** pull request 4 (T1.B1) was merged into `origin/main` on 2026-12-25 (27a1620). The files are the same as in 50a402f. Local `main` (3e5b123) has diverged from `origin/main`; left alone.
- **Test command (PowerShell):** `$env:PYTHONPATH="src"; $env:MPLBACKEND="Agg"; python -m pytest`. On this PC run it in parts: 8 GB RAM.
- **Data:** no real data is in use. Work is on invented data only.
- **Before the real run (KVS only):** D-T1B2-1 (opening the gold patients' reports) is approved with its additions; D-T1B2-2 (scoring rules) is approved; `rules_signed` stays false until KVS sets it on the approved machine; KVS confirms the "not validated" findings after `check`; real C02 and C05; frozen split hash (Saad, T1.A2); data access; approved machine (not known yet).

## Previous tasks
- **T1.B1 — Four-state report reader N1:** merged into `origin/main` (pull request 4). Saad confirms the review (relayed by KVS, 2026-12-25; not a GitHub review). Its records are kept with the prefix `t1-b1-` in `discover/` and `build/plans/`; its audit entries stay in `audit.md`. Open items: CheXbert check pending; backend of the real run (KVS and Saad); clause 6 of CheXbert's licence (mentor); MIMIC version at download.
- **T0.B1 — Open-data development kit:** finished. Open items then recorded: overlay alignment on real NIH X-rays; NIH chronology (assumption); TAIX shard 1 of 37; `runs/registry.csv` handling (Saad).
