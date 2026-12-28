# GUIDE State

- **Active Task:** T2.B1 — Anatomical zones from CheXmask (S3) and zone validation: **code finished, real run deferred.** Not complete: the MIMIC numbers, the MIMIC overlays and the IoU table are missing
- **Current stage:** Stage 7 — Finish (2026-12-28): steps 3.1 to 3.7, 4.1 and 4.2 are done. Steps 4.3 and 4.4, the real run and the look at the MIMIC overlays, are deferred
- **Stages completed:** Stage 1 — Start (approved by KVS, 2026-12-26); Stage 2a — Questions (answered by KVS, 2026-12-26: A to Q1 to Q6, with additions); Stage 2b — Requirements (approved by KVS with changes to R6, R9 and R15, 2026-12-27); Stage 4 — Execution plan (approved by KVS with five changes, 2026-12-27); Stage 5 — Code generation plan (approved by KVS with six changes, 2026-12-27); Stage 6 — Code and test run (Unit 1 approved with three changes, 2026-12-27; Unit 2 approved with four fixes, 2026-12-28)
- **Next:** KVS pushes commits 4 and 5 and opens the pull request to `main`; Saad looks at it. Before gate G-P2: the decision about the gold boxes (D-T2B1-4, open). Later: the real run, item 9 of "Deferred work" in `KNOWN_ISSUES.md`
- **Kaggle run (KVS, 2026-12-28, commit 9a898b9):** all nine cells passed; R18 and R19 are met. Results: `docs/t2b1_runs.md`, section 1.5. KVS checked the NIH figure: all 25 films plausible, two notes in `KNOWN_ISSUES.md`
- **Decisions:** D-T2B1-1, 2, 3 and 5 approved by KVS (2026-12-28), not yet seen by Saad. D-T2B1-4 is open
- **Size check (KVS, 2026-12-27):** height and width in CheXmask's `MIMIC-CXR-JPG.csv` are right as stated (first 200 MB); the ID column is `dicom_id`. The masks need not be rebuilt.
- **Branch:** `t2-b1-zones`, created 2026-12-26 from `main` at 8f9ac07. Commit 1 (documents): 8868c48, 2026-12-27. Commit 2 (Unit 1): 2026-12-27, "feat(t2b1): CheXmask masks to C07 zones". Commit 3 (Unit 2 with the four fixes): 2026-12-28, "feat(t2b1): zone checks, IoU table, overlay and Kaggle guide". KVS pushed these three; `origin/t2-b1-zones` is at 9a898b9 (checked with git, 2026-12-28). Commit 4 (documents of Finish): c549702, 2026-12-28, "docs(t2b1): Kaggle results, decisions and status". Commit 5 (note on the NIH figure): 2026-12-28, "docs(t2b1): revise the note on panel 22". Commits 4 and 5 were not pushed when commit 5 was made. The branch is not merged.
- **Developer:** KVS
- **Upstream sync (checked with git, 2026-12-26):** `docs-pending-work` is merged into `origin/main` through pull request 6 (8f9ac07). Local `main` was fast-forwarded to it, so both are the same commit.
- **Limits:** no licensed data and no approved machine. T2.B1 is built on invented data. KVS ran the open NIH check on Kaggle; the real run comes later on the college machine.
- **Waiting work:** see the section "Deferred work: KVS (Workstream B)" in `KNOWN_ISSUES.md`.
- **Test command (PowerShell):** `$env:PYTHONPATH="src"; $env:MPLBACKEND="Agg"; python -m pytest`. On this PC run it in parts: 8 GB RAM.
- **Data:** no licensed data is in use. The agent works on invented data only; KVS used open NIH files on Kaggle.

## Previous tasks
- **T1.B2 — Validation of N1 and confirmation of the finding list (S2): code merged, real run deferred.** Not complete: there is no real score and no decision on the finding list F.
  - **Code:** merged into `main` through pull request 5 (7f5d3ab, 2026-12-26). Branch `t1-b2-n1-val`; nothing on it is waiting to be pushed. GitHub shows no review on the pull request.
  - **Real run (step 3.2, KVS):** deferred until there is licensed data and an approved machine (planned: the college GPU machine, not recorded as approved yet). See items 1 to 3 and 5 of "Deferred work" in `KNOWN_ISSUES.md`. Guide: `docs/t1b2_real_run.md`.
  - **Stages completed:**
    - Stage 1 — Start (approved by KVS, 2026-12-25)
    - Stage 2a — Questions (answered by KVS, 2026-12-25: A to Q1 to Q6)
    - Stage 2b — Requirements (approved by KVS with three additions, 2026-12-25)
    - Stage 3 — User stories: skipped on KVS's instruction
    - Stage 4 — Execution plan (approved by KVS with four changes, 2026-12-25)
    - Stage 5 — Code generation plan (approved by KVS, 2026-12-25)
    - Stage 6 — Code and test run (Unit 1 approved with fixes, 2026-12-25; Unit 2 approved, 2026-12-26)
    - Stage 7 — Finish: step 3.1 done (2026-12-26); step 3.2, the real run, is deferred
  - **Carry into the requirements (KVS, 2026-12-25):** apply the test lock explicitly (`split_df`, plus an own check for C06, which has no `subject_id`), with D-T1B2-1 as the only exception; only counts in error messages, never patient ids; a config entry for the ImaGenome gold attributes file; real-run outputs and registry rows stay out of commits until KVS approves them; backend `patterns`, named in the results.
  - **D-T1B2-2 is APPROVED (2026-12-26):** by KVS, with Saad's permission, relayed by KVS; Saad did not sign it himself. TO VALIDATE items stay open. The strongest state is kept, as in main3.pdf T1.B1, not the last annotation of the ImaGenome paper.
  - **Before the real run (KVS only):** D-T1B2-1 (opening the gold patients' reports) is approved with its additions; D-T1B2-2 (scoring rules) is approved; `rules_signed` stays false until KVS sets it on the approved machine; KVS confirms the "not validated" findings after `check`; real C02 and C05; frozen split hash (Saad, T1.A2); data access; approved machine (not known yet).
  - **Records:** kept with the prefix `t1-b2-` in `discover/` (renamed 2026-12-26, content unchanged, so links inside them still use the plain names) and `build/plans/`; audit entries in `audit.md`.
- **T1.B1 — Four-state report reader N1:** merged into `origin/main` (pull request 4). Saad confirms the review (relayed by KVS, 2026-12-25; not a GitHub review). Its records are kept with the prefix `t1-b1-` in `discover/` and `build/plans/`; its audit entries stay in `audit.md`. Open items: CheXbert check pending; backend of the real run (KVS and Saad); clause 6 of CheXbert's licence (mentor); MIMIC version at download.
- **T0.B1 — Open-data development kit:** finished. Open items then recorded: overlay alignment on real NIH X-rays; NIH chronology (assumption); TAIX shard 1 of 37; `runs/registry.csv` handling (Saad).
