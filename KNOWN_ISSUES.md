# Known issues

- C15 `prereg.yaml` schema is written at T4.J1, not in P0.
- CheXbert weights availability is to be checked in P0 (T1.B1 needs them).
- `environment.yml` is not yet locked with conda-lock; do this on the approved machine.
- T1.A1 posture: the DICOM header reader is written (`scripts/t1a1_read_posture.py`, reads
  PatientOrientationCodeSequence with pydicom, stop_before_pixels). It must be run on the approved machine
  before `t1a1_build_manifest.py`; then check `reports/tables/p1_posture_codes.csv` and add any unmapped codes
  to `posture_map` in `configs/shared/manifest.yaml` (unmapped codes become "unknown").
- T1.A1 acceptance on real data (377,110 images, 227,827 studies; 60-minute cut checked on the histogram)
  is to be verified by the developer.
- T1.A2 needs the four benchmark patient lists in data/interim/benchmarks/ (one raw subject_id per line).
  Build them with `scripts/t1a2_extract_benchmarks.py` (configs/shared/benchmarks.yaml) on the approved machine.
  The file names and columns in that config follow the PhysioNet pages; the MS-CXR CSV columns are not
  documented there, so the config reads the COCO JSON image paths. Check them against the downloads.

## Deferred work: KVS (Workstream B), logged 2026-12-26
Checked against this repository and the task cards in main3.pdf. No approved machine is recorded yet. The plan is the college
GPU machine (item 2). Task numbers in brackets are the cards.

### A. Waiting for licensed data and the approved machine
- [ ] **1. KVS's PhysioNet access (T0.B2):** MIMIC-CXR, MIMIC-CXR-JPG, Chest ImaGenome, Lunguage, MS-CXR, MS-CXR-T.
  Also VinDr-CXR, which is only needed later, for the external test (T4.B3).
  - Left: status not recorded (`docs/data_governance.md` says "requested on TBD"). Each dataset needs its own signed agreement.
  - Waits for: KVS and PhysioNet. Saad: not needed.
- [ ] **2. College machine recorded as approved (T0.A1, Saad's card).**
  - Left: `docs/data_governance.md` is a draft. Machine, access, storage with encryption, and the date the mentor was informed
    are all TBD. Saad and KVS both sign. Minimum hardware: `docs/setup.md`.
  - Waits for: the details of the machine. Saad: needed.
- [ ] **3. Real C02 and C05 (T1.A1, T1.A2, Saad's cards).**
  - Left: the scripts are merged but have not run on real data. See the T1.A1 and T1.A2 points at the top of this file. The split
    hash is "Not set yet" in `DECISIONS.md`.
  - Waits for: licensed data and item 2. Saad: needed. Saad freezes the split hash, and both sign it (main3.pdf, end of P1).
- [ ] **4. T1.B1: real run of N1, with the label distribution table.**
  - Left: see "Pending" in section T1.B1 (CheXbert check, backend). Then the pilot and the full run. Test patients are left out
    until G-P4 (D-T1B1-2), so C06 needs a second run then.
  - Waits for: items 1 to 3. Saad: needed for the choice of the backend.
- [ ] **5. T1.B2: `check`, mapping review, `score`, then the decision on the finding list F.**
  - Left: every step of `docs/t1b2_real_run.md`. See section T1.B2. The task is not complete before the decision, and no model may
    be trained before it.
  - Waits for: items 1 to 3. Saad: needed, reviews the decision.

### B. GPU work, set aside for the college GPU (Kaggle for open or invented data only)
- [ ] **6. T0.B2: RAD-DINO speed check.**
  - Left: `scripts/t0b2_gpu_check.py` is not written yet. Then run it on 64 dev-kit images and write `reports/compute_check.md`
    (images per second, peak memory, projected time for 240,000 images).
  - Waits for: the college GPU, no licensed data. Saad: not needed.
- [ ] **7. T2.B2: real feature extraction (C08).**
  - Left: all of it. For the licence check of RAD-DINO see section T4.A3.
  - Waits for: items 1, 2, 9 and 11. Item 6 shows how long it takes. Saad: not needed.
- [ ] **8. T2.B3: real training of the scorer S4 (C09).**
  - Left: the code too (`src/cxr/shared/scorer.py` is not written yet), then training, calibration and the frozen version.
  - Waits for: items 4 (its labels), 5 and 7. Saad: needed, reviews.

### C. Parts of T2.B1 that need licensed data
- [ ] **9. T2.B1: the real run. Code finished, real run deferred (2026-12-28).** Guide: `docs/t2b1_runs.md`, Part 2.
  - Left: zones for the MIMIC images (C07), with usable zones for at least 95% of the frontal images or the shortfall explained.
  - Left: the overlay figure of 25 MIMIC films, judged by KVS and by Saad.
  - Left: the silver rows of `reports/tables/zone_iou.csv`. Before them, settle the names of the silver files and whether their
    boxes include the last pixel (section 2.2 of the guide).
  - Left: the gold rows. They need a decision first, before gate G-P2 (D-T2B1-4, open): opening the gold boxes, zones for the gold
    films, and the form of the image ids in the gold file. The gold patients are in the test split. D-T1B2-1 opens them for T1.B2
    only, and not their images.
  - Waits for: items 1 to 3 (C01 comes from the same run as C02). Saad: needed for the overlays and, with the mentor, for the gold
    decision. Saad has not yet seen D-T2B1-1, 2, 3 and 5.

### D. Independent work, can be done now (not deferred)
- [x] **10. T2.B1 code on open and invented data.** Done 2026-12-28, with the checks on Kaggle. What is left of the task is item 9.
- [ ] **11. T2.B2 code, tested on invented data.**
  - Left: `src/cxr/shared/features.py`, a script that can resume, and the test that masks and images are transformed alike.
  - Waits for: nothing. Saad: only to confirm the C08 shard layout, which section T4.A3 assumes.
- [ ] **12. T3.B2: novelty search for Paper 1.**
  - Left: all of it: at least 30 candidates, 5 read in full, `docs/novelty_p1.md`.
  - Waits for: nothing, no data needed. Saad: needed, the card says "KVS with Saad".

## T4.A1 / T4.A2 (Paper 2 reference, conformal decision)
- Raw LightGBM quantiles under-cover by 2-3 points on synthetic data at n = 5,000 with deeper trees
  (0.87-0.88 at 90%); shallow trees (num_leaves 3) stay within 2 points, so 3 is in the tuning grid.
  The Mondrian conformal step restores coverage (tested). Check raw coverage on real val pairs.
- OOD rule "any descriptor outside the 1st-99th calibration percentile" is applied to 10 columns
  (g0 and g1 - g0 for five descriptors); on in-distribution synthetic data about 20% of rows become
  indeterminate for this reason alone. Decide at G-P4 whether to keep it, widen the percentiles
  (config `ood_percentiles`) or use a joint rule.
- Strata are view transitions (crossed with posture where >= n_min patients), pooled over findings,
  as written in the methodology; `strata_by_finding: true` calibrates per finding instead. To decide.
- `w_max` and the S4 `absent_threshold` are not set (configs/paper2/t4a2_decision.yaml): no width check
  and "new"/"resolved" come only from NEG report states until they are. scripts/t4_decide_test.py
  refuses the test split while either is unset (2026-12-24). w_max is suggested from val
  change labels (`val_change_labels`, rule 2 x median |delta_s| of labelled changes, TO VALIDATE).
- Known absent: report NEG, or report UNM and score below the absent threshold. A POS or UNC report
  blocks "new"/"resolved" even when the score is low (stricter than the plan's wording).
- B2.0 is fitted and evaluated on val (the plan chooses its threshold on val), so its val coverage is
  in-sample.
- `src/cxr/paper2/inputs.py` (T4 input table) overlaps with `src/cxr/paper2/pairs.py` (T3); merge later.

## T2.A1 / T2.A2 (acquisition descriptors C10, stable-pair miner N2 C11)
Written before T2.B1 (zones) and T1.B1 (report reader) exist; tested on invented stand-ins
(`tests/synthetic_t2.py`). See `docs/t2_inputs.md`.
- Confirm with T2.B1 (**confirmed for our code by KVS's T2.B1 tests, 2026-12-27; the overlays of 25 open NIH films are plausible
  (KVS, 2026-12-28); the MIMIC overlays are still to be checked**): C07 masks are at image size and use CheXmask RLE (1-based
  starts, row-major; `settings.rle_base` in configs/shared/acquisition.yaml). Right lung = union of R* zones, left = L*, heart = CS.
- Descriptor definitions the plan leaves open (to decide when real masks exist): mid-height = middle row of
  both lungs; widths averaged over a band of 5% of lung-field height (`midband_frac`); lung height = vertical
  extent of each lung, averaged. g_rot > 0 means the heart centroid is towards image right.
- OOD flag uses all five descriptors including rca ("any descriptor" in the card), so very high rca also flags;
  a missing descriptor (no zones, mask quality fail) counts as OOD. Interacts with the T4 OOD question above.
- C10 covers non-test films only until G-P4 (`include_test: true` needs CXR_UNLOCK_TEST); T5 test evaluation
  needs a re-run then.
- N2 scope choices: a study-wide "no interval change" only qualifies findings the current report mentions
  (C06 not UNM; `study_scope_requires_mention`); any study-scoped change phrase blocks all findings; a no-change
  clause about lines, tubes, mediastinum etc. is ignored. C2 zones = C06 zones with POS/NEG/UNC. All conservative
  for precision; check on the audit.
- N2 phrase lists in configs/paper2/n2.yaml are a first version, to tune on the 200-unit audit before G-P2.
- N2 uses a built-in sentence splitter until T1.B1's `cxr.shared.reports_n1` exists; then set `reader: n1`
  (needs `sentences()` and `label_sentence()`; API to confirm with KVS) so evidence ids match C06 sentence_ids.
- Audit unit is (pair, finding), not pair. Final precision = adjudicated mark, else the readers' common mark;
  per-reader precision and Cohen's kappa are also reported.
- C1 rows use `c1_valid_zones` (finding -> zones) in n2.yaml; replace with the valid (f, r) list after T1.B2.
- C11 path aligned (2026-12-24): every Paper 2 table lives in data/processed/paper2/, checked by
  tests/unit/test_config_paths.py.

## T4.A3, T4.A4, T5.A3, T6.A1, T6.A3, T6.A4, T7.A1 (written on stand-in inputs, 2026-12-17)
No real data has been run. Open method questions are listed for the point where the project reaches them.
- Dependencies: `torch` and `matplotlib` added to pyproject (matplotlib was already used by the T5 figures but
  not declared). Change graph is plain PyTorch (no PyTorch Geometric): mean aggregation and a small GAT layer.
- T4.A2 now also writes C13 for fit (`also_decide`) as input to the change graph. Fit intervals are in-sample
  (the reference was fitted on fit), so fit evidence is tighter than val/test evidence.
- C16 change-graph contract (nodes, edges) added; `contracts/` changed for this, as the T4.A4 card needs it.
- Graph (configs/paper2/graph.yaml): the finding-relation list (oedema with cardiac silhouette, same-zone pairs)
  is a first version TO VALIDATE with KVS. Temporal relation is a node input (prior state, s0), not an edge.
- Graph labels: ImaGenome relations plus C2 stable rows; rows where the two disagree are dropped. Stable rows
  without a C13 decision are dropped in T4.A4.
- All graph models, including A, get the calibrated evidence as a skip input, so the comparison is about edges.
- E2.8 choices marked SET in prereg_paper2.template.yaml: seed aggregation (mean_prob vs seed0), keep rule on
  pooled benchmarks vs primary only, "beats B" by CI or point estimate. Decide at T4.J1.
- "Calibration before/after the graph" is not computed: the graph does not change the conformal intervals.
- T4.A3 (B2.4): threshold rule (macro_f1 vs stable_fcr on val) to decide; encoder licences (BioViL-T, RAD-DINO)
  to verify from the model cards before use; C08 shard layout (header.json beside the .npy files, image-level
  index) is assumed, not a contract.
- T6.A1 N3/N5: cue and change-word lexicons are first versions to tune on the 100-claim audit. A claim with no
  side/level word covers every zone of the finding; prereg `e2_5.zone_rule` (all/any) decides when it is flagged
  (default all). Mixed-direction clauses are not checked. The odds ratio uses a Woolf CI (0.5 correction on zero
  cells) and Fisher's p, ignoring patient clustering; the flag rate uses a patient-cluster bootstrap. Added
  optional `paper2.e2_5` to the prereg schema and template.
- T6.A3 E2.6: noise levels (multiples of the descriptor sd) are TO VALIDATE against T2.A1 repeatability. Changed-
  pair injection needs a file of cal_p2 rows with a known change (`changed_rows`, e.g. ImaGenome on cal_p2
  pairs), not yet made. Scorer swap refits the reference with the frozen T4.A1 parameters and drops the S4
  absent thresholds (score units differ). Only the s0-logit swap has a config; C12 p*, BioViL-T and TILA scorer
  files need one config each when they exist.
- No script yet writes C13 on the test split for ours and B2.0-B2.4 at each alpha (inputs of T5.A1/A2, E2.5).
  Listed as a pending step in configs/reproduce/paper2.yaml.
- T7.A1: Paper 1 experiment steps and KVS's B steps are pending in configs/reproduce/. Number-audit tolerances for
  GPU non-determinism are not set. The repository has no LICENSE file; shareability of weights trained on
  MIMIC-CXR is TO VALIDATE against the PhysioNet terms.
- Test-split C13 for ours and B2.0-B2.3 now comes from `scripts/t4_decide_test.py` (one confirmatory run,
  rehearsal on val). Open: B2.0 and B2.3 are not conformalised and abstain only for mask failure
  (`uncalibrated_abstain`), while ours/B2.1/B2.2 also abstain for OOD and width; decide at G-P4 whether the
  baselines get the same abstention set. At an alpha the T4.A1 bundle was not fitted at (0.05), models are
  refitted with the frozen T4.A1 parameters. T4.A3 must list `test` in `predict_splits` for b2_4_test.parquet;
  T5 configs now point at that name.

## T0.B1 (open-data dev kit)
- T0.B1 `C07` zones: CheXmask v1.0.0 covers NIH ChestX-ray14 only, not TAIX-Ray; `C07` in `data/processed/devkit/` is therefore NIH-only.
- T0.B1 NIH pair order is an assumption: pairs follow `Follow-up #` because NIH has no acquisition dates. The `Image Index` filename suffix differs from `Follow-up #` for 24,106 of 112,120 images (3,154 patients), so 4,479 of 81,315 pairs have a prior filename suffix above the current one. KVS decision (2026-12-19): keep `Follow-up #`; not verified against NIH's official README.
- T0.B1 TAIX-Ray covers shard 1 of 37 only (`train-00000-of-00037.parquet`, fold 0, 3,719 images, 841 patients). The full dataset is needed later for E2.0b. TAIX has no view column (view is UNKNOWN), one study per image, no study dates and no pairs in the dev kit.
- T0.B1 synthetic reports (`tests/fixtures/reports/`) are invented templates, not realistic reports. "Effusions have resolved." is state NEG with `phrase_type=resolved` in `categories.csv` (C06 has no separate state).
- T0.B1 mask/image overlay alignment: checked on 20 real NIH X-rays in the open-data dev run (`reports/figures/devrun_nih_overlay.png`); masks line up.
- T0.B1 `runs/registry.csv`: the row from the `--taix-only` run has `git_commit` `f2e2ee3-dirty` and a Windows absolute path in `config_path`. Re-record the run after the commit. Whether `runs/registry.csv` should stay tracked (`.gitignore` un-ignores it) is for Saad (owner of `runs.py`).
- `make` is not available on this machine, so tests were run directly with `PYTHONPATH=src python -m pytest` (the `make test` target is `$(PY) -m pytest`).
- T0.B1 C01 `rows`/`cols`: NIH rows are filled from CheXmask `Height`/`Width` (the size the masks are coded at) and get `pixel_aspect` from the original film size in `Data_Entry_2017_v2020.csv` (`fill_nih_geometry`). TAIX rows still have rows = cols = 0 and `pixel_aspect` NaN: the TAIX metadata CSV has no image size. Fill them from the TAIX images before any TAIX run of T2.A1. The existing `data/processed/devkit/` tables need a full re-run of `scripts/t0b1_devkit.py` (not `--taix-only`) to pick this up.

## T1.B1 (report reader N1, C06)
Built and tested on invented reports only. Every word list and rule marked TO VALIDATE is measured in T1.B2.
- Pending:
  1. **CheXbert check.** Clause 5 of CheXbert's `LICENSE.pdf` forbids moving the software to another location without
     Stanford's written permission, so the weights and the program do not go to Kaggle or Colab. The check may run later on
     the approved machine, with invented text only and everything downloaded there directly from Stanford, or on Kaggle
     after written permission. Until then the `chexbert` backend stays NOT VERIFIED. Steps: `docs/t1b1_kaggle_checks.md`.
     Open for KVS: if the weights are in an old format, loading them can run code hidden in the file. Q6 allowed that only
     on Kaggle, away from the real reports. The guide stops there until KVS decides again.
  2. **Backend of the real run.** Before it, KVS and Saad decide: wait for the CheXbert check, or use `patterns`, the
     fallback named in main3.pdf. Never switch silently.
  3. **Question for the mentor.** Clause 6 of the licence says that programs based on CheXbert belong to Stanford. Does this
     concern our own loader, which was written from the public description?
- C06 has no test patients until G-P4 (D-T1B1-2). T1.B2 reads the gold patients under D-T1B2-1.
- The merge step holds the whole table in memory. Measured by KVS's reviewer on Linux: 8,008,320 invented rows in 120
  seconds with at most 2.8 GB. With test patients (about 9.8 million rows) expect about a quarter more.
- Known limits of the `patterns` backend:
  - "Small on the right. None on the left.": a separate sentence without a finding word is not linked to the one before.
  - "Small effusion on the right, none on the left or in the lingula" loses the left side.
  - "Fluid in the fissure" and "blunting of the costophrenic angle" give no finding.
  - "Opacity at the right base likely representing atelectasis": the atelectasis explains the opacity, but it gets the
    whole right side with `zone_inferred=True`, not the exact zone. After a place on both sides ("at both bases") it gets
    both whole lungs. An oedema that explains the opacity gets all six zones (D-T1B1-3).
  - The place stays with the first finding only directly behind "at", "in", "of", "on" or "over" (H2). In "opacity seen at
    the right base likely representing atelectasis" (also "is seen at", "within", "projecting over") the place still goes to
    the atelectasis, and the opacity is spread over all zones.
  - Two places with only a comma between them: "Opacities in the right base, left mid lung may represent atelectasis" is
    read as two statements, like "Effusion on the right, left base likely atelectasis" (H2). With "and" it is a list.
  - "Effusion on the right, lower lobe likely atelectasis" is read as one place, so the effusion gets the right lower zone
    without the costophrenic angle.
  - "Perihilar opacities, worse on the right" gives the right zone only: the finding has a level of its own but no side.
  - H1 (a comparison with a verb limits the finding, with exceptions) is TO VALIDATE. "Effusions are present, larger on the
    right" has a verb too, so it gives the right side only.
  - H3 ("evaluation of" and "to evaluate" a known finding is POS) is TO VALIDATE. Without "the", "this" or "known" it stays
    UNC ("CT to evaluate left upper lobe nodule").
  - "Evaluation of the lungs shows consolidation", "... shows no consolidation" and "evaluation of the bases is limited due to
    effusion" are UNC, because "evaluation of" counts as a question. They should be POS, NEG and POS.
  - "Suspect early left lower lobe consolidation." is POS, should be UNC.
  - "No pneumothorax status post right thoracentesis." is NEG on the right only, should be NEG on both sides. "No
    pneumothorax following left lung biopsy." has the same problem.
- Airspace disease counts as consolidation, as in `n2.yaml`. CheXpert's phrase list puts it under lung opacity, so
  `patterns` and CheXbert may disagree.
- On resume, a shard with reports that never existed is read again every time (G4). This only costs time.
- [ ] **For KVS, before the first real run of T1.B1:** `scripts/t1b1_labels.py` calls `start_run` without `runs_dir`, so a real run
  adds a row to `runs/registry.csv`, which git tracks in a public repository. Fix it on its own branch, for example with a
  `runs_dir` in the config, as `scripts/t1b2_n1_validation.py` does. It is one of the seven code files that T1.B2 watches
  (D-T1B2-2). (Noted 2026-12-27.)

## T1.B2 (validation of N1, finding list)
Recorded at the start of the task, 2026-12-25.
- **Backend of the T1.B2 real run: decided** (KVS; Saad agrees, relayed by KVS, 2026-12-25). Use `patterns`, unless CheXbert
  has passed its check on the approved machine first. Never switch silently; the results name the backend. The first
  proposal was: `patterns` if CheXbert's file cannot be loaded safely, and back to CheXbert only if `patterns` is below
  the bar. The backend of the real C06 run (T1.B1, point 2 above) is a separate decision.
- `tests/integration/test_t0b1_end_to_end.py` failed once on Windows because Matplotlib opened a window. Setting
  `MPLBACKEND=Agg` before the tests should avoid it. Fix later on a separate branch.
- For Saad: `configs/reproduce/paper2.yaml` calls the scorer step T1.B2 (`t1b2_scorer`), but in main3.pdf the scorer is T2.B3
  and T1.B2 is this validation.
- **Status (2026-12-26):** `check` and `score` are built and tested on invented data only. No real run yet, so N1's real scores
  and the finding list are NOT VERIFIED. The invented reports use wording that N1 reads correctly, so their scores say nothing
  about real reports. The synthetic tables are not in `reports/tables/` (KVS): they contain planted errors.
- **Before the real run** (`docs/t1b2_real_run.md`): the real C02 and C05 exist, the split hash is frozen, and the approved
  machine is known. D-T1B2-2 is approved (KVS, with Saad's permission, relayed by KVS on 2026-12-26). `rules_signed` stays
  false in the repository; KVS sets it on the approved machine.
- `configs/shared/n1_gold_map.yaml` is NOT VERIFIED. The columns of the ImaGenome gold file are not documented, so the first real
  `check` will stop and list them. If the file has another structure, the reading step needs a code change.
- An unknown section or finding name reads as UNM, and an unknown phrase for "resolved" stays positive. Both count against N1.
  KVS reviews all of them before `score`.
- G-P1 can be reached on one gold set alone, if the other has no finding with enough gold (D-T1B2-2). The output names it.
- Zone level: a positive entry for a whole side leaves its zones unscored, so few POS zones may remain.
- The script notices changes in the rules, seed, backend, split hash, mapping and seven code files, including
  `src/cxr/stats/resampling.py`, which draws the patients for the intervals. It does not notice changes in C02, the gold
  files, the reports or other code, for example `src/cxr/shared/io.py`.
- **Settled (2026-12-26):** the ImaGenome paper builds its report level from the last annotation of each place and finding.
  D-T1B2-2 takes the strongest state on both sides, as main3.pdf T1.B1 does. Our numbers are therefore not directly comparable
  with that paper's report level.
- A finding with too little gold in both sets stays in F, marked "not validated". KVS confirms this after `check` and before
  `score`; the script does not ask for it.

## T2.B1 (zones from CheXmask, C07)
**Status (2026-12-28): code finished, real run deferred** (item 9 of "Deferred work"). Built on branch `t2-b1-zones` and tested on
invented data. The checks on Kaggle (whole test suite, benchmark, comparison on open NIH films) are done and passed on commit
9a898b9; results in `docs/t2b1_runs.md`, section 1.5. **Not complete:** the MIMIC run, the look at the MIMIC overlays by both
developers, and the silver and gold rows of the IoU table are missing.
- **NIH figure, checked by KVS on 2026-12-28: all 25 films are plausible.** This is evidence from open data. It does not replace the
  check of the MIMIC overlays by both developers. Two notes for that check and for the IoU table; no rule changes now:
  - (a) Panel 22 (RCA 0.82): the lower boundary of the patient's left lung is obscured by a bright region. LLZ and LCP appear to
    remain within the lower lateral chest, although their exact anatomical boundary cannot be confidently determined from this
    film. Both zones overlap the heart there, and slightly also in panel 24 (RCA 0.85). A good RCA does not prove that every zone
    is right.
  - (b) In panels 4, 15 and 22 one CP zone is wide and flat. That follows the rule of the card. The silver IoU has to show whether
    the rule is good enough.
- **Two limits of the Kaggle checks:**
  - (a) All NIH films are square and none was resampled. So the size check and the resampling are tested on invented films only.
  - (b) The projected run time assumes that 8 workers are as fast per film as 4. With 4 workers it is about 7.9 hours.
- **The gold rows need a decision before gate G-P2 (KVS, Saad, mentor; D-T2B1-4, open).** It has to cover opening the gold boxes,
  making zones for the gold films, which are test films and so not in C07, and the form of the image ids in the gold file. Until
  then the rows say "not computed, decision pending".
- **For T4.B3:** `include_test: true` in the zone config opens **all** test patients, not only the MS-CXR and ImaGenome gold
  patients that T4.B3 needs. T4.B3 has to settle how to limit that.
- **Run time:** main3.pdf, section 3.1, says that every step without a GPU takes "minutes to an hour". This does not hold for the
  zones. Measured for one film of 3000 x 2500: about 0.7 s on KVS's PC (5 invented films); on Kaggle 0.32 s with 1 worker and
  0.47 s with 4 (60 invented films). Projected from Kaggle for 240,000 films with 8 workers: 4.0 hours. Our limit is 12 hours.
- NOT VERIFIED for the real run: the image folder, the names of the silver files, the columns of the gold box file, the form of
  its image ids (to be settled with D-T2B1-4), and whether `x2` and `y2` of ImaGenome are the
  last pixel inside. The guide has a check for the silver boxes.
- A single changed byte in a finished shard is not always noticed when the shard is read back, because Parquet files here have
  no checksum. A shard that cannot be read stops the run with its number.
- **Requirement for T2.B2 (KVS, 2026-12-26): make no feature for a zone with `area_px` 0.** `quality_ok` depends only on the RCA,
  so an empty zone can have `quality_ok` True. Without a feature the zone gets no score, and Paper 2 drops it: `build_pair_table`
  (`src/cxr/paper2/inputs.py`) and `build_nodes` (`src/cxr/paper2/graph_build.py`) keep only rows with a score on both films
  (checked in the code). The scorer of T2.B3 is not written yet; it must give no score where there is no feature.
- **For Saad, blocks nothing:** the counts in T3.A1 (`quality_table`) and T3.A3 (`graph_counts`) use `mask_ok` without scores. A zone
  with `area_px` 0 and a good RCA counts as passed there, so these counts can be a little too high.
- **For Saad, before the real run:** T2.A1 and the Paper 2 scripts load the whole C07 file. For 240,000 images T2.A1 would need
  about 56 GB of memory (projection from invented files of 1,000 and 3,000 images; not measured at full size). The C07 table alone
  needs about 17 GB (projected on Kaggle). main3.pdf, section 3.1, plans for 32 GB. The file will have one row group per shard,
  so it can be read in parts.
- **For Saad, blocks nothing; to be decided before the split hash is frozen (KVS, 2026-12-27):** ImaGenome's `images_to_avoid.csv`
  lists images of 1,000 patients that its authors want kept out of training and validation. Of ImaGenome, main3.pdf section 5.2
  and T1.A2 put only the gold patients (500) into test. Source: the dataset page, https://physionet.org/content/chest-imagenome/1.0.0/
- **For Saad, to be decided before the first real run; blocks nothing now (KVS, 2026-12-27):** scripts that call `start_run` without
  `runs_dir` write the record of a real run to `runs/registry.csv`, for example `scripts/t1a1_build_manifest.py`,
  `scripts/t1a2_build_split.py` and `scripts/t2a1_acquisition.py`. main3.pdf section 3.4 wants a row there for every run, but git
  tracks the file and the repository is public. T2.B1 writes its real and NIH records to `data/interim/t2b1/runs/`.

## T2.B2 (RAD-DINO zone features, C08)

- **Minimum visible share, TO VALIDATE; T2.B3 must settle it (KVS, 2026-12-29).** The centre crop can cut a zone. Its feature is then made from the part
  that is left, and `FeatureStore` gives no warning. T2.B2 will store the visible share of every zone in a side table and print how many zones lie below
  several shares, by zone name. T2.B3 chooses the minimum from these numbers.
- **After the real run, `src/cxr/shared/features.py` and the locked versions stay as they are until the test films are added at G-P4 (KVS, 2026-12-29).**
  Meant are transformers, torch, Pillow, numpy and safetensors in `uv.lock`, and the RLE decoder in `src/cxr/shared/zones.py`. Otherwise all shards have to
  be made again, and the frozen scorer would no longer match its features. T6.B2 (second encoder) has to respect this. It also concerns Saad, because
  `uv.lock` is shared.
- **For T4.B3, to be settled together with D-T2B1-4 (KVS, 2026-12-29); it changes no code now.** main3.pdf plans T4.B3 before G-P4, but T4.B3 needs features of
  benchmark films that are test patients. T2.B2 adds all test films at once, at G-P4. The same question for the zones is in section T2.B1.
- [ ] **MIMIC test images in the pretraining of RAD-DINO (V9): open, for KVS, Saad and the mentor (KVS, 2026-12-29).** The model card lists 368,960 MIMIC-CXR
  images. Of about 48,000 frontal test images, at least about 83% were therefore probably seen in pretraining (estimate; the real split does not exist yet).
  V9 in main2.pdf names only the external test images. main3.pdf, card T2.B2, does say that RAD-DINO was pretrained on MIMIC and that this is disclosed
  (V9), but nowhere that our own test images are among them.
  - What it means: our MIMIC results may look better than on unseen images. This concerns both papers. The pretraining itself used images only, no labels.
  - Labels did play a part in one place: the model card says that this checkpoint was chosen by linear probing on validation sets of the paper's evaluation
    datasets. The paper (arXiv 2401.10815, section 2.1.1) names VinDr-CXR, CANDID-PTX and RSNA-Pneumonia. VinDr-CXR is our external test (T4.B3), and
    its test set is the pre-specified primary test set of E1.2 (main2.pdf, section 5.4). Which of its images were used for the choice is NOT VERIFIED.
  - The second encoder of T6.B2 does not solve the MIMIC point: it has to exclude CheXpert and VinDr, not MIMIC.
  - To decide: how both papers disclose this, and whether an extra check is needed. Exact overlap: only on the approved machine, with `training_images.csv`,
    which never goes to Kaggle or into git.
  - When: before the pre-registration is frozen (G-P4). Blocks nothing now.
  - Draft: `docs/t2b2_note_pretraining.md`.
