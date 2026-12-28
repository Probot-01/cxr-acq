# Decisions

One entry per decision that changes a contract, the split, a threshold or the method.
Format: ID, date, decision, reason, who signed off.

## D-P0-1 (2026-12-16) Configuration system
Plain YAML validated with pydantic v2 (`src/cxr/config.py`), not hydra. Reason: fewer moving
parts, unknown keys are rejected, configs are copied verbatim into run records.
Sign-off: Saad, KVS (pending).

## D-P0-2 (2026-12-16) Contracts v1.0
Schemas C01 to C14 written from the implementation plan, Section 4. Additions beyond the plan:
- C07 `zones` has a `mask_rle` column (the plan says masks are stored as RLE).
- C08 is stored as an index table (`dicom_id, zone, shard, row`) plus `.npy` shards; the
  encoder id, checkpoint hash and preprocessing config are required header fields.
- C12 `state` is one of present / absent / uncertain (methodology, Paper 1 output).
- C13 `decision` is one of stable / worse / new / improved / resolved / indeterminate, and
  `reason` is required when the decision is indeterminate.
- C14 run registry columns fixed (see `contracts/C14_run_registry.schema.json`).
- C01-C04 (images, studies, pairs, retakes) are not split-dependent: the split (C05) is built
  from them, so they cannot carry its hash. Tables derived after the split carry the hash.
- Extra rule checks: no pair with prior == current study; UNM rows cite no sentences.
Sign-off: Saad, KVS (pending).

## Split hash
Not set yet (T1.A2).

## D-T0B1-1 (2026-12-18) CheXmask RLE order & C01 view normalization
- **CheXmask RLE order:** Real `ChestX-Ray8.csv` RLE masks are **row-major (`order="C"`)**, not column-major (`order="F"`). Visual inspection in M7 (`reports/figures/devkit_masks.png`) caught 90° transposed masks under `order="F"`; `encode_rle`/`decode_rle` in `src/cxr/shared/zones.py` were updated to `order="C"` and re-verified on `devkit_masks.png` and `zones.parquet` bounding boxes.
- **Malformed RLE:** `decode_rle` pairs starts and lengths with `zip(..., strict=True)`, so an odd-length RLE raises `ValueError` instead of being silently truncated (unit test `test_decode_rle_odd_length_raises_value_error`).
- **C01 `view` normalization:** `_norm_view` in `src/cxr/shared/devkit.py` returns `"UNKNOWN"` (uppercase) to match `contracts/C01_images.schema.json`.
- **Manual M7 visual verification:** KVS inspected `reports/figures/devkit_masks.png` by eye after the `order="C"` fix and confirmed the mask **orientation** is correct (no 90° transpose). This was an orientation check only; anatomical alignment of the masks against the original X-rays was **not** verified.
- **T0.B1 real-data counts:** `115,839` images/studies (`112,120` NIH + `3,719` TAIX-Ray), `34,524` patients, `81,315` pairs, `1,009,080` zone rows, `2,000` NIH & `2,000` TAIX-Ray subset images (`reports/tables/devkit_counts.json`).
Sign-off: KVS (2026-12-19).

## D-T0B1-2 (2026-12-19) NIH pair ordering, TAIX ids, synthetic reports, zones validation
Verified on `Data_Entry_2017_v2020.csv` (112,120 rows, 30,805 patients):
- `Follow-up #` is unique per patient, contiguous 0..n-1 and matches CSV row order for every patient; no duplicate (patient, follow-up) pairs.
- The filename suffix (`00000003_007.png`) equals `Follow-up #` for 88,014 images and differs for 24,106 images across 3,154 patients. Typical pattern: patient 3 has `_001`..`_007` at follow-up 0..6 and `_000` at follow-up 7.
- 4,479 of 81,315 pairs have a prior filename suffix greater than the current one; all 81,315 increase in `Follow-up #`.
- **Decision (KVS): keep ordering by `Follow-up #`.** Chronology is an assumption: NIH metadata has no acquisition dates and NIH's official README could not be read, so the true order is unverified. Pairing logic unchanged.
- **TAIX-Ray ids corrected.** `build_taix_tables` now uses `UID` and `PatientID` (it previously read missing columns and used row numbers). View stays `UNKNOWN` (no view column; C01 allows it), one study per image, no pairs or study dates. Only TAIX outputs were regenerated (`run_devkit(..., taix_only=True)`, `--taix-only`); NIH and CheXmask were not re-run. Before -> after: TAIX images 3,719 -> 3,719; studies 3,719 -> 3,719; subjects 3,719 -> 841; `patients_total` 34,524 -> 31,646; TAIX subset 2,000 images / 2,000 patients -> 2,000 images / 462 whole patients.
- **TAIX limits (verified on `taix_metadata.csv`):** no view column, so view is `UNKNOWN`; each image is its own study (`taix:<UID>`); `StudyDate` exists and is never null but is not populated; no TAIX pairs; shard 1 of 37 only.
- **TAIX scope accepted: shard 1 of 37** (fold 0, 3,719 images). The full dataset is needed later for E2.0b.
- **Synthetic reports:** 100 reports, 25 per state POS/NEG/UNC/UNM, with `categories.csv`. UNM is distinct from NEG (UNM never mentions the finding). "Effusions have resolved." is NEG with `phrase_type=resolved`; C06 is unchanged.
- **`zones.parquet` fully validated** (C07 contract per 50,000-row batch, 1,009,080 rows, 112,120 images x 9 zones, no duplicate keys); file not rewritten.
Sign-off: decisions above given by KVS (2026-12-19); implementation awaiting KVS review.

## D-T1B1-1 (2026-12-25) N1 labels clauses, not whole sentences
- Plan: main3.pdf T1.B1 says CheXbert runs per sentence.
- Change: sentences with several clauses are labelled clause by clause. Single-clause sentences are unchanged.
- Reason: one sentence can give different states for the same finding on different sides.
- Risk: CheXbert may be less accurate on short text. To be measured in T1.B2.
- Addition (2026-12-25): a clause without its own finding word gets the word of the clause before it, for example "none on the left" -> "no effusion on the left". This happens in memory only, and both backends read the completed clause. Asked for by KVS; not yet seen by Saad.
Sign-off: KVS, Saad (approval relayed by KVS, 2026-12-25). To be confirmed in the G-P1 record.

## D-T1B1-2 (2026-12-25) N1 leaves out test patients until G-P4
- Plan: main3.pdf T1.B1 says to run on all MIMIC reports. Its rule 5 says nothing touches test patients before G-P4, except to count them.
- Change: N1 skips test patients and never opens their reports until G-P4. C06 is then rerun with them.
- Reason: rule 5, and the same practice as scripts/t2a1_acquisition.py.
- Effect: C06 has no rows for test patients until the rerun.
- Open: T1.B2 needs gold patients who are in the test split. KVS and Saad still have to agree how, with the mentor if needed.
Sign-off: KVS, Saad (approval relayed by KVS, 2026-12-25). To be confirmed in the G-P1 record.

## D-T1B1-3 (2026-12-25) A finding without its own location shares the side of its list
- Plan: main3.pdf T1.B1 says an unlocalised mention goes to all valid zones.
- Change: in "Left lower lobe atelectasis and effusion", the effusion takes the left side only, with zone_inferred=True.
- Limits: side only, never the level. Never for pulmonary_oedema or the heart. A finding with its own location is not affected.
- Reason: spreading to both sides would add a probably false label on the other side.
- Check: every use is counted, for T1.B2.
- Not yet seen by Saad: the same rule when the location comes last ("Atelectasis and effusion at the left base").
Sign-off: KVS, Saad (approval relayed by KVS, 2026-12-25). To be confirmed in the G-P1 record.

## D-T1B2-1 (2026-12-25) Gold patients' reports may be opened for the validation of N1
- Plan: main3.pdf rule 5 says nothing touches test patients before G-P4, except to count them. Its card T1.B2 needs the gold patients before G-P1, and all of them are in the test split (held_out_benchmark=True). This settles the open point of D-T1B1-2.
- **Approved scope:** gold patients' reports may be opened for the T1.B2 validation only, on the approved machine, with the access logged.
- Reason: N1 can only be measured on reports that experts annotated.
- How: the existing test lock stays as it is. The run needs include_test: true in the config and CXR_UNLOCK_TEST, which only KVS sets, for this run only.
- Not opened: images, features, model scores, and reports of any other test patient.
- Log: the access appears in runs/test_unlock_log.txt on the approved machine. Git ignores this file, so G-P4 and T4.B3 have to inspect it there.
- Risk: ImaGenome gold is also a later test set of both papers. If N1 is changed after its result is seen, a new score on the same patients is too optimistic.
- Additions, approved (2026-12-25):
  1. The gold annotation files of the same patients are opened too, never their report text columns.
  2. KVS reads the reports behind at most 50 disagreements.
  3. "One run" means one run that produces scores. A run that stops before showing any score may be repeated, and every attempt is logged. A further run with scores needs a new entry here.
  4. N1 is not tuned on what KVS reads there without a new decision entry.
Sign-off: KVS; Saad and the mentor (scope and additions, approval relayed by KVS, 2026-12-25). To be confirmed in the G-P1 record.

## D-T1B2-2 (2026-12-25) How N1 is scored and how the finding list is decided - APPROVED
Fixed before anyone sees a real score. The real run produces scores only after KVS has set rules_signed: true on the approved machine.
- **One label per study and finding:** the strongest state over its zones, POS > UNC > NEG > UNM. This follows main3.pdf T1.B1 (POS beats UNC beats NEG, UNM if there is no mention), not the ImaGenome paper, which uses the last annotation. The zone level is always reported beside it, split by zone_inferred. (A1; reason added 2026-12-26)
- **Bar:** macro-F1 on POS, NEG and UNM of at least 0.80 (main2.pdf section 4.2, TO VALIDATE).
- **Uncertain:** studies with gold UNC are left out of the bar and reported separately. A predicted UNC on a gold POS, NEG or UNM counts as wrong. (A2) Exception for ImaGenome, whose gold counts probable findings as present and has no uncertain state: there a predicted UNC counts as POS for the bar, and the strict score is shown beside it. (Q3)
- **Two gold sets:** scored separately, never pooled. A finding must reach the bar in every gold set that has enough examples. (A3)
- **Enough gold:** at least 30 studies for each of POS, NEG and UNM (TO VALIDATE). Otherwise the finding gets "not enough gold" in that gold set and no macro-F1. A finding with not enough gold in both sets stays in F, marked "not validated". KVS confirms this after check and before score. It never passes silently. (A4, Q2; changed 2026-12-26)
- **Resolved findings in Lunguage:** the gold calls them positive, N1 calls them NEG. They are set aside: left out of the bar, counted, and the score without this rule is shown. This applies if the change column says resolved and the study has no other positive entry for the finding. (Q4)
- **Marked entries in Lunguage** (past history, other source, limited assessment): they count for the bar like every other entry. A second score at study level is shown beside it and decides nothing. It leaves out the whole study and finding case if any of its entries is marked, not only the marked entry, because the case could otherwise turn into UNM although the report mentions the finding. (added 2026-12-26)
- **Lung opacity in ImaGenome:** set aside in studies where the gold has it present together with consolidation, atelectasis or oedema (list TO VALIDATE), because the gold may add it to these findings. This rule can only lower the POS precision of lung_opacity on ImaGenome, because true positives are set aside and false positives stay. (Q5)
- **Overall macro-F1 for G-P1 (at least 0.70):** per gold set, the mean over all findings with enough gold, not only those in the proposed F. The gate looks at the lower gold set. (Q1) If one gold set has no finding with enough gold, the other one decides alone. **So G-P1 can be reached on one gold set alone.** The output then names the set that is missing. (added 2026-12-26)
- **Backend:** patterns, unless CheXbert has passed its check on the approved machine first. Never switched silently. (A5)
- **Disagreements to read:** at most 50, 25 per gold set; POS against NEG first, then NEG against UNM, then the rest; within each by the number of wrong zones, then by ids. Order TO VALIDATE. (A6, Q6)
- **Validity:** a result holds only for the backend, reports_n1.py and zones.yaml that were measured. Their hashes are stored with the result. It measures the text-only reader, not the MIMIC labels after T1.B1's ImaGenome override.
- **Zone level:** a gold place is an exact zone, an area (a side or the whole chest; also an entry without a place) or unknown to the mapping. NEG for an area holds for all its zones. POS or UNC for an area, and any state at an unknown place, leave the zones unscored and counted, unless a clear entry gives the same or a stronger state. A zone with a POS or UNC area entry and a NEG area entry is never marked NEG. The split by zone_inferred shows precision only.
- **Sections:** only gold entries from FINDINGS and IMPRESSION count. If the ImaGenome attributes file has no section, it comes from the gold sentences file by sentence id; that file never adds studies.
- **Changes:** runs without scores (mode check) show only counts from the gold side and what the mapping misses. From the first run of a round that starts to read the gold sets, even if it stops there, only the mapping config may change in that round, followed by a new check. One exception: before the first score, a bug fix that changes no rule is allowed in the same round, with a dated note in this file naming the commit, followed by a new check. Each further fix needs its own commit and note. After a score the round is closed: every further run needs a new entry and a new round. Changing a rule of this entry, the seed or the backend always needs a new entry and a new round, also before the first score. (made exact 2026-12-26)
- **Split:** the split hash is fixed within a round in the same way. Another split needs a new entry and a new round, also before the first score. (added 2026-12-26)
- **What the script enforces:** it stops if one of these changed within a round: the numbers and lists under rules in the config, the seed, the backend with its CheXbert settings (device and batch size may change), or the split hash. It also stops if one of seven code files changed without a commit that this file names: reports_n1.py, zones.yaml, n1_gold.py, n1_validation.py, t1b2_n1_validation.py, t1b1_labels.py and resampling.py. A score needs a finished check with the same code and mapping. The script cannot judge whether a fix changes a rule, and it does not ask whether KVS confirmed the "not validated" findings. It does not notice a change in C02, the gold files, the reports or any other code file, so KVS keeps these the same. (added 2026-12-26)
Sign-off: KVS (2026-12-25; additions 2026-12-26). Saad: permission given to KVS, relayed by KVS on 2026-12-26.

## D-T2B1-1 (2026-12-28) Zones leave out test films until G-P4
- C07 holds no rows for test patients. They are only counted, and C07 is made again at G-P4.
- Effect: C07 depends on the split. The file carries the split hash, and our code refuses another one. `read_table` does not check this for C07.
- Reason: main3.pdf, rule 5.
Sign-off: KVS (2026-12-28). Not yet seen by Saad.

## D-T2B1-2 (2026-12-28) The 95% bar is judged on usable zones
- Usable means that both lungs and the heart are not empty, and RCA is at least 0.7. "Has zones", without the RCA, is printed beside it.
- Films that are not usable get exactly one of 13 reasons.
- Reason: main2.pdf, section 4.3, calls zones with a low RCA unavailable.
Sign-off: KVS (2026-12-28). Not yet seen by Saad.

## D-T2B1-3 (2026-12-28) The last step of `zones.parquet` does not use `write_table`
- Every shard is written with `write_table` and checked with `read_table`. The shards are then joined one by one.
- Reason: `write_table` needs the whole table in memory (about 17 GB for 240,000 films, projected on Kaggle).
Sign-off: KVS (2026-12-28). Not yet seen by Saad.

## D-T2B1-4 (2026-12-28) Gold boxes wait for a decision - OPEN
- The gold rows of the IoU table say "not computed, decision pending".
- The decision has to cover opening the boxes and making zones for the gold films. It is needed before G-P2.
- The form of the image ids in the gold file has to be settled too.
- Only silver results may lead to a new zone rule, so that the rule is not tuned on test patients.
Sign-off: Open: KVS, Saad and the mentor, before G-P2.

## D-T2B1-5 (2026-12-28) A mask with another shape gives no rows
- The same shape at another size is resampled to the image size.
- If the width/height ratios differ by more than 0.01 (TO VALIDATE), the film gets no zones and is counted.
Sign-off: KVS (2026-12-28). Not yet seen by Saad.
