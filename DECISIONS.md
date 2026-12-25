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
