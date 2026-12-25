# T1.B1 Requirements: Four-State Report Reader N1

Status: APPROVED by KVS on 25 Dec 2026, with answer A to Q1 to Q6, assumptions A1 to A17, and the additions D13 to D20 and M1 to M9. KVS changed A14: known sub-headings do not end a section. After the review of Unit 1 (25 Dec 2026) KVS added R31 to R38 and approved the open choices. After the second review (25 Dec 2026) KVS added R39 to R45.
The T0.B1 version of this file is kept as `t0-b1-requirements.md`.

## 1. Goal

Read a chest X-ray report and write, for each finding and zone, one of four states: present (POS), absent (NEG), uncertain (UNC) or not mentioned (UNM). The output is contract C06. Everything is built and tested on invented reports. The run on real reports is done later by KVS.

## 2. Requirements

"TV" means TO VALIDATE in T1.B2: the rule is a reasoned choice, not yet checked against expert labels.

| ID | Requirement | How it is tested |
|---|---|---|
| R1 (D1) | `reports_n1.py` offers `read_report(path)`, `sections(raw)`, `sentences(text)`, `label_sentence(sentence)`, `assign_zone` and `aggregate`. `read_report` returns raw text and replaces bad bytes. `label_sentence` returns `{finding: state}` and takes the backend from config. The default config is found from the module's own location. A sentence id is the position, from 0, in `sentences(sections(raw))`. | One unit test file per function; a file with bad bytes; a call from another working directory |
| R2 (D2) | `zones.yaml` holds the 43 valid (finding, zone) pairs, marked PROVISIONAL (section 3). | The table equals `c1_valid_zones` in `n2.yaml` |
| R3 (D3, Q3, Q4, TV) | Each study whose report was read has one row per valid pair, UNM included. Invalid pairs have no row. A mention whose zones are all invalid is counted and never moved. A study has no rows if its report has no path, is missing, unreadable or empty, or has no usable text (no letters) after section extraction. Each reason is counted. If no report could be read, the run ends as failed. | Exactly 43 rows per read study; "right apical effusion" raises the counter and creates no POS row; one invented study per reason; a run with only unreadable reports has status `failed` |
| R4 (D4, TV) | "Resolved" is NEG. "Possible" is UNC. "The lungs are clear" is UNM for every finding. "Heart size is normal" is NEG for the heart. A heart-size mention without a judgement is UNC. | One test per sentence, plus the card's four named cases |
| R5 (D5) | A negation covers its whole list and stops at a contrast word. | "No focal consolidation, pleural effusion, or pneumothorax" gives three NEG; "No pneumothorax, but small left effusion" gives NEG, then POS |
| R6 (D6, TV) | Zones are set per finding and per clause. Nothing given, side only, or level only: spread over the matching valid zones, `zone_inferred=True`. Side (or "bilateral") with level: `zone_inferred=False`. The heart is always CS with `zone_inferred=False`. | One test per combination; "Small right effusion and left lower lobe atelectasis" keeps its sides apart |
| R7 (D7, TV) | "Retrocardiac" is LLZ, or RLZ if right, with `zone_inferred=True`. It is one config line. | Both cases; the word never counts as a heart mention |
| R8 (D8, TV) | POS beats UNC beats NEG; UNM if there is no mention. `sentence_ids` lists only the sentences behind the winning state. `zone_inferred` is False if one of them names the zone. Unlocalised mentions still spread, and the POS zones they add are counted. | Every pair of states; ids and flag for mixed evidence; the counter on a known example |
| R9 (D9, TV) | ImaGenome rows (`study_id, region, finding, state`) replace text POS or NEG only, never UNC or UNM. If regions share a zone, POS beats NEG. The row gets `source=imagenome` and keeps the text `sentence_ids`. | Invented table covering all four text states, two regions in one zone, and an unmapped region |
| R10 (D10) | Read FINDINGS and IMPRESSION, including combined headers. If neither exists, read the whole report without INDICATION, HISTORY, COMPARISON, TECHNIQUE and EXAMINATION. Join wrapped lines before splitting. Handle decimals, numbered lists, common abbreviations and "___". | One test per case; a finding named only in HISTORY stays UNM |
| R11 (D11, Q1) | Backends are `chexbert`, `patterns` and a test double, chosen in config. A real run refuses the test double. Missing weights raise an error, never a fallback. The run metrics record backend name and version. Conditions map as in section 3. The labeller reads one clause at a time (D-T1B1-1), and `label_sentence` merges the clauses in the R8 order. A sentence with one clause is labelled exactly as a whole sentence. | Missing weights raise; the metrics hold the name; the mapping on a fake model's output; the backend receives a one-clause sentence unchanged and once |
| R12 (D12) | `scripts/t1b1_labels.py` removes test patients with C02 and C05 before opening any report, unless `include_test: true`, which goes through the test lock. After G-P4, C06 is rerun with them (D-T1B1-2). It works in shards, resumes, and merges into one C06 file. It writes the label distribution table (`finding, state, n_rows, n_studies, n_zone_inferred`) and records throughput and failures. | The test patient's file is never opened; `include_test: true` raises while locked; a stopped and resumed run gives the same C06 as a full run |
| R13 (D13) | A negated change is not a negated finding: "No interval change in small right effusion" and "No increase in the right effusion" are POS. "No new consolidation" is NEG (TV). Negation after the finding counts: "Pneumothorax is not seen" and "Effusion is no longer present" are NEG. "Cannot be excluded" and "not excluded" are UNC. | One test per quoted sentence or phrase |
| R14 (D14) | Side and level stay paired. "Right lower lobe and left upper lobe opacities" is RLZ and LUZ only. "Right middle and lower lobe opacity" is RMZ and RLZ. "Bibasilar opacities, right greater than left" is RLZ and LLZ. | The three sentences, with exact zones |
| R15 (D15, Q5, TV) | Shared side (D-T1B1-3). A finding without its own location that follows a located finding in the same clause takes the side only, with `zone_inferred=True`. A finding with its own location never takes another one's. This never applies to the heart or to `pulmonary_oedema`, which then counts as unlocalised. It also works backwards: if the location comes last, the earlier finding takes its side. The two directions are counted separately. | "Left lower lobe atelectasis and effusion" gives effusion in LLZ and LCP; the same sentence with "edema" gives oedema in all its valid zones; "Atelectasis and effusion at the left base" gives atelectasis in LUZ, LMZ and LLZ; both counters |
| R16 (D16) | In a report without FINDINGS and IMPRESSION, an excluded section ends at the next header or blank line. The excluded headers are a config list that also has REASON FOR EXAM, CLINICAL INFORMATION and similar forms. | A paragraph without a header after "COMPARISON: None." is read; one test per listed header |
| R17 (D17) | A study whose subject is not in C05 is never opened, and is counted. | Its file is never opened; the counter |
| R18 (D18) | A fingerprint is stored with the shards: split hash, input table hash, config hash, dataset name and version, backend, and code version. If one differs, the script refuses to resume and names it. | Each of the six is changed in turn |
| R19 (D19) | "Lingula" and "lingular" mean LMZ (TV). A config list holds phrases that are not findings, starting with "mass effect" and vertebral collapse. "Hydropneumothorax" counts as `pleural_effusion` and `pneumothorax`. | One test per word or phrase |
| R20 (D20) | A row changed by ImaGenome has `zone_inferred=False`, because the region names the zone. | The flag before and after the override |
| R21 (Q2) | The `chexbert` loader is our own code. It imports torch and transformers only when chosen, and takes checkpoint, tokenizer and model config from local paths, so nothing is downloaded. It loads with `weights_only=True`, and a missing or unexpected weight name is an error. Its status is **NOT VERIFIED**, also in the run metrics, until the check in section 5, item 2 passes. The real config records the SHA-256 of the original and the converted checkpoint (Q6). | Using `patterns` imports neither library; a tiny invented checkpoint loads; one with code inside, a missing name and an extra name are each refused; no socket is opened |
| R22 (M1) | Header names follow the public MIMIC-CXR section parser (MIT licence, credited in `zones.yaml`). Its code and its table of study ids are not copied. FINDINGS also covers its misspellings and exam titles such as "CHEST, TWO VIEWS", "PA AND LATERAL CHEST" and "PORTABLE CHEST". IMPRESSION also covers CONCLUSION, combined headers and its misspellings. An exam title with no text under it is ignored. WET READ, ADDENDUM, NOTIFICATION, RECOMMENDATIONS and COMMENT are not read, and reports that have them are counted. This extends R10 and R16. | Every listed header; an empty exam title; a finding named only in WET READ stays UNM; the counter |
| R23 (M2) | Layout: lines may start with a space, a line holding only spaces is blank, and Windows and Linux line endings both work. "FINAL REPORT" and "___" in place of names, dates and ages are handled. Sub-headings follow A14. | At least 20 invented reports with this layout; the same report with both line endings gives the same result |
| R24 (M3) | A config list holds location words that do not describe a finding and so never set a zone: "mid SVC", "lower SVC", "right IJ", "right PICC", "right atrium", "upper abdomen", "thoracic spine", "status post right upper lobectomy". | One test per phrase; "Right PICC tip in the lower SVC without pneumothorax" is NEG for pneumothorax, unlocalised |
| R25 (M4) | Requests are not findings: "Recommend CT to exclude nodule" and "to assess for effusion" are UNC (TV). "Previously seen right effusion has resolved" is NEG on the right. | The three quoted phrases |
| R26 (M5) | Each unique clause is labelled once per shard and the result is reused. `label_sentence` keeps a limited cache in memory. Clause text is never written to disk. | Same results with and without the cache; the backend is called once per unique clause; the cache stays within its limit |
| R27 (M6) | Reports are read one at a time, and the shard size comes from config. Time and peak memory are measured on 2,000 invented studies with `patterns`, and the full run is estimated from that. The measurement stops if memory passes 2 GB. | A different shard size gives the same C06; the measurement itself |
| R28 (M7) | `pilot_studies` in the real config runs a seeded sample from the fit split only, into its own folder, never to `labels_n1.parquet`. It prints counts only: reports per section type, "no rows" by reason, states per finding, every counter, reports per second. It lists study ids for KVS to read by hand. | Only fit studies are opened; the same seed gives the same sample; the final path is refused; no report text in the output |
| R29 (M8) | Dataset name and version are in the real config, the fingerprint (R18) and the run record. | A real config without them fails; both appear in the run record |
| R30 (M9) | Real tables and registry rows are not committed until KVS and Saad decide, because the GitHub repository is public. | No automated test. At Finish I list every file to be committed. |
| R31 (F1, TV) | A part without its own finding word takes the finding of the part before it, with its own state and side, and never changes that part. The finding word is added to the clause in memory, so both backends can read it (D-T1B1-1). | "Small right effusion, none on the left" is POS right, NEG left; the test double receives "no effusion on the left." |
| R32 (F2) | "Large", "enlarged", "dilated" or "normal" counts for the heart only if it describes the heart. | "Heart size is unchanged, with a large right effusion" is UNC for the heart |
| R33 (F3) | A normal statement about one lung, or a statement about another structure, does not give its side to a finding. | "Small left effusion with clear right lung" is left only |
| R34 (F4, TV) | A finding directly before "versus", "vs" or "or" is UNC, also if the other option is not one of the 8 findings. | "Right base atelectasis vs infection" is UNC |
| R35 (F5) | Finding names used as headings are sub-headings, and count only if the text behind them speaks about that finding. RIGHT LUNG and LEFT LUNG are sub-headings that give the side to every sentence under them. This is the only exception to "a heading never sets a zone". After an unlisted heading, a known sub-heading continues the section. | "PNEUMOTHORAX: None." is NEG; "PNEUMOTHORAX: The lungs are clear." is UNM; one report with four headings |
| R36 (F6) | A FINDINGS or IMPRESSION header without text counts as absent. If neither has text, R16 applies. | Empty headers in three combinations |
| R37 (F7, TV) | "Interval clearing of" a finding is UNC. "Partial clearing" and "is clearing" are POS. "If any" and "if present" are UNC. "Infiltrate" counts as `lung_opacity`. | One test per phrase |
| R38 (F8) | Mirror test: swapping left and right in the text swaps the zones. Exception: retrocardiac without a side. Added-text test: adding "Right lung clear", "No fracture" or a heart statement changes no other finding. | More than 1,000 invented sentences, as a new sentence and after a comma |
| R39 (G1) | A joined location is one unit. If only link words stand between two places ("right mid and lower lung"), the text is never cut there. Exception: a real new statement behind the join, such as "and left lung is clear", "the left has increased", or a place that belongs to its own finding. | Grid of 4 findings, 12 joined places and 10 endings with exact zones; the six quoted sentences; the exceptions |
| R40 (G2, TV) | Corrects R25: a request about a finding that is already known is POS. Signs of this are "further evaluate", "follow-up of" and "document resolution of". "To exclude", "assess for" and "evaluate for" stay UNC. | The five quoted phrases |
| R41 (G3) | The `chexbert` settings have `device: auto`, `cpu` or `cuda`. `auto` takes the GPU if there is one; `cuda` without a GPU is an error. The device is in the run metrics. Clauses of similar length share a batch, and the results keep the original order. | On CPU with the tiny invented checkpoint; the GPU run is on Kaggle |
| R42 (G4) | A resumed run reads every shard again that has `missing_file` or `unreadable` studies, and prints how many. | Hide reports, run, put them back, resume: C06 equals a full run |
| R43 (G5) | The real config names MIMIC-CXR version 2.1.0, as in main3.pdf section 5.1. KVS confirms it at download. | The value in `n1.yaml` |
| R44 (G6, TV) | "Worse", "more", "greater" or "most severe" at a place compares places and does not limit a finding without its own location: it keeps all valid zones with `zone_inferred=True`. A zone named with side and level gets `zone_inferred=False`. "Mostly in" still limits. | The six quoted sentences |
| R45 (G7, TV) | A finding heading followed only by a "no change" word is UNC ("PNEUMOTHORAX: Stable."). With anything else, and in normal sentences, nothing changes. `patterns` only: CheXbert reads the heading itself. | The five quoted phrases |
| R46 (H1, TV) | Corrects R44: with a verb between the finding and the comparison, the place limits the finding ("Opacity is worse in the left lower lobe" is LLZ). Exceptions that keep all valid zones: `pulmonary_oedema`, and a finding with "diffuse", "widespread" or "multifocal" in front of it. The comparison rule never applies to `pneumothorax` or `nodule_mass`. | The 13 sentences of H1 and the six of G6 |
| R47 (H2) | In "finding 1 + at/in/of/on/over + place + linking words + finding 2", the place belongs to finding 1, and finding 2 shares only the side. A comma with a new side in front of finding 2 starts a new statement. | The eight sentences of H2; the grid of 375 sentences; 23 comma sentences |
| R48 (H3, TV) | Adds to R40: "evaluation of" and "evaluate" are about a known finding if "the", "this" or "known" stands in front of the finding, without a word of doubt and without "for". | The seven sentences of H3 |
| R49 | Changes R21: the CheXbert check does not run on Kaggle or Colab without Stanford's written permission (licence, clause 5). It is PENDING. | The note at the top of `docs/t1b1_kaggle_checks.md` |
| R50 | Random invented reports and two-statement sentences with labels that come from the generator. Three fixed seeds, more through `N1_TEST_SEEDS`. | `tests/unit/test_reports_n1_generated.py`, under 60 seconds; it fails without the word "infiltrate" |

**Outputs**

| | Synthetic run | Real run |
|---|---|---|
| C06 | `data/interim/t1b1_synthetic/` | `data/processed/labels/labels_n1.parquet` |
| Distribution table | `reports/tables/synthetic_t1b1_label_distribution.csv` | `reports/tables/t1b1_label_distribution.csv` |
| Backend | `patterns` | `chexbert` |
| Split hash | From the synthetic split | From the real C05 |

**Tests across several requirements**
- All 100 T0.B1 reports against `categories.csv`: finding, state and side. "opacity" means `lung_opacity`. Side is not checked for UNM reports, because the text names no side.
- Invented studies in `tests/synthetic_n1.py`, with linked C02 and C05 tables, file names without ":", headers, wrapped lines, all zone words and one test patient.
- Saad's `make_reader` with reader `n1` on the real module, without editing `n2.yaml`. Its sentence ids must match C06.

## 3. Mappings (for `zones.yaml`, each with a comment)

**Valid pairs (PROVISIONAL, 43)**

| Finding | Zones |
|---|---|
| pleural_effusion | RLZ, RCP, LLZ, LCP |
| pneumothorax | all eight lung zones |
| consolidation, atelectasis, lung_opacity, pulmonary_oedema, nodule_mass | RUZ, RMZ, RLZ, LUZ, LMZ, LLZ |
| enlarged_cardiac_silhouette | CS |

**Zone words.** They start from the lists in Saad's N5. The readers differ on "retrocardiac" (R7) and on "lingula", which N5 does not have (R19).

| Meaning | Words |
|---|---|
| Upper | upper, apical, apex, apices |
| Middle | mid, middle, perihilar; lingula and lingular also mean left |
| Lower | lower, base, bases, basal, basilar; bibasilar and bibasal also mean both sides |
| Costophrenic | costophrenic, cp angle |
| Side | right, left; bilateral, bilaterally and both mean both sides |

**ImaGenome regions.** Names come from Table 4 of the public PhysioNet page, which lists 29.

| Region | Zone |
|---|---|
| right / left upper lung zone, right / left apical zone | RUZ / LUZ |
| right / left mid lung zone | RMZ / LMZ |
| right / left lower lung zone | RLZ / LLZ |
| right / left costophrenic angle | RCP / LCP |
| cardiac silhouette | CS |
| the other 18, including "right lung" and "left lung" | not used, counted |

Whole-lung regions are left out because they would mark every zone of a lung as if it had been named.

**CheXbert conditions.** Names and codes come from its public README and `constants.py`: blank is UNM, positive is POS, negative is NEG, uncertain is UNC.

| Condition | Finding |
|---|---|
| Pleural Effusion, Consolidation, Atelectasis, Lung Opacity, Pneumothorax | the same finding |
| Edema | pulmonary_oedema |
| Lung Lesion | nodule_mass |
| Cardiomegaly | enlarged_cardiac_silhouette |
| Pneumonia | not used: a diagnosis, not one of the 8 findings. Counted when no lung finding is named with it. |
| No Finding | not used: it would turn silence into NEG |
| Enlarged Cardiomediastinum, Pleural Other, Fracture, Support Devices | not used: not in the finding list |

## 4. Guardrails

| Must never happen | How the code prevents it | Test |
|---|---|---|
| UNM written as NEG | An assertion before every C06 write: a row without a supporting mention must be UNM | A bug injected on purpose makes it fail; all 100 reports are checked |
| Report text in any output | C06 keeps ids only; error messages name the study and the error type, not the text | Fixture sentences are searched for in C06, tables, logs, errors and run records |
| Report text sent out | No networking imports in the module or the script; `chexbert` reads local files only | Import check; the full run passes with sockets blocked |
| Synthetic labels in Saad's input path | The config states `synthetic` or `real`. A synthetic run refuses any path under `data/processed/`. A real run refuses `syn:` and `fx:` ids. | Both refusals |
| Test patients read | R12, R17 | R12, R17 |
| Old and new shards mixed | R18 | R18 |
| Hidden settings | Word lists, mappings and paths live only in config; unknown keys are errors | A config with an unknown key fails |
| Config unreadable on Windows | Config files are ASCII only, because `load_config` uses the system encoding | Every new config file is read as ASCII |

Every run calls `set_seed` and writes a run record. `contracts/`, `io.py`, `runs.py`, `config.py`, Saad's files, the 100 reports and existing fixtures are not edited.

## 5. Developer-only (to be verified by KVS)

1. Read CheXbert's `LICENSE.pdf` and get the weights. I could not read the licence text. The README offers a separate commercial licence.
2. Verify the `chexbert` backend on Kaggle, on invented text only: our loader and CheXbert's original code must give identical labels. The text includes the wording cases of R4 and R5, to show where CheXbert differs from our rules. If safe loading refuses the original checkpoint, convert it there first, and only there (Q6). I prepare the steps for Finish.
3. Confirm the real ImaGenome format and its finding names. The public page confirms opacity, atelectasis, pneumothorax and consolidation, but not the names for the other four.
4. On the approved machine, after the real C02 and split hash exist: first the pilot (R28), then the full run. Record throughput, failures and peak memory. The merge holds about 8 million rows without test patients, and 9.8 million with them. It can be tried on Kaggle first, with invented rows.
5. Check the real C06: the UNM and NEG counts, and that no output contains report text.
6. Decide with Saad whether real tables and registry rows may be committed (R30).

## 6. Assumptions

A1 to A13 are approved.

- **A1.** Without other instructions, `label_sentence` uses the real-run config, so it raises an error until the weights exist. Synthetic runs and tests switch config with one extra public function, `configure(path)`. *Reason: forgetting to switch gives an error, not wrong labels.*
- **A2.** The script's default config is the synthetic one, as in the first task message.
- **A3.** In D7, "if the sentence says right" is read as "if the clause says right". Otherwise "Retrocardiac opacity and small right effusion" would put the opacity on the right, against D6.
- **A4.** "Bilateral" without a level counts as side only, so `zone_inferred=True`.
- **A5.** UNM rows have `zone_inferred=False`, `source=text` and no sentence ids.
- **A6.** "Heart size is normal. Cardiac silhouette is unchanged." becomes UNC, because D8 lets UNC beat NEG. I follow the rule and count how often it removes a NEG, so that T1.B2 can decide whether a mention without a judgement should override a clear NEG.
- **A7.** The wording rules in R4 and R5 are guaranteed for `patterns` only. CheXbert may answer differently, and its answers are not corrected.
- **A8.** `patterns` is our own code in the style of NegBio. The NegBio package is not installed. Its finding terms start from `finding_terms` in Saad's `n2.yaml`.
- **A9.** A consolidation does not also set `lung_opacity`. Each finding needs its own mention.
- **A10.** The distribution table always has 32 rows (8 findings by 4 states), zeros included. A study is counted once in each state it has.

- **A11.** In R16, a blank line directly after a bare header does not end the section. Otherwise "HISTORY:", a blank line and "Pneumothorax." would be read as a finding.
- **A12.** In R18, the code version is a hash of `reports_n1.py` and `t1b1_labels.py`, because the git version shows any uncommitted change only as "-dirty". The input table hash covers C02 and the ImaGenome table. The report files themselves are not hashed.
- **A13.** "No new or worsening consolidation" is NEG, like "No new consolidation" (TV).

- **A14.** Known sub-headings inside FINDINGS or IMPRESSION, such as LUNGS, PLEURA, HEART and BONES, do not end the section. Their text is read and the heading word is kept with it. The list is in `zones.yaml`. A heading alone is not a finding, and it never sets a zone: "PLEURA: Normal." is UNM for effusion, and "HEART: Normal." is NEG for the heart. Any other upper-case header that is in no list ends the section before it. Its text is read only in a report without FINDINGS and IMPRESSION. These headers are counted, so the pilot shows whether the list is too short. Finding names and RIGHT LUNG or LEFT LUNG follow R35. Excluded names are checked before exam titles, so "INDICATION FOR CHEST RADIOGRAPH" is not read.
- **A15.** The public parser files the misspelling "NDICATION" under IMPRESSION. That looks like a mistake for INDICATION, so we do not read it.
- **A16.** The real config starts with `pilot_studies: 200`, so the first real run is always a pilot. KVS sets it to 0 for the full run. The study ids go to a file in the pilot folder, `data/interim/t1b1_pilot/`, and never to the screen, the run record or git.
- **A17.** CheXbert can report a finding that our word list does not see, for example effusion from "blunting of the left costophrenic angle". The finding then takes the clause's location if there is exactly one. Otherwise it counts as unlocalised. Each case is counted (TV).

## 7. Not in this task

Validation against gold labels, metrics, the macro-F1 bar, changes to the finding list, zones from masks, N2 itself, model training, any download, and any run on real data.

## 8. Departures from main3.pdf (for Saad's review at G-P1)

KVS relayed Saad's approvals on 25 Dec 2026. The entries are in `DECISIONS.md`.

| Departure | Decision | Saad |
|---|---|---|
| The card says "CheXbert run locally per sentence". We label each clause (R11). | D-T1B1-1 | Approved |
| The card says to run on all MIMIC reports. Test patients are left out until G-P4 (R12). T1.B2 needs gold patients who are in the test split; how is still open. | D-T1B1-2 | Approved |
| The card sends an unlocalised mention to all valid zones. R15 sends some of them to one side only. | D-T1B1-3 | Approved, except the backward direction, which Saad has not seen |
| CheXpert's phrase list puts "airspace disease" under lung opacity; we keep it as consolidation, as in `n2.yaml`, so patterns and CheXbert may disagree (TV). "Infiltrate" is `lung_opacity` here but is missing in N2's `finding_terms`. | None yet | Not seen yet |
| The card names only FINDINGS and IMPRESSION. We also read CONCLUSION and the text under exam titles (R22). | None yet | Not seen yet |
