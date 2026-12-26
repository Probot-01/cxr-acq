# T1.B2 Requirements: Validation of N1 and the Finding List

Status: APPROVED by KVS on 25 Dec 2026, with three additions (in R5, R16 and R19). Changed with the execution plan on the same day: R4, R5, R14, R19, G7 and G9. The T1.B1 version of this file is kept as `t1-b1-requirements.md`.

## 1. Goal

Compare the report reader N1 with two sets of expert annotations (the gold sets), and propose which of the 8 findings stay in the finding list F. Everything is built and tested on invented data. KVS does the real run later on the approved machine.

The scoring rules are written once, in `DECISIONS.md`, entry D-T1B2-2. Access to the gold patients is in D-T1B2-1.

## 2. Requirements

"Counted" means: a number in the results, never an id.

### Reading the gold sets

| ID | Requirement | How it is tested |
|---|---|---|
| R1 | One config file maps both gold sets to C06 findings, states and zones. It holds the file paths (also the ImaGenome gold attributes file), separators, column names and values. Every entry has a comment and is marked NOT VERIFIED. | A comment on every entry; an invented file with other column names is read after changing only the config |
| R2 | Nothing is dropped silently. A missing column, or an unknown value in a state column, stops the run. An unknown section, finding name or region is counted, and these names go with their counts to a local file in `data/interim/`, so KVS can see what the mapping misses. | One test for each case |
| R3 | States: Lunguage positive is POS, negative is NEG, tentative is UNC. ImaGenome yes is POS, no is NEG. The strongest state of a study and finding counts. | Hand-made rows with known results |
| R4 | Only gold entries from FINDINGS and IMPRESSION count; others are counted. ImaGenome's `finalreport` is wider than these two sections, and the results state this limit. If the ImaGenome attributes file has no section column, the section comes from the gold sentences file by sentence id. `absent` is allowed only if the two cannot be joined. | A finding only in a history row stays UNM; the section taken from the sentences file; an entry that matches no sentence or two stops the run |
| R5 | The list of annotated studies is made before any filter. A finding without an entry in an annotated study is UNM. The number of studies is compared with the documented one (500 and 1,473). For ImaGenome the list comes only from the gold attributes file (PhysioNet names it `gold_attributes_relations_500pts_500studies1st.txt`, NOT VERIFIED until download). The gold sentences file also holds second studies, which must never be scored, so it never adds studies. | A study with only unrelated entries is UNM for all 8 findings; a study outside the gold file is not scored; a study found only in the sentences file is not scored |
| R6 | A gold study that is not in C02, or has no readable report, is counted by reason and left out. It is not UNM. | One study per reason |
| R7 | One function turns raw ids into repository ids (`mimic:` prefix). | Ids with and without `p` and `s`, spaces, `.0`, and wrong ids |

### Running N1 and scoring

| ID | Requirement | How it is tested |
|---|---|---|
| R8 | N1 reads the reports of gold studies only, without an ImaGenome table. | Every row has source `text`; other reports are never opened |
| R9 | For each gold set and finding: precision, recall and F1 of each state, macro-F1, and NEG read as UNM and UNM read as NEG. Rows with gold UNC are reported separately. | Equal to values worked out by hand; swapping NEG and UNM in the gold lowers the scores |
| R10 | The rules of D-T1B2-2 for UNC in ImaGenome, resolved findings and lung opacity are applied. The score without each rule is shown beside it, and lung opacity gets the note from Q5. Lunguage entries marked past history, other source or limitation also get a second score without them. | One small example for each rule, with both scores worked out by hand |
| R11 | "Not enough gold" below 30 studies in a state, counted after setting aside. The number of patients is shown too. | 29, 30 and 31 studies |
| R12 | Every score has a 95% interval from 2,000 resamples of patients, not studies. | Patients with several studies; same seed, same result; more seeds in each round |
| R13 | The overall macro-F1 for gate G-P1 follows Q1. | Worked out by hand, with one finding left out |
| R14 | Zone level is reported beside the study level, split by `zone_inferred`, and never decides the bar. Gold regions without a zone, and places the mapping does not know, are counted and never make N1 wrong. The exact rule is in the execution plan, section 3. | The examples in that section |
| R15 | N1 is scored as in C06. Mentions lost because the zone is not valid are counted per finding. | "Small effusion in the right upper lung." is scored as UNM and counted once |

### Results

| ID | Requirement | How it is tested |
|---|---|---|
| R16 | Metrics table with all 8 findings for both gold sets. It names the round, the backend, the split hash, and the hashes of `reports_n1.py`, `zones.yaml` and the mapping. The results state that they measure the text-only reader, not the MIMIC labels after T1.B1's ImaGenome override. | Integration test on invented data; the statement is in the results |
| R17 | List of at most 50 disagreements (25 per gold set, order A6): ids, finding, zones, gold state, N1 state, sentence ids. Only in `data/interim/`. | More than 50 planted; the order; the fill-up; no report text |
| R18 | Text for a `DECISIONS.md` entry: each finding is "keep", "remove" or "not enough gold". The script never changes F. | A planted weak finding is proposed for removal; `zones.yaml` is unchanged |
| R19 | Two modes. `check` reads and maps everything, prints counts and shows no score. `score` writes the results in its last step. The real config starts with `check`. `check` shows only counts from the gold side and what the mapping misses, never N1's labels or a comparison with the gold. After a `check` run only the mapping config may change, with one exception: before the first score, a bug fix that changes no rule, with a dated note in `DECISIONS.md` naming the commit, and a new `check`. Changing a rule of D-T1B2-2 needs a new decision entry. | N1 is never called in `check`; `score` stops unless rules, code and mapping are the ones checked last; a code change without its note stops; a crash before the last step shows no score |

`check` is there because the gold columns are unknown until the files exist. It lets KVS correct the mapping before any score is seen, and D-T1B2-1 allows runs without scores to be repeated.

## 3. Guardrails: what must never happen

| ID | Must never happen | How code prevents it, with a test for each |
|---|---|---|
| G1 | Test data is read while the lock is on | The lock in `io.py` is checked before any gold file or report is opened. The run needs `include_test: true` and `CXR_UNLOCK_TEST`. C02 is always read with `split_df` |
| G2 | Rows of test patients slip through C06 | C06 has no patient column, so the script finds the patient through C02 and checks the split itself. N1's labels of gold patients are never written as a C06 table |
| G3 | A gold patient is outside the test split | The run stops unless all are in test with `held_out_benchmark=True` |
| G4 | Report text is loaded from a gold file, or appears in any output | Only the columns named in the config are loaded, and report text columns (in Lunguage `sent`, `report`, `section_report`) are refused. Short annotated words, such as a finding, a place or "resolved", are used in memory. Every output is searched for the invented text |
| G5 | Patient or study ids in messages, logs or run records | Counts only. The message of `check_benchmarks_in_test` holds ids, so it is replaced by its count |
| G6 | UNM becomes NEG | Checked in the mapping and in N1's rows |
| G7 | Real and invented data mix | A real run refuses invented ids. A synthetic run writes only `synthetic_` names and never under `data/processed/`. Tests write only to temporary folders; synthetic tables go to `reports/tables/` only when KVS asks |
| G8 | Real results are committed by accident | The real result files are listed in `.gitignore`. A real run writes its run record and registry row under `data/interim/`, not to the tracked `runs/registry.csv`. Both last until KVS approves a commit |
| G9 | A second real scoring by accident | `score` stops if real results for that round exist. After a score, every change needs a new decision entry and a new round, also a bug fix. Every attempt that passes the lock is logged |
| G10 | The backend is switched silently | The backend comes only from the config. If it cannot be used, the run stops |
| G11 | Real scores are seen before Saad signs D-T1B2-2 | The real config has `rules_signed: false`. Until KVS changes it, `score` stops before opening any file |

## 4. Assumptions

Tell me if one is wrong.

1. Disagreements follow the rules of the bar. Cases that are set aside, or have gold UNC, are counted but not listed.
2. A study that is in both gold sets is scored in each of them.
3. F1 is 0 if the gold has a state and N1 never finds it. Precision is left empty if N1 never gives that state.
4. If the number of annotated studies differs from the documented one, the run reports it and goes on.
5. The error notes are written by KVS after reading the disagreements. The script gives the list; I prepare an empty template without ids.

## 5. Only KVS can verify

- The real scores, and the names and values in the mapping config.
- The signed decision on F, before any model is trained.
- The preconditions: D-T1B2-2 signed by Saad, real C02 and C05, frozen split hash, data access, approved machine.

## 6. Not in this task

Changes to `reports_n1.py`, `zones.yaml`, `contracts/`, `io.py`, `runs.py`, `config.py` or Saad's files; new wording rules; the CheXbert check; the valid (finding, zone) pairs; T2.B3; joining the split and signing its hash.
