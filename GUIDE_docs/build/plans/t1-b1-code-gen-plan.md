# T1.B1 Code Generation Plan: Four-State Report Reader N1

Status: APPROVED by KVS on 25 Dec 2026, with the change to A14. Unit 1 is being built; Unit 2 needs a new approval.
Requirements R1 to R30 and assumptions A1 to A17 are in `../../discover/requirements/requirements.md`. The file list is in `../../discover/plans/execution-plan.md`.

**How each step works:** write the tests and see them fail, write the code, run only the tests named in the step, then tick the box. After two failed fixes I stop and look for the cause again. If a step needs a decision that is not in the requirements, I stop and ask.

AGENT steps run on [LOCAL PC], on branch `t1-b1-n1`, with invented text only.

## 1. Functions

Public, in `src/cxr/shared/reports_n1.py`:

| Function | Input | Output |
|---|---|---|
| `configure(path)` | Run config, or nothing for the real one | Loads settings and clears the cache |
| `read_report(path)` | File path | Raw text |
| `sections(raw)` | Raw text | Text to read, wrapped lines joined |
| `sentences(text)` | Output of `sections` | List of sentences; the position is the sentence id |
| `label_sentence(sentence)` | Sentence or clause | `{finding: state}` for all 8 findings, UNM included |
| `assign_zone(clause, findings)` | Clause and the findings in it | For each finding: zones, `zone_inferred`, and the rule used |
| `aggregate(study_id, mentions, imagenome)` | All mentions of one study, optional region rows | 43 C06 rows and the counters |

The script uses two more: one reads a whole study with the functions above, and one labels many clauses at once. `label_sentence` calls the second one with its own clauses.

In `scripts/t1b1_labels.py`: `main(config)`, as in `scripts/t2a1_acquisition.py`.

## 2. Unit 1: the reader

- [x] **1.1 Settings and word lists** (R2, R11, A1; guardrail "Config")
  - Tests: 43 pairs equal `n2.yaml`; an unknown key fails; files are ASCII; every mapping has a comment; the default config is found from another folder.
  - Code: `zones.yaml`; the `settings` block of `n1.yaml` and `n1_synthetic.yaml`; `configure`.
- [x] **1.2 Invented MIMIC-layout reports** (R23)
  - Tests: at least 20 reports; each listed layout feature occurs in at least one of them.
  - Code: first part of `tests/synthetic_n1.py`. The layout comes from the public parser. All text is invented.
- [x] **1.3 Reading and sections** (R1, R10, R16, R22, R23, A11, A14, A15)
  - Tests: bad bytes; every listed header; combined headers; empty exam title; the five sections that are not read; text after "COMPARISON: None."; bare header; every sub-heading; unlisted header, counted; both line endings.
  - Code: `read_report`, `sections`.
- [x] **1.4 Sentences** (R1, R10)
  - Tests: decimals, numbered lists, abbreviations, "___", wrapped lines; ids count from 0.
  - Code: `sentences`.
- [x] **1.5 Clauses and wording** (R4, R5, R13, R19, R25, A8, A9, A13)
  - Tests: every quoted sentence in these requirements, and the card's four cases.
  - Code: clause splitting and the `patterns` backend.
- [x] **1.6 `label_sentence`, backend choice and cache** (R1, R11, R26, A1, A7)
  - Tests: a one-clause sentence reaches the backend unchanged and once; clauses merge as POS, UNC, NEG; missing weights raise; same results with and without the cache; the cache limit.
  - Code: `label_sentence`, the backend switch, the test double, the cache.
- [x] **1.7 Zones** (R6, R7, R14, R15, R19, R24, A3, A4, A17)
  - Tests: every side and level combination; the quoted sentences with exact zones; each location word that sets no zone; both directions of the shared side; a finding without a word of ours.
  - Code: `assign_zone`.
- [x] **1.8 Aggregation and ImaGenome** (R3, R8, R9, R20, A5, A6; guardrail "UNM never written as NEG")
  - Tests: every pair of states; sentence ids; the flag; each counter; override by text state; unmapped region; 43 rows; the UNM check fails on a bug injected on purpose.
  - Code: `aggregate` and the check.
- [x] **1.9 The 100 T0.B1 reports** (R1 to R8)
  - Test: finding, state and side for all 100 against `categories.csv`.
  - Code: none planned. If a report fails, I fix the rule, never the report.
- [x] **1.10 CheXbert loader** (R11, R21)
  - Tests: `patterns` imports neither torch nor transformers; a tiny invented checkpoint loads; code inside, a missing name, an extra name and the old file format are each refused; the condition map on a fake output; no socket opened; status NOT VERIFIED.
  - Code: the loader. I write it from the weight names and steps seen in CheXbert's public code, without copying it. transformers is replaced by a stand-in, because it is not installed here.
- [x] **1.11 Close Unit 1**
  - Run both new test files, ruff, and the full suite in parallel parts. Show the real output and every word list. **Stop.**
- [x] **1.12 KVS [LOCAL PC]:** review `zones.yaml` and the results, then approve Unit 2.

## 3. Unit 2: the script and the safety tests

- [x] **2.1 Linked invented studies** (R3, R9, R12, R17)
  - Tests: the tables pass the C02 and C05 contracts; no ":" in file names; one test patient, one patient missing from C05, one study per reason for "no rows".
  - Code: second part of `tests/synthetic_n1.py`.
- [x] **2.2 Config and gatekeeping** (R11, R12, R17, R29, A2; guardrail "Run types kept apart")
  - Tests: a synthetic run refuses `data/processed/`; a real run refuses `syn:` and `fx:` ids and the test double; a real config without dataset name or version fails; locked `include_test` raises; files of the test patient and the unknown patient are never opened.
  - Code: full run configs, the config model, the study filter.
- [x] **2.3 Reading loop** (R3, R26, R27)
  - Tests: each "no rows" reason is counted; nothing readable gives status `failed`; one backend call per unique clause and shard.
  - Code: the loop, one report at a time.
- [x] **2.4 Shards, resume, merge** (R12, R18, R27, A12)
  - Tests: stop halfway and resume gives the same C06; another shard size gives the same C06; each of the six fingerprint parts changed in turn is refused by name; a half-written shard is not used.
  - Code: shard writing, fingerprint, merge through `write_table`.
- [x] **2.5 Table and run record** (R12, R29, A10)
  - Tests: 32 rows, zeros included; the totals match C06; backend, status, dataset, counters, speed and failures are in the run record; a crash is recorded as `failed`.
  - Code: the distribution table, `start_run`, `end_run`.
- [x] **2.6 Pilot** (R28, A16)
  - Tests: only fit studies opened; same seed, same sample; the final path is refused; ids only in the pilot folder; counts only on the screen.
  - Code: `pilot_studies`.
- [x] **2.7 Safety tests on the whole script** (guardrails)
  - Tests: every fixture sentence is searched for in C06, shards, tables, logs, errors and run records; the run passes with sockets blocked; the UNM check stops the script on an injected bug.
  - Code: only what these tests show to be missing.
- [x] **2.8 Fit with Saad's N2** (R1, R11)
  - Test: `make_reader` with reader `n1` on the real module, without editing `n2.yaml`; its sentence ids equal those in C06.
  - Code: none planned.
- [x] **2.9 Synthetic run** (R12)
  - Run the script once with `n1_synthetic.yaml`. Show the distribution table, the counts and the new row in `runs/registry.csv`.
- [x] **2.10 Measurement** (R27)
  - Check free memory first. Run 2,000 invented studies with `patterns`. Report seconds, reports per second and peak memory, and estimate the full run. Stop above 2 GB. The estimate does not cover CheXbert.
- [x] **2.11 Close Unit 2**
  - Run the new tests, ruff, and the full suite in parallel parts. Write the short test report with real output. **Stop.**
- [x] **2.13 Second review: fixes G1 to G7** (R39 to R45; asked for by KVS before 2.12)
  - Tests first: `tests/unit/test_reports_n1_review2.py`, more cases in `test_reports_n1_chexbert.py` and `test_t1b1_labels.py`, and the new sentences in the pool of the F8 tests.
  - Code: `reports_n1.py`, `zones.yaml`, `n1.yaml`, `t1b1_labels.py`. Then the synthetic run, the measurement and the full suite again.
- [x] **2.12 KVS [LOCAL PC]:** open the synthetic C06 and the distribution table, then approve Finish. (Finish was approved on 2026-12-25. Whether KVS opened the files is not recorded.)

## 4. Finish (after KVS approves Unit 2)

- [x] **3.1 AGENT [LOCAL PC]:** write `docs/t1b1_kaggle_checks.md`: the CheXbert check, the conversion with both SHA-256 values, and the optional merge test with about 8 million invented rows (R21, R27).
- [x] **3.2 AGENT [LOCAL PC]:** add the approved entries to `DECISIONS.md` and `KNOWN_ISSUES.md`, update the status line in `CLAUDE.md`, and write the notes for Saad.
- [x] **3.3 AGENT [LOCAL PC]:** list every file to be committed (R30). **Stop.** Commit only after KVS's yes.
- [x] **3.3a Third review: fixes H1 to H3** (R46 to R48; asked for by KVS before the push). Tests first: `tests/unit/test_reports_n1_review3.py`. Then comparison, full suite and synthetic run.
- [x] **3.3b Generated reports with new variations** (R50): generator in `tests/synthetic_n1.py`, tests in `tests/unit/test_reports_n1_generated.py`. No change to `src/`, `scripts/` or `configs/`.
- [ ] **3.4 KVS [LOCAL PC]:** push the branch and open the pull request.
- [ ] **3.5 KVS [APPROVED MACHINE]: PENDING.** CheXbert check, on invented text only (R49). Not on Kaggle or Colab without Stanford's written permission.
- [x] **3.6 Merge test** (R27). Done by KVS's reviewer on Linux: 8,008,320 invented rows, 120 seconds, at most 2.8 GB.
- [ ] **3.7 KVS [APPROVED MACHINE]:** pilot, then read the listed reports by hand (R28).
- [ ] **3.8 KVS [APPROVED MACHINE]:** full run with `pilot_studies: 0`. Real outputs stay out of git (R30).

Steps 3.5 to 3.8 are "to be verified by developer". T1.B1 can be merged before them.
