# T1.B1 Execution Plan: Four-State Report Reader N1

Status: APPROVED by KVS on 25 Dec 2026, with the MIMIC changes M1 to M9 added below. R1 to R30 are in `../requirements/requirements.md`.
The T0.B1 version of this file is kept as `t0-b1-execution-plan.md`.

In both units the tests are written first. Unit 2 starts only after KVS has seen Unit 1's results.

## 1. Unit 1: the reader

Files, in order:

| # | File | Content |
|---|---|---|
| 1 | `configs/shared/zones.yaml` (new) | Valid pairs, zone words, finding words, wording rules, request phrases, phrases that are not findings, location words that set no zone, section headers, ImaGenome region map, CheXbert condition map. One comment per mapping. |
| 2 | `configs/shared/n1.yaml` and `n1_synthetic.yaml` (new) | Only the `settings` block for now: backend, path to `zones.yaml`, local CheXbert paths. **Moved here from Unit 2**, because `label_sentence` reads its backend from the run config. |
| 3 | `tests/synthetic_n1.py` (new, first part) | At least 20 invented reports in the MIMIC layout. **Starts here instead of Unit 2**, because the section tests need them. |
| 4 | `tests/unit/test_reports_n1.py` (new) | Reader, wording, zone, aggregation and ImaGenome tests |
| 5 | `tests/unit/test_reports_n1_chexbert.py` (new) | Loader tests with a tiny invented checkpoint and a stand-in for transformers |
| 6 | `src/cxr/shared/reports_n1.py` (new) | See below |

Build order inside `reports_n1.py`:
1. Settings and `configure(path)`.
2. `read_report`, `sections`, `sentences`.
3. Clause splitting, the `patterns` backend, `label_sentence` with its cache.
4. `assign_zone`: remove location words that set no zone, pair side and level, then share the side in both directions.
5. `aggregate`, the ImaGenome override, the counters, and the check that UNM is never written as NEG.
6. The `chexbert` loader.

Clauses are labelled in batches by one internal function. `label_sentence` uses the same function, so the script and Saad's N2 get the same states.

**Done when:** both test files pass, all 100 T0.B1 reports match `categories.csv`, and ruff is clean.

## 2. Unit 2: the script and the safety tests

Files, in order:

| # | File | Content |
|---|---|---|
| 1 | `tests/synthetic_n1.py` (extended) | Linked C02 and C05 tables and an ImaGenome table for the invented reports. It includes one test patient, one patient missing from C05, and one study per reason for "no rows". Can also write its files to a folder for the synthetic run. |
| 2 | `tests/integration/test_t1b1_labels.py` (new) | Script, resume, safety and N2 tests |
| 3 | `configs/shared/n1.yaml` and `n1_synthetic.yaml` (extended) | Run type (real or synthetic), inputs, outputs, shard size, `include_test: false`. Real only: dataset name and version, `pilot_studies`, checkpoint SHA-256 values |
| 4 | `scripts/t1b1_labels.py` (new) | See below |
| 5 | `docs/t1b1_kaggle_checks.md` (new, at Finish) | Steps for the CheXbert check and for the optional merge test with about 8 million invented rows |

Steps of the script:
1. Check the output paths against the run type.
2. Remove test patients and subjects missing from C05. In a pilot, take the seeded sample from the fit split.
3. Compare the fingerprint with existing shards.
4. Work shard by shard: read one report at a time, label each unique clause once, write the shard. It gets its final name only when it is complete.
5. Merge the shards, check the result and write C06. A pilot writes to its own folder.
6. Write the distribution table, the counts and the run record.

After the tests, I measure time and peak memory on 2,000 invented studies and estimate the full run. A small helper outside the repository watches the memory and stops my own process above 2 GB, so no new package is needed.

**Done when:** the new tests pass, one synthetic run has written C06 and the distribution table, the measurement is reported, the full suite still passes, and ruff is clean.

The synthetic run changes two tracked places: a new file in `reports/tables/`, and a new row in `runs/registry.csv`. I will show both before any commit.

## 3. Tests for each requirement

U = `test_reports_n1.py`, C = `test_reports_n1_chexbert.py`, I = `test_t1b1_labels.py`.

| Requirement | Test | File |
|---|---|---|
| R1 Functions | Each function; bad bytes; call from another folder; ids count from 0 | U |
| R2 Valid pairs | Equal to `c1_valid_zones` in `n2.yaml` | U |
| R3 Rows | 43 rows per read study; invalid zone counted; each "no rows" reason; nothing readable means `failed` | U, I |
| R4 States | Each quoted sentence; the card's four cases; the 100 reports | U |
| R5 Negated lists | The two quoted sentences | U |
| R6 Zones | Each side and level combination; no mixed sides | U |
| R7 Retrocardiac | Default and right; not a heart mention | U |
| R8 Aggregation | Every pair of states; ids; flag; both counters (added POS zones, lost heart NEG) | U |
| R9, R20 ImaGenome | Override by text state; two regions in one zone; unmapped region; the flag | U, I |
| R10 Sections | Combined headers, wrapped lines, decimals, lists, abbreviations, "___" | U |
| R11 Backends | Missing weights raise; a CheXbert finding without a word of ours (A17); one-clause sentence passed on unchanged; condition map; backend in the metrics; real run refuses the test double | U, C, I |
| R12 Script | Test patient's file never opened; locked `include_test`; stop and resume gives the same C06; table has 32 rows | I |
| R13 Negation scope | Each quoted sentence | U |
| R14 Paired zones | The three sentences, exact zones | U |
| R15 Shared side | Effusion, oedema and heart cases; both directions; both counters | U |
| R16 No main sections | Text after "COMPARISON: None."; each listed header; bare header (A11) | U |
| R17 Unknown subject | File never opened; counted | I |
| R18 Fingerprint | Each of the six parts changed in turn; the message names it | I |
| R19 Words | Lingula, "mass effect", vertebral collapse, hydropneumothorax | U |
| R21 Loader | Nothing imported for `patterns`; code in a checkpoint refused; missing and extra weight names refused; no socket opened | C |
| R22 Headers | Every listed header; empty exam title; WET READ and the other four not read; the counter; sub-headings and unlisted headers, counted (A14); "NDICATION" (A15) | U |
| R23 Layout | The 20 or more invented reports; leading spaces; both line endings; "FINAL REPORT"; "___" | U |
| R24 Words that set no zone | Each phrase; the PICC sentence | U |
| R25 Requests | The three quoted phrases | U |
| R26 Speed | Same results with and without the cache; one backend call per unique clause; cache limit | U, I |
| R27 Memory | Same C06 with another shard size; the measurement | I, by hand |
| R28 Pilot | Only fit studies opened; same seed, same sample; final path refused; ids only in the pilot folder; no text printed | I |
| R29 Provenance | Missing name or version fails; both in the run record and fingerprint | I |
| R30 Public repository | No automated test; the list of files to commit at Finish | Finish |

Guardrail tests:

| Guardrail | Test | File |
|---|---|---|
| UNM never written as NEG | A bug injected on purpose is caught | U, I |
| No report text in any output | Fixture sentences are searched for in C06, shards, tables, logs, errors and run records | I |
| Nothing sent out | The whole script runs with sockets blocked | I |
| Run types kept apart | Synthetic run refuses `data/processed/`; real run refuses `syn:` and `fx:` ids | I |
| Config | Unknown key fails; files are ASCII | U |
| N2 fits | Saad's `make_reader` with reader `n1`; its sentence ids equal those in C06 | I |

While building I run only the new test files. The full suite takes about 12 minutes on this PC, so I run it once at the end of each unit, in parallel parts.

## 4. What stays untouched

- `contracts/`, `io.py`, `runs.py`, `config.py`, `utils.py`.
- Everything in `src/cxr/paper1/` and `src/cxr/paper2/`, all existing scripts, and all existing configs including `n2.yaml` and `configs/reproduce/`.
- The 100 T0.B1 reports, all existing fixtures and all existing tests.
- `pyproject.toml`, `uv.lock`, `environment.yml`.

`DECISIONS.md` and `KNOWN_ISSUES.md` change only at Finish, after KVS has approved the wording.

## 5. What KVS does by hand

| When | Where | Step |
|---|---|---|
| Any time | [LOCAL PC] | Read CheXbert's licence and check that it allows this use, including a private upload to Kaggle |
| After Unit 1 | [LOCAL PC] | Review the word lists and mappings in `zones.yaml` |
| After Unit 2 | [LOCAL PC] | Open the synthetic C06 and the distribution table |
| After Finish | [KAGGLE] | CheXbert check, on invented text only (below) |
| After Finish | [KAGGLE] | Optional: merge test with about 8 million invented rows |
| Later | [APPROVED MACHINE] | The pilot, after the real C02, the real split hash and the CheXbert check. Read the listed reports by hand. |
| After the pilot | [APPROVED MACHINE] | Set `pilot_studies` to 0 and start the full run |

**CheXbert check.** I will write the exact steps at Finish in `docs/t1b1_kaggle_checks.md`. In outline:
1. Build a separate Python 3.7 or 3.8 environment for CheXbert's original code. Its torch 1.4.0 has no Linux package for newer Python versions.
2. Convert the checkpoint if safe loading refuses it. Record the SHA-256 of the original and the converted file (Q6).
3. Label the same invented sentences with both programs.
4. Compare. Every label must be identical. If any differs, the status stays NOT VERIFIED.

## 6. Risks

- **The checkpoint may differ from what its public code suggests.** The loader is built from that code and tested with an invented file. Only the Kaggle check can confirm it.
- **CheXbert may be slow without a GPU.** Saad's N2 calls `label_sentence` for one clause at a time, so it gains nothing from batches. The real speed is unknown until it is measured.
- **The merge may need more memory than a small PC has.** C06 goes through `write_table`, which takes the whole table at once. The optional Kaggle test shows the real need.
- **The rules marked TV may be wrong.** T1.B2 measures them. The counters show how often each one matters.

## 7. At Finish

1. Show KVS every file to be committed. No real table, real registry row or pilot file may be among them (R30).
2. Add the approved entries to `DECISIONS.md` and `KNOWN_ISSUES.md`, and update the "in progress" line in `CLAUDE.md`.
3. Write the notes for Saad: the backward direction of R15, the extra headers of R22, the missing config of the t1b1 step in `configs/reproduce/paper2.yaml`, the negation window in `stable_n2.py`, and "retrocardiac" and "lingula" in N5.

## 8. Not in this plan

Everything in section 7 of `requirements.md`, and user stories, which the task card does not ask for.
