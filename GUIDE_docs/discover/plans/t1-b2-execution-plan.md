# T1.B2 Execution Plan: Validation of N1 and the Finding List

Status: APPROVED by KVS on 25 Dec 2026, with four changes (zone rule, sections, code fixes, tests in temporary folders). R1 to R19 and G1 to G11 are in `../requirements/requirements.md`. The scoring rules are in `DECISIONS.md`, D-T1B2-2.
The T1.B1 version of this file is kept as `t1-b1-execution-plan.md`.

There are two units. In both, the tests are written first. Unit 2 starts only after KVS has seen the results of Unit 1.

## 1. Unit 1: reading the gold sets, and `check`

After this unit, `check` works from start to end on invented data. N1 is not used yet.

| # | File | Content |
|---|---|---|
| 1 | `configs/shared/n1_gold_map.yaml` (new) | The mapping (R1): for each gold set the file path, separator, column names, states, sections, finding names and places. One comment per entry, all NOT VERIFIED. Place names from lobes are TO VALIDATE, because a lobe is not the same as a third of the lung height |
| 2 | `configs/shared/n1_validation.yaml` (new) | The real run: `mode: check`, `include_test: false`, `rules_signed: false`, `round: 1`, inputs, outputs, N1 settings with `backend: patterns`, and every number of D-T1B2-2 |
| 3 | `configs/shared/n1_validation_synthetic.yaml` (new) | The same for invented data |
| 4 | `tests/synthetic_n1_gold.py` (new) | Makes invented gold files, reports, C02 and C05. It uses the random reports of `tests/synthetic_n1.py`. The gold labels come from the parts the generator chose, never from N1. Includes patients with several studies, and second studies that are only in the sentences file |
| 5 | `tests/unit/test_n1_gold.py` (new) | Tests of the mapping, the ids and the gold states |
| 6 | `src/cxr/shared/n1_gold.py` (new) | Reads a gold file through the mapping, turns raw ids into repository ids, and gives the gold state per study, finding and zone. Also decides which cases are set aside |
| 7 | `tests/integration/test_t1b2_n1_validation.py` (new, first part) | The lock, `check`, and the refusals |
| 8 | `scripts/t1b2_n1_validation.py` (new, first part) | The steps below |
| 9 | `.gitignore` (three lines added) | The two real result files, with a comment |

Steps of `check`:
1. Read the config. Refuse forbidden combinations (G7, G9, G11) before opening any file.
2. Pass the test lock (G1). Only then read C02 and C05.
3. Open the gold files, only the allowed columns (G4). Stop if a column is missing.
4. Turn the ids into repository ids. Stop unless every gold patient is in test with `held_out_benchmark=True` (G3).
5. Apply the mapping. Count what it misses, what is set aside, and which studies have no report file.
6. Print counts only. Write the missed names to a local file in `data/interim/t1b2/round_1/`.
7. Store the hashes of the rules, the code and the mapping there, for the comparison with later runs (section 2).

`check` opens no report. It looks only whether the report file exists.

**Column names.** The documentation gives them for Lunguage, but not for the ImaGenome gold attributes file. These stay empty in the mapping, and the script stops while a needed one is empty. It then writes the column names it finds to the local file, not to the screen, because a file without a header would show a data row.

**Sections in ImaGenome.** If the attributes file has no section column, the section comes from the gold sentences file, joined by study and sentence id. Only the columns for this join and the section are loaded, and this file never adds a study. Every entry must match exactly one sentence, otherwise `check` stops and shows how many do not. Only if the two files cannot be joined does KVS write `absent`. Then all entries count, and the results say so.

**Done when:** the new tests pass, `check` runs on invented data, no N1 function is called, and ruff is clean.

## 2. Unit 2: scoring, and `score`

| # | File | Content |
|---|---|---|
| 1 | `tests/unit/test_n1_validation.py` (new) | Scores worked out by hand; every rule of D-T1B2-2 |
| 2 | `src/cxr/shared/n1_validation.py` (new) | Tables of gold against N1, scores, intervals, list of disagreements, proposal for F |
| 3 | `tests/integration/test_t1b2_n1_validation.py` (second part) | `score` from start to end, safety, planted errors |
| 4 | `scripts/t1b2_n1_validation.py` (second part) | The steps below |
| 5 | `docs/t1b2_real_run.md` (new) | For KVS: what must be ready, how to set and remove `CXR_UNLOCK_TEST`, both modes, what must not be committed, and an empty form for the error notes |

Steps of `score`:
1. Steps 1 to 5 of `check`. Stop unless the rules, the code and the mapping are the ones checked last.
2. Read the reports of gold studies one at a time and label them with N1, without an ImaGenome table. Count studies without a readable report by reason.
3. Count the mentions lost in zones that are not valid, per finding (R15).
4. Compare at study level and at zone level, then compute the scores and intervals.
5. Last step: write everything, then print the summary. Before this step nothing about a score is shown.

Real results: `reports/tables/n1_validation.csv` and `n1_validation_info.json` (ignored by git). In `data/interim/t1b2/round_1/`: the list of disagreements, the text for `DECISIONS.md`, and the run records.

What may change within a round:

| Change | Before the first score | After a score |
|---|---|---|
| Mapping | Yes, followed by a new `check` | New decision entry and new round |
| Bug fix in the code that changes no rule | Yes: a dated note in `DECISIONS.md` names the commit, `code_fix_commit` in the config names it too, and a new `check` follows | New decision entry and new round |
| Rule of D-T1B2-2, backend | New decision entry and new round | New decision entry and new round |

The script enforces this. It stops if the code changed and the named commit is missing in `DECISIONS.md` or was used before, if a rule changed, or if the round already has a score. A round above 1 needs the id of its decision entry in the config. The code cannot tell whether a fix changes a rule, so KVS and Saad judge that.

**Done when:** the new tests pass, the full suite and ruff pass, time and memory are measured on 2,000 invented studies, and KVS has seen the results on invented data.

**Synthetic tables.** Tests write only to temporary folders. I show the results from there at the stop. `reports/tables/synthetic_n1_validation.csv` and `synthetic_n1_validation_info.json` are written only when KVS asks, by copying them from the test's temporary folder.

## 3. The zone-level rule (R14), approved by KVS

**At study level** every gold entry of a finding counts, whatever its place.

**At zone level** a gold entry gives its place in one of three ways:

- **Exact zone:** "right lower lung zone" is RLZ.
- **Area:** the right side, the left side or the whole chest. "Right lung" is the right side. An entry without a place covers the whole chest.
- **Unknown place:** the mapping does not know it, or knows it but it has no zone (for example the hilum). The finding could then be in any of its zones.

For each valid zone of the finding:

1. **Clear entries** are an exact zone with any state, and NEG for an area. If there is no effusion in the right lung, there is none in any part of it. The zone gets the strongest clear state.
2. **Unclear entries** are POS or UNC for an area, and an unknown place with any state. If an unclear entry covers the zone and its state is stronger than the clear one, the zone is **not scored** and is counted. So a zone with both a POS and a NEG area entry is never marked NEG.
3. **No entry covers the zone:** UNM.

The heart has one zone, so every entry about it counts for CS. A gold place that is a zone but not valid for the finding (effusion in the right upper zone) changes no zone and is counted. UNC in ImaGenome and the cases set aside are treated as at study level.

| Gold | Zones for effusion (RLZ, RCP, LLZ, LCP) |
|---|---|
| POS at the right costophrenic angle | RCP is POS; the others are UNM |
| POS in the right lung | RLZ and RCP are not scored; LLZ and LCP are UNM |
| POS in the right lung, NEG in the left lung | RLZ and RCP are not scored; LLZ and LCP are NEG |
| POS in the right lung, NEG for the whole chest | RLZ and RCP are not scored; LLZ and LCP are NEG |
| NEG without a place | All four are NEG |
| NEG at an unknown place | None is scored |
| POS in the right lung and at the right costophrenic angle | RCP is POS; RLZ is not scored; the others are UNM |

**What the split by `zone_inferred` can show.** Only precision: of the zones where N1 says POS or NEG, how many are right, separately for places stated in the report and places N1 inferred. Recall and F1 cannot be split. A zone that N1 missed is UNM, and UNM rows always have `zone_inferred=False`, so every miss would land in one group. They are shown without the split.

**Limit:** zones that are not scored are often the vague ones. The table therefore shows how many zones were scored. For Lunguage this may be few, because many entries may give only a side.

## 4. How the scores are computed

- **Intervals:** for each patient, one small table counts how often gold state and N1 state meet. Resampling patients then means adding up these tables with weights, so the 2,000 resamples are fast and need little memory. The weights come from the existing `cluster_weights` in `src/cxr/stats/resampling.py`. All findings of a gold set share the same resamples, so the overall macro-F1 has a correct interval too. The alternative, copying the rows 2,000 times, is slower and not more exact.
- **F1** is 2TP / (2TP + FP + FN). If a resample has no case of a state, it gives no value there. The number of usable resamples is shown.
- **Reuse:** `study_clauses`, `label_clauses`, `label_study` and `assign_zone` from `reports_n1.py`; the function that opens a report from `scripts/t1b1_labels.py`; `normalise_subject`; `check_benchmarks_in_test`; `guard_test` and `read_table`. None of these files is changed.

## 5. Tests for each requirement

G = `test_n1_gold.py`, V = `test_n1_validation.py`, I = `test_t1b2_n1_validation.py`.

| Requirement | Test | File |
|---|---|---|
| R1 Mapping | A comment on every entry; other column names read after changing only the config | G |
| R2 Nothing dropped | Missing column; empty column name; unknown state; unknown section, name and place | G, I |
| R3 States | Every value; several entries in one study | G |
| R4 Sections | A finding only in a history row stays UNM and is counted; the section from the sentences file; an entry with no or two matching sentences stops; `absent` | G, I |
| R5 Annotated studies | Only unrelated entries; a study outside the gold file; a study found only in the sentences file; that file is not opened if the attributes file has sections, and otherwise only its needed columns are loaded | G, I |
| R6 No report | One study for each reason | I |
| R7 Ids | `p` and `s`, spaces, `.0`, wrong ids; no id in the error | G |
| R8 Text only | Every row has source `text`; other reports are never opened | I |
| R9 Scores | Worked out by hand, with UNC rows; swapped NEG and UNM score lower | V, I |
| R10 Rules | One example for each rule, with both scores by hand; the note at lung opacity | V |
| R11 Enough gold | 29, 30 and 31 studies | V |
| R12 Intervals | Patients with several studies; equal to a slow direct calculation; same seed, same result | V |
| R13 Overall | By hand, with one finding left out | V |
| R14 Zone level | The seven examples in section 3, the heart, a zone that is not valid, and the split | G, V |
| R15 Lost mentions | "Small effusion in the right upper lung."; the sum equals N1's own counter | V |
| R16 Results | 8 findings for both gold sets; hashes; the text-only statement | I |
| R17 Disagreements | More than 50 planted; the order; the fill-up from the other set; no text | V, I |
| R18 Proposal | A planted weak finding is proposed for removal; `zones.yaml` unchanged | V, I |
| R19 Modes | N1 is never called in `check`; each row of the table "What may change"; a planted crash shows no score | I |
| G1, G2, G3 Lock and split | Without `include_test`, without the variable, a patient outside test, a patient without the flag: no gold file and no report is opened (first two), or the run stops | I |
| G4, G5 Text and ids | Every output, log, error and run record is searched for the invented text and ids. Only the local files may hold ids | I |
| G6 UNM | Never NEG in the mapping or the tables | G, V |
| G7 to G11 | One refusal test each; the real result files are in `.gitignore`; the tracked registry and `reports/tables/` are unchanged after the tests | I |

The random tests use three fixed seeds and accept new ones through `N1_TEST_SEEDS`, as in T1.B1. Each round is run with new seeds, which I report. A mapping with one wrong entry must make a test fail.

## 6. What I will not do

- Change `reports_n1.py`, `zones.yaml`, `contracts/`, `io.py`, `runs.py`, `config.py`, `scripts/t1b1_labels.py`, older tests or Saad's files.
- Add wording rules, or tune N1 on anything found here.
- Use images, or map image ids through C01. If the ImaGenome file has no study id, `check` stops and I ask first.
- Open the lock outside a test, or write rows to `runs/registry.csv`.
- Remove a finding from F. The script only proposes it.
