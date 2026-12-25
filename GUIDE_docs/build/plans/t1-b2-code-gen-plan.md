# T1.B2 Code Generation Plan: Validation of N1 and the Finding List

Status: APPROVED by KVS on 25 Dec 2026. Unit 1 approved with the fixes in section 2a; Unit 2 (steps 2.1 to 2.9) approved on the same day.
Requirements R1 to R19 and guardrails G1 to G11 are in `../../discover/requirements/requirements.md`. Files and the zone-level rule are in `../../discover/plans/execution-plan.md`. The scoring rules are in `DECISIONS.md`, D-T1B2-2.

**How each step works:** write the tests and see them fail, write the code, run only the tests named in the step, then tick the box. After two failed fixes I stop and look for the cause again. If a step needs a decision that is not written down, I stop and ask.

All AGENT steps run on [LOCAL PC], on branch `t1-b2-n1-val`, with invented data only. Tests write only to temporary folders.

## 1. The parts

| File | Main functions | What they do |
|---|---|---|
| `src/cxr/shared/n1_gold.py` | `load_map(path)` | Reads and checks the mapping |
| | `repo_id(raw, kind, source)` | Raw patient or study id into a repository id |
| | `read_gold(spec)` | Allowed columns of a gold file, the list of annotated studies, and what the mapping missed |
| | `study_states(entries, studies)` | One gold state per annotated study and finding, and whether the case is set aside |
| | `zone_states(entries, studies)` | One gold state per valid zone, or "not scored" (plan, section 3) |
| `src/cxr/shared/n1_validation.py` | `label_gold_studies(...)` | N1's rows for the gold studies, and the mentions lost per finding |
| | `count_tables(gold, n1, patients)` | For each patient: how often each gold state meets each N1 state |
| | `scores(tables)` | Precision, recall, F1, macro-F1, NEG read as UNM, UNM read as NEG |
| | `intervals(tables, ...)` | The same for the 2,000 resamples of patients, then the 95% interval |
| | `disagreements(...)`, `propose(...)` | The list of at most 50, and "keep", "remove" or "not enough gold" |
| `scripts/t1b2_n1_validation.py` | `main(config)` | Lock, modes, rounds, outputs, run record |

`n1_gold.py` knows nothing about N1. So `check` cannot show N1's labels by accident.

**Worked example** (used as a test in step 2.1, so you can check it by hand). Ten studies, one finding:

| | N1: POS | N1: NEG | N1: UNM |
|---|---|---|---|
| Gold POS (3) | 2 | 0 | 1 |
| Gold NEG (4) | 0 | 3 | 1 |
| Gold UNM (3) | 0 | 1 | 2 |

F1 is 4/5 = 0.800 for POS, 6/8 = 0.750 for NEG and 4/7 = 0.571 for UNM. The macro-F1 is their mean, 0.707. One of four gold NEG is read as UNM (0.250), and one of three gold UNM is read as NEG (0.333).

## 2. Unit 1: reading the gold sets, and `check`

- [x] **1.1 Mapping and run configs** (R1, G7, G9, G10, G11)
  - Tests: a comment on every entry; ASCII only; an unknown key fails; the exact zones of ImaGenome equal `imagenome_regions` in `zones.yaml`; every number of D-T1B2-2 is in the config with its value; a real config refuses the test double; a report text column in the mapping is refused.
  - Code: `n1_gold_map.yaml`, `n1_validation.yaml`, `n1_validation_synthetic.yaml`, `load_map`. Undocumented column names stay empty.
- [x] **1.2 Ids** (R7, G5)
  - Tests: `p` and `s`, spaces, `.0`, a wrong length, letters, an id that already has a prefix; the error text holds no id.
  - Code: `repo_id`, using `normalise_subject`.
- [x] **1.3 Invented gold data** (used by all later steps)
  - Tests: the tables pass the C02 and C05 contracts; every gold patient is in test with the flag; the gold labels equal the parts the generator chose; some patients have several studies; the sentences file has second studies; the same seed gives the same files.
  - Code: `tests/synthetic_n1_gold.py`, using `random_reports`. It also writes a copy of the real mapping with invented paths and column names, so the tests use the real value lists.
- [x] **1.4 Reading a gold file** (R2, R4, R5, G4)
  - Tests: a missing and an empty column name; an unknown state stops; an unknown section, finding and place is counted; the section from the sentences file; an entry that matches no sentence or two stops; `absent`; a study found only in the sentences file is not in the list; the text columns are never loaded.
  - Code: `read_gold`.
- [x] **1.5 Gold states at study level** (R3, R5, G6, and the rules for resolved findings, lung opacity and marked entries)
  - Tests: every value; several entries in one study; a study with only unrelated entries; "resolved" alone, and with another positive entry; lung opacity alone, and with each finding of the list; no missing entry ever becomes NEG.
  - Code: `study_states`.
- [x] **1.6 Gold states at zone level** (R14)
  - Tests: the seven examples of the plan; UNC for an area together with NEG; an unknown place with each state; the heart; a zone that is not valid for the finding.
  - Code: `zone_states`.
- [x] **1.7 The script and `check`** (R6, R19, G1 to G5, G7, G9)
  - Tests: without `include_test` or without the variable no gold file is opened; a gold patient outside test, or without the flag, stops the run and only the count is shown; N1 and report files are never touched in `check`; the counts equal the invented data; column names go to the local file, not to the screen; every output is searched for invented text and ids; a changed code file without its note stops, and with a note it continues; a changed rule stops; the tracked registry stays unchanged.
  - Code: first part of `scripts/t1b2_n1_validation.py`; the lines in `.gitignore`.
- [x] **1.8 Close Unit 1**
  - Run the new tests with the fixed seeds and with new ones, then the full suite in parallel parts, and ruff. Change one mapping entry in a temporary copy and show that a test fails. **Stop.**
- [x] **1.9 KVS [LOCAL PC]:** review `n1_gold_map.yaml` and the output of `check` on invented data, then approve Unit 2.

## 2a. Fixes from KVS's review of Unit 1 (25 Dec 2026)

- [x] **F1** Zone level leaves out the cases that are set aside (resolved, lung opacity), as in the execution plan, section 3.
- [x] **F2** In mark columns, "0", "false" and "no" mean not marked. Nowhere else: "no" is a state in ImaGenome.
- [x] **F3** `n1_gold_map.yaml`: "bibasal" wherever "bibasilar" is.
- [x] **F4** `check` also writes to the local file how often each other-finding name occurs at each place.
- [x] **F5** (in Unit 2) `n1_validation.py` and `scripts/t1b1_labels.py` count as code, and the split hash is fixed within a round.
- [x] **F6** (in Unit 2) The guide says: before `score`, KVS reviews every unknown section and finding name, because those entries read as UNM and count against N1.

## 3. Unit 2: scoring, and `score`

- [x] **2.1 Scores** (R9, R13, R15)
  - Tests: the worked example above; gold UNC left out of the bar and reported; UNC predicted by N1 in each gold set; a state that N1 never gives; swapped NEG and UNM score lower; the overall value with one finding left out.
  - Code: `count_tables`, `scores`.
- [x] **2.2 Intervals** (R12)
  - Tests: equal to a slow direct calculation on a small example; when the studies of a patient share the same error, the interval is wider than for the same studies from different patients; same seed, same result; a resample without a state.
  - Code: `intervals`, using `cluster_weights`.
- [x] **2.3 Rules and enough gold** (R10, R11)
  - Tests: each rule with both scores worked out by hand; the note at lung opacity; 29, 30 and 31 studies, counted after setting aside.
  - Code: the bar, the scores without each rule, "not enough gold".
- [x] **2.4 N1 on the gold studies** (R6, R8, R15)
  - Tests: every row has source `text`; other reports are never opened; one study per reason for "no readable report"; "Small effusion in the right upper lung." is lost and counted; the counts per finding add up to N1's own counter.
  - Code: `label_gold_studies`, using the existing functions of N1.
- [x] **2.5 Zone level** (R14)
  - Tests: zones that are not scored never count; the precision split by `zone_inferred`, worked out by hand; no recall or F1 in the split.
  - Code: the zone tables, with the functions of 2.1 and 2.2.
- [x] **2.6 Disagreements and proposal** (R17, R18)
  - Tests: more than 50 planted; the order and the ties; 25 for each gold set and the fill-up; no text; "remove" if one gold set with enough gold is below the bar; "not enough gold" if none has enough; exactly 0.80 stays.
  - Code: `disagreements`, `propose`.
- [x] **2.7 `score`** (R16, R19, G4, G8, G9, G11)
  - Tests: all 8 findings for both gold sets; hashes, round, backend and the text-only statement; each row of the table "What may change"; `rules_signed: false` stops before any file is opened; a second `score` stops; a planted crash shows no score, on the screen or in the run record; no text or id outside the local files; `zones.yaml` unchanged; a planted weak finding is proposed for removal.
  - Code: second part of the script.
- [x] **2.8 Guide for the real run**
  - Code: `docs/t1b2_real_run.md`: what must be ready, how to set and remove `CXR_UNLOCK_TEST`, both modes, what may be sent back to me, what must not be committed, and the empty form for the error notes.
- [x] **2.9 Close Unit 2**
  - Run the new tests with new seeds, the full suite in parallel parts, and ruff. Measure time and memory on 2,000 invented studies. Show the results from the temporary folder and every success criterion with its evidence. **Stop.**
- [x] **2.10 KVS [LOCAL PC]:** review the results on invented data, and say whether the synthetic tables should go to `reports/tables/`. Approved 26 Dec 2026; the tables are not copied.

## 4. Finish

- [x] **3.1** Update `KNOWN_ISSUES.md`, `GUIDE_state.md` and the audit. Run the key check on the staged files. Commit only when KVS asks. Never push.
- [x] **F7** (26 Dec 2026) `src/cxr/stats/resampling.py` is the seventh watched code file.
- [x] **F8** (26 Dec 2026) D-T1B2-2 approved: a finding with too little gold in both sets is proposed as "keep, not validated"; messages and guide no longer wait for Saad's signature.
- [ ] **3.2 KVS [APPROVED MACHINE], later:** the real run, with `docs/t1b2_real_run.md`.

## 5. Commands

```powershell
# "python" is the project's Python: .\.venv\Scripts\python.exe on KVS's PC
$env:PYTHONPATH="src"; $env:MPLBACKEND="Agg"
python -m pytest tests/unit/test_n1_gold.py                        # Unit 1
python -m pytest tests/unit/test_n1_validation.py                  # Unit 2
python -m pytest tests/integration/test_t1b2_n1_validation.py      # check, the lock and the refusals
python -m pytest tests/integration/test_t1b2_n1_score.py           # score
$env:N1_TEST_SEEDS="7 8 9"                                         # adds new seeds; remove it afterwards
python -m ruff check src tests scripts
```

The full suite runs in separate parts, at most two at a time, because the last run left only 411 MB of free memory with three.

## 6. Open risks

1. **ImaGenome columns are not documented.** If the real file has another structure, for example one row for each region, the reading step may need a code change. I would treat this as a bug fix before the first score, but KVS and Saad decide.
2. **Names in the mapping are a first list.** The first real `check` will probably miss many Lunguage names and places. KVS adds them and runs `check` again.
3. **The error rate of the gold sets is not measured here.** The results only say how well N1 agrees with them.
