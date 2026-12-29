# T2.B1 Execution Plan: Anatomical Zones from CheXmask and Zone Validation

Status: approved by KVS on 27 Dec 2026, with five changes (run records, row positions, NIH outputs, download, commits; worked in below). R1 to R20 are in `GUIDE_docs/discover/requirements/requirements.md` (approved 27 Dec 2026). The T1.B2 version of this file is kept as `t1-b2-execution-plan.md`.

**Size check:** KVS's check shows that height and width in CheXmask's MIMIC file are right as stated. The masks don't have to be rebuilt, so this plan has no section about that.

There are two units. In both, the tests come before the code. Unit 2 starts only after KVS has approved Unit 1.

## 1. How a run works

1. Read the config and refuse forbidden output paths. Compare the SHA-256 of the CheXmask file with the one in the config. Read C01 and C05, keep the frontal films, and leave out and count the test films.
2. Go through the CheXmask file once. For each film that is allowed, keep the id, the height, the width and **the position of its row in the file**. For test films nothing is kept. A row that is cut off stops the run.
3. Find the films that get no rows because of their tables alone: reasons 1 to 6. Print the size check (R6), and stop if more than 5% do not fit.
4. Work through the films in shards of 1,000, sorted by id. For each film: read its row by position, check that the row holds the expected id, check the RLE codes, decode, resample if needed, split into zones, and give the nine rows or a reason.
5. Build `zones.parquet` from the shards. Check that all counts add up. Print the coverage and the reasons.
6. Unit 2 adds the overlay figure and the IoU table. If the config names no images or no boxes, that step is left out and the output says so.

**Two technical choices**

- **Reading by position instead of in chunks** (approved by KVS, 27 Dec 2026).
  - *Why:* with chunks, the shards depend on the order of the file, and a run that continues must read from the start again. By position, a shard holds the same films whatever the order is, and only one row per worker is in memory.
  - *Tried on an invented file of 142 MB:* 500 of 500 rows read by position equal those of pandas (seed 6202). One pass took 0.91 s, which gives about 1.4 minutes for the 13 GB file at this PC's speed.
  - *Rows over several lines:* equal to pandas in 12 of 12 small files: one line, several lines and mixed; Linux and Windows line endings; with and without a line ending after the last row; each file with a duplicate id.
  - *Cut-off rows:* four of five planted cuts are found, in the middle and at the end of the file. pandas reads three of these four without any error.
  - *The fifth cannot be seen in the file:* a cut inside the last number of the last row looks like a normal last row. So the config holds the expected SHA-256 of the file, and the run stops if it differs. The script computes this value anyway for the fingerprint.
- **When are two shapes the same?** Larger width/height ratio divided by the smaller one, minus 1. The result must not exceed the tolerance of 0.01. This way it does not matter which of the two is the mask.

**Run records and outputs**

- `runs/registry.csv` is tracked by git (`git ls-files` lists it), so a real run must not add rows to it. Real and open NIH runs write their records to `data/interim/t2b1/runs/`, through the `runs_dir` argument of `start_run`, as `scripts/t1b2_n1_validation.py` does.
- Synthetic runs started by the tests write to temporary folders only. The synthetic run that I start by hand uses `data/interim/t2b1_synthetic/`, which git ignores.
- Our NIH run writes to `data/processed/t2b1_nih/`. The script refuses to write into `data/processed/devrun_nih/` or over one of its own input files.

## 2. What I reuse

| From | Used as it is | For |
|---|---|---|
| `src/cxr/shared/zones.py` | `decode_rle`, `encode_rle`, `split_lung_zones`, `structures_to_zones`, `_bbox_from_mask`, `ALL_ZONES` | The zone rule exists only here. `make_zones` checks the lung height and then calls `structures_to_zones`. `zone_bbox` calls `_bbox_from_mask` |
| `src/cxr/shared/io.py` | `read_table`, `write_table`, `read_metadata`, `split_hash`, `guard_test`, and the names of the `cxr.*` metadata | All tables, the split hash and the test lock |
| `scripts/t1b1_labels.py` | `open_shards`, `_write_json`, `_file_sha`, `_sha`, `_code`, `_inside`, `INVENTED`, `PROCESSED` | Shard folder, fingerprint check, complete files only |
| `src/cxr/runs.py`, `src/cxr/config.py`, `src/cxr/utils.py` | `start_run`, `end_run`, `load_config`, `set_seed` | Run record, config, seed |

**No second copy of the shard code.** The new script imports these helpers from `scripts/t1b1_labels.py`, as `scripts/t1b2_n1_validation.py` already does. I tried it: the same inputs continue, a changed config is refused, and nothing in that file changes.

Two parts are written new, because the old ones work on reports:
- `fingerprint()` lists the reader backend and the checkpoint. Ours lists the split hash, the C01 and CheXmask files, the config, and the code that decides the rows.
- `run_shards()` reads reports inside its loop. Ours hands films to worker processes.

The number of workers and the settings of the figure and the IoU table are not in our fingerprint, and neither is their code. So a later fix to the figure does not force a new run over all films.

## 3. Unit 1: masks to C07 (R1 to R14)

| # | File | Purpose | Covers |
|---|---|---|---|
| 1 | `tests/synthetic_zones.py` (new) | Makes invented masks, C01, C05 and a CheXmask file with planted problems. Also writes the inputs of the synthetic run (`python -m tests.synthetic_zones <folder>`) | R1 to R14 |
| 2 | `configs/shared/chexmask_zones_synthetic.yaml` (new) | Settings for invented data | R1, R14 |
| 3 | `tests/fixtures/zones/old_rows.json` (new) | Invented masks with the rows that today's `zones.py` gives. Stored before the file changes | R7 |
| 4 | `tests/unit/test_make_zones.py` (new) | Zone rule, tiny lungs, boxes, and old callers | R7, R8 |
| 5 | `src/cxr/shared/zones.py` (changed) | Adds `make_zones` and `zone_bbox`. The CP fraction becomes an optional last argument with today's value, so old callers get the same results. It still imports only numpy | R7, R8 |
| 6 | `tests/unit/test_chexmask.py` (new) | Row positions, cut-off rows, RLE check, RCA, shape, size check, resampling, reasons, mirrored masks | R1, R3 to R6, R9 |
| 7 | `src/cxr/shared/chexmask.py` (new) | Everything between the CheXmask file and the rows of one shard | R1, R3 to R6, R9, R11 |
| 8 | `tests/integration/test_t2b1_zones.py` (new) | The script from start to end: unchanged `runs/registry.csv`, test films, all reasons, resume, workers, `zones.parquet`, split hash, refusals, no ids in the output, T2.A1's descriptors | R2, R6, R8 to R14 |
| 9 | `scripts/t2b1_zones.py` (new) | Steps 1 to 5 of section 1, and the run record | R1, R2, R6, R9 to R14 |
| 10 | `configs/shared/chexmask_zones.yaml` (new) | Settings for the real run: `dicom_id`, prefix `mimic:`, `include_test: false` | R1, R14 |
| 11 | `docs/t2_inputs.md` (one line) | States that boxes in C07 are inclusive | R8 |

**Done when** the new tests and the four existing test files pass, ruff is clean, the synthetic run prints the planted counts, and the tests find every deliberate error. After KVS's approval I commit Unit 1.

## 4. Unit 2: checks, benchmark and guide (R15 to R20)

| # | File | Purpose | Covers |
|---|---|---|---|
| 1 | `tests/synthetic_zones.py` (extended) | Adds invented X-ray images and invented gold and silver boxes | R15 to R17 |
| 2 | `tests/unit/test_zone_checks.py` (new) | IoU worked out by hand, both box conventions, flags, choice of films, comparison of rows | R15 to R17, R19 |
| 3 | `src/cxr/shared/zone_checks.py` (new) | Reads boxes, makes the IoU table and the figure, compares two C07 tables | R15 to R17, R19 |
| 4 | `tests/integration/test_t2b1_checks.py` (new) | Figure and IoU table from start to end, the gold lock, missing images, smoke test of the benchmark, git-ignore and guide | R15 to R20 |
| 5 | `scripts/t2b1_zones.py` (extended) | Step 6 of section 1 | R15, R16 |
| 6 | `scripts/t2b1_open_checks.py` (new) | Two commands: `benchmark`, and `nih` for the comparison with `devrun_nih.py`. Both write a run record | R18, R19 |
| 7 | `configs/devrun/nih_zones.yaml` (new) | Settings for the open NIH check, next to `nih_acquisition.yaml`. Writes to `data/processed/t2b1_nih/` | R19 |
| 8 | `.gitignore` (lines added) | Real outputs in `reports/tables/`. `data/` is ignored already. `runs/registry.csv` is **not**, so our real and NIH runs don't write there | R20 |
| 9 | `docs/t2b1_runs.md` (new) | Guide: Kaggle with the SHA-256 check and the input paths of `devrun_nih.py`, the real run, and what may leave the college machine | R20 |
| 10 | `KNOWN_ISSUES.md` (changed), drafts for `DECISIONS.md` | T2.B1 status, the open notes, and the five drafts. KVS approves the wording at Finish | - |

**Done when** all new tests and the four existing test files pass, ruff is clean, the figure and the table exist for invented data, and the tests find every deliberate error. After KVS's approval I commit Unit 2. Then KVS pushes and starts the Kaggle jobs.

## 5. Test rounds and seeds

Every round runs all new tests again and adds new variations. The seeds are recorded in the tests or in the audit.

| Round | When | New variations | Seeds |
|---|---|---|---|
| 1 | Unit 1, written before the code | Section 2 of the requirements, R1 to R14 | 6101 to 6113, 6120, 6121, 6123 |
| 2 | Unit 1, before I stop | Films wider than tall, masks at half and double size, more films with two problems | 6131 to 6134 |
| 3 | Unit 2, written before the code | Section 2 of the requirements, R15 to R20 | 6114 to 6119, 6122 |
| 4 | Unit 2, before I stop | Boxes partly outside the image, odd image sizes, other shard sizes | 6141 to 6144 |
| 5 | Kaggle, whole suite | More random films than on the PC | 6151 to 6154, through `ZONE_TEST_SEEDS` |
| Later | Changes B1 to B3 (KVS, 27 Dec 2026) | Random films for the faster `make_zones`; the list of films; damaged shards; a figure without films | 6161 to 6168, 6171 to 6174 |
| Later | Four fixes with the approval of Unit 2 (KVS, 28 Dec 2026) | RCA texts with 17 decimals; gold ids of another form; an empty last field in the CheXmask file | 6171, 6172, 6175, 6176, 7412 |
| Later | After every fix | A test that shows the error first, then new seeds | from 6181 |

## 6. All jobs

Times and memory are **estimates**, unless a line says "measured".

| # | Job | Where | Who starts it | Time | Memory |
|---|---|---|---|---|---|
| 1 | **Commit 1:** requirements and this plan | [LOCAL PC] | agent, approved | seconds | - |
| 2 | New test files, one at a time, at most 2 workers | [LOCAL PC] | agent | under 2 min each | under 1 GB |
| 3 | Four existing test files, ruff | [LOCAL PC] | agent | 25 s for the tests (measured) | under 1 GB |
| 4 | Synthetic run on small masks | [LOCAL PC] | agent | under 1 min | under 1 GB |
| 5 | Smoke test, 5 invented films of 3000 x 2500 | [LOCAL PC] | agent | under 30 s | under 1 GB |
| 6 | Deliberate errors in temporary copies, once per unit, 2 at a time | [LOCAL PC] | agent | 1 to 2 min | under 1 GB |
| 7 | **Commit 2:** Unit 1 | [LOCAL PC] | agent, after approval of Unit 1 | seconds | - |
| 8 | **Commit 3:** Unit 2 | [LOCAL PC] | agent, after approval of Unit 2 | seconds | - |
| 9 | Push, once, after commit 3 | [LOCAL PC] | **KVS** | seconds | - |
| 10 | Set up the notebook, download 4.2 GB, compare the SHA-256 | [KAGGLE] | **KVS** | 10 to 20 min | under 2 GB |
| 11 | Whole test suite | [KAGGLE] | **KVS** | 10 to 30 min, a rough guess: no earlier time is recorded | under 4 GB |
| 12 | Benchmark, 60 invented films of 3000 x 2500, with 1, 2 and 4 workers | [KAGGLE] | **KVS** | 5 to 10 min | under 3 GB |
| 13 | `devrun_nih.py`, 2,000 films | [KAGGLE] | **KVS** | 5 to 10 min | under 3 GB |
| 14 | Our script on the same films, comparison, figure | [KAGGLE] | **KVS** | 3 to 6 min | under 3 GB |
| 15 | Look at the NIH overlays | [LOCAL PC] | **KVS** | 10 min | - |
| 16 | Real run: size check | [COLLEGE MACHINE] | **KVS** | 5 to 10 min | under 2 GB |
| 17 | Real run: zones for up to 240,000 films, 8 workers | [COLLEGE MACHINE] | **KVS** | **3 to 12 h**, see below | about 4 GB, and 22 GB of disk |
| 18 | Real run: build `zones.parquet`, figure, silver IoU | [COLLEGE MACHINE] | **KVS** | 30 to 60 min | under 2 GB |
| 19 | Look at the MIMIC overlays | [COLLEGE MACHINE] | **KVS and Saad** | 30 min | - |

The Kaggle results come after commit 3. Writing them into the audit and the state file needs one more commit of documents at Finish. I ask for it then.

**The real run may come close to the 12-hour limit.** On this PC, one film of 3000 x 2500 took 0.9 s today and 1.3 to 1.4 s in stage 1, with other invented masks; your probe gave 0.36 s. With 8 workers and no loss from sharing the work, that is 3 to 12 hours. Job 12 gives the number that counts. If it is above the limit, I propose a faster way with identical rows and wait for approval. The number of cores of the college machine is not known.

**Memory of one worker:** 165 MB for the masks of one film (measured), and about the same again for Python.

**Kaggle limits:** four cores, 30 GB of memory, 12 hours and 20 GB of disk, according to books that quote Kaggle. Kaggle's own page could not be read, so the first cell of the guide prints the real values.

**Files for jobs 13 and 14,** both on Hugging Face and open without a login (checked 27 Dec 2026):
| File | From | Path that `devrun_nih.py` expects |
|---|---|---|
| `images_001.zip` (2.0 GB) | `alkzar90/NIH-Chest-X-ray-dataset`, `data/images/` | `data/raw/nih/images_001.zip`, with a folder `images/` inside (NOT VERIFIED) |
| `Data_Entry_2017_v2020.csv` | the same dataset, `data/` | `data/raw/nih/Data_Entry_2017_v2020.csv` |
| `ChestX-Ray8.csv` (2.2 GB) | `ming0100/chexmask`, `OriginalResolution/` | `data/raw/chexmask_v1/ChestX-Ray8.csv` |

- **`ming0100/chexmask` is a community copy, not an official one.** Before `ChestX-Ray8.csv` is used, the guide compares its SHA-256 with the line in PhysioNet's `SHA256SUMS.txt` (CheXmask 1.0.0). If they differ, the file is deleted and downloaded from PhysioNet.
- *Checked on 27 Dec 2026, without downloading the CSV:* PhysioNet's line and the value that Hugging Face shows are the same (`48766ab0268235d63666bb2bacbd9f642b33fce7c1be40b9e1ecb381605545fa`), and so is the size (2,192,460,565 bytes). PhysioNet serves the file without a login. The comparison on the downloaded file is still needed.
- **Only this one file is downloaded from the CheXmask copy.** It also holds `MIMIC-CXR-JPG.csv`, which must never go to Kaggle.
- `devrun_nih.py` writes `data/processed/devrun_nih/` and `data/interim/nih/images/`, and it overwrites two tracked files: `reports/figures/devrun_nih_overlay.png` and `reports/tables/devrun_nih_counts.json`. On Kaggle that does no harm, because nothing is committed there.

## 7. What I will not do

- No rebuilt masks, no faster zone code (changed by KVS on 27 Dec 2026: a faster `make_zones` with identical rows), no new zone rule, no T2.B2 features, no decision about gold films. No new dependency.
- **These files stay unchanged:**
  - `contracts/`, `src/cxr/shared/io.py`, `src/cxr/runs.py`, `configs/shared/zones.yaml`, `scripts/t0b1_devkit.py`, `scripts/devrun_nih.py`, `scripts/t1b1_labels.py`, `src/cxr/shared/reports_n1.py`
  - `src/cxr/shared/acquisition.py`, everything in `src/cxr/paper2/`, and Saad's other files. The one line in `docs/t2_inputs.md` is the exception named in your task.
  - all existing tests, among them `tests/unit/test_zones.py`
- **Reported, not changed:** `configs/reproduce/paper2.yaml` marks this step `gpu: true` and `status: pending`, but it is CPU work. `configs/reproduce/paper1.yaml` has no zone step.
- I open no real data. I don't push, and I commit only after approval.
- Nothing of ours writes to `runs/` or `data/processed/devrun_nih/`.

## 8. What stays open after both units

T2.B1 is then **not** complete. Still missing: the Kaggle jobs, the MIMIC numbers (criterion A), both developers' look at the overlays (criterion B), and the silver and gold rows of the IoU table (criterion C). The gold rows also need a decision before gate G-P2.
