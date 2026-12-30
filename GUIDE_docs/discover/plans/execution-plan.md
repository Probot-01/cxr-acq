# T2.B2 Execution Plan: RAD-DINO Zone Features

Status: approved by KVS on 2026-12-29, with P1 to P4 and seven points, and changed with five additions at the approval of stage 5 (all worked in below). R1 to R21 are in `GUIDE_docs/discover/requirements/requirements.md`. The steps with all tests are in
`GUIDE_docs/build/plans/t2-b2-code-gen-plan.md`. The T2.B1
version of this file is kept as `t2-b1-execution-plan.md`.

There are two units. In both, the tests come before the code. Unit 2 starts only after KVS has approved Unit 1.

## 1. How a run works

1. Read the config and refuse forbidden output paths. Read C01 and C05. Read the ids in C07 in parts and check them (R10).
2. Check that the image files exist, and stop above the limit (R11). Then check the SHA-256 of all three encoder files, before any worker starts (R1). Only then start the workers and load the encoder from its local folder (R2, R4).
3. Go through the films in shards, sorted by id. Worker processes read the images and turn the masks into weights. The main process runs the model, one batch at a time,
   and pools the zones.
4. Write each shard under a temporary name, then rename it, then write its note. After each shard, compare all image reasons with the limit.
5. Write the index, the side table and `header.json`. Check that the counts add up. Print the numbers of R11 and R12.
6. Write the run record with the feature-cache hash.

## 2. Where the code lives

| File | What it holds | Part of "version of our code" |
|---|---|---|
| `src/cxr/shared/features.py` | everything that changes a number in C08: reader, geometry, weights, blank image, batches, `embed_batch`, `zone_pool`, loading the encoder, deterministic mode | yes |
| `src/cxr/shared/zones.py` | only the function `decode_rle` counts. The rest of the file may change | this function only |
| `src/cxr/shared/feature_files.py` | everything around it: C07 in parts, shards, notes, resuming, header, hashes, side table | no |
| `scripts/t2b2_features.py`, `scripts/t2b2_checks.py` | config, order of the steps, messages | no |

**P1 to P4, approved by KVS on 2026-12-29:**

- **P1. A guarded boundary.** `features.py` may import only `decode_rle` from our own code. A test reads its imports and fails if another one is added. Otherwise a helper in
  another file could change features without changing the code version. No module of this task in `src/` imports from `scripts/` or `tests/`; the same test checks this. The second module, `feature_files.py`, is new; card T2.B2 names only `features.py` and the script.
- **P2. All four image reasons are looked at again after a restart,** not only "missing" and "unreadable". Reason: if the config points to a folder with resized copies, the run stops
  with "wrong size". After the folder is corrected, the finished shards would keep that reason, and every restart would stop at the limit again.
- **P3. After a late image, the other films of that shard are compared with their old rows.** The script prints how many rows differ. It does not stop. Expected is 0; another number means that a
  frozen scorer no longer matches exactly.
- **P4. In the G-P4 mode, the check for missing files covers the test films only.** The other films are not read again, so their images may be gone. The limit for image problems is a
  share of the test films only. Late images are allowed for test shards, never for non-test shards.

## 3. What I reuse

| From | Used as it is | For |
|---|---|---|
| `src/cxr/shared/zones.py` | `decode_rle`, `ALL_ZONES` | masks, order of the zones |
| `src/cxr/shared/io.py`, `contracts.py` | `read_table`, `write_table`, `read_metadata`, `split_hash`, `guard_test`; `validate` | tables, split hash, test lock; contract check of each part of C07 |
| `src/cxr/shared/chexmask.py` | `OtherSplitError` | the same error for a C07 of another split |
| `src/cxr/paper2/temporal_probe.py` | `FeatureStore` | in tests only: it must read our C08 |
| `scripts/t1b1_labels.py` | `_inside`, `INVENTED`, `PROCESSED`, called by the script only | path checks |
| `scripts/t2b1_zones.py` | `show`, `INTERIM`, `OPEN_PREFIX`, `TRACKED_RUNS`, called by the scripts only | output, path checks |
| `scripts/t2b1_open_checks.py` | `peak_mb` | memory |
| `src/cxr/runs.py`, `config.py`, `utils.py` | `start_run`, `end_run`, `load_config`, `set_seed` | run record, config, seed |
| `tests/synthetic_zones.py` | `make_masks`, `FORMS` | invented masks |

**The helpers of `scripts/t1b1_labels.py`, one by one.** That file is not changed, because T1.B2 watches it (D-T1B2-2).

| Helper | Who uses it | Why |
|---|---|---|
| `_inside` | the script calls it | paths are checked in the script only |
| `open_shards` | `feature_files.py` has its own version, `check_fixed` | the old one advises to remove the folder and start again. At G-P4 that would be the wrong advice, because the frozen scorer needs these shards |
| `_write_json` | own version, `write_json` | notes and header are written in `feature_files.py` |
| `_file_sha` | own version, `file_sha` | shards and C07 are checked there |
| `_code` | own version, inside `code_version` | ours takes one file and one function |

**Workers**

- **Who does what:** a worker process reads one film, resizes, crops and normalises it with the model's processor, and makes the mask weights. The main process runs the model, pools the zones and
  writes the files.
- **One or more workers use the same way.** With `workers: 1` there is one worker process.
- **One calculation thread per worker process,** for numpy and torch. Otherwise four workers compete for the cores. The workers are started as new processes on Linux too ("spawn"), so that nothing is
  taken over from the main process. The main process keeps its own threads.
- **Order:** the main process hands out the films in their order and keeps the open tasks in a queue. It always waits for the oldest one, even if a later one is done already. So neither the order nor
  the number of workers can change a batch.
- **Waiting batches:** at most two (`batches_waiting: 2`), beside the one in the model. A new film is handed out only when a batch is taken. One film needs 3.2 MB, one batch of 64 needs 206 MB, so the
  three together need about 0.6 GB.
- **Memory of one worker:** 474 MB at its highest, measured on KVS's PC on 2026-12-29 (seed 6263) with the real processor and a JPG of 3000 x 2500 with nine masks (500 MB were planned). Loading transformers and torch
  takes 386 MB of it. One film needs 0.35 s: 0.04 s reading, 0.20 s in the processor, the rest for the masks.

## 4. Unit 1: from a film to its features

| # | File | Purpose | Covers |
|---|---|---|---|
| 1 | `pyproject.toml`, `uv.lock` (changed) | The extra `encoder` with transformers 5.27.1 and pillow 13.0.0 | D-T2B2-1 |
| 2 | `tests/synthetic_features.py` (new) | Invented films, masks and image files with planted problems; the stand-in encoder and a stand-in processor | R1 to R9, R14 |
| 3 | `tests/unit/test_features.py` (new) | Reader, geometry, weights, pooling, batches with blank images, import boundary | R3, R5 to R9, R14, R16 |
| 4 | `tests/unit/test_encoder.py` (new) | Loading from a folder without a network, SHA-256, shapes, backend; geometry and R8 against the **real** processor | R1, R2, R4, R6, R8 |
| 5 | `src/cxr/shared/features.py` (new) | See section 2 | R1 to R9, R14, R18 (mode) |

**The comparison with the real processor** needs no weights and no download: the test writes the published settings into a temporary folder. Without the extra it is skipped, and a
warning names it. pytest prints warnings also with our `-q` setting. On Kaggle and on KVS's PC, `FEATURE_REQUIRE_PROCESSOR=1` turns the skip into a failure.

**Done when** all new tests pass on KVS's PC with the real processor, the existing zone tests still pass, ruff is clean, and the tests find every planted error.

## 5. Unit 2: from the features to C08

| # | File | Purpose | Covers |
|---|---|---|---|
| 1 | `tests/synthetic_features.py` (extended) | C01, C05 and C07 with planted problems; writes the inputs of the synthetic run and starts it with the stand-in | R10 to R20 |
| 2 | `tests/unit/test_feature_files.py` (new) | C07 in parts, side table, fixed fields, feature-cache hash | R10, R12, R16 |
| 3 | `src/cxr/shared/feature_files.py` (new) | See section 2 | R10, R12 to R17 |
| 4 | `tests/integration/test_t2b2_features.py` (new) | The script from start to end: reasons, limit, resume, late images, G-P4 mode, header, no ids in the output, path checks, unchanged `runs/registry.csv` | R10 to R17, R20 |
| 5 | `scripts/t2b2_features.py` (new) | Section 1 | R10 to R17, R20 |
| 6 | `configs/shared/features.yaml`, `configs/devrun/nih_features.yaml`, `configs/shared/features_synthetic.yaml` (new) | Section 7 | all |
| 7 | `tests/integration/test_t2b2_checks.py` (new) | The commands of file 8, the projection, and the guide | R1, R18, R19, R21 |
| 8 | `scripts/t2b2_checks.py` (new) | Commands: `fetch` (three encoder files), `tokens` (order of the tokens), `repeat`, `speed`, `cut` (the small NIH run) and `figure` | R1, R3, R18, R19, R21 |
| 9 | `docs/t2b2_runs.md` (new) | Part 1: Kaggle cells. Part 2: the real run, with the step before G-P4 | R17, R21 |

**Done when** all new tests pass, ruff is clean, the synthetic run prints the planted counts, and the tests find every planted error.

**At Finish, after Kaggle:** `docs/datasets.md` (entry for the encoder), `docs/t2b2_runs.md` (results), `KNOWN_ISSUES.md` (status, limit of `_grey`, users without the `quality_ok` filter; the open entry about
MIMIC in the pretraining stays open), and
`DECISIONS.md` (the five drafts, only after KVS's approval).

## 6. Which test covers which requirement

| R | Test file | R | Test file |
|---|---|---|---|
| R1 | `test_encoder.py` (loading), `test_t2b2_checks.py` (list of files) | R12 | `test_feature_files.py`, `test_t2b2_features.py` |
| R2 | `test_encoder.py` | R13 | `test_t2b2_features.py` |
| R3 | `test_features.py`; real model on Kaggle | R14 | `test_features.py`, `test_t2b2_features.py` |
| R4 | `test_encoder.py` | R15 | `test_t2b2_features.py` |
| R5 | `test_features.py` | R16 | `test_feature_files.py`, `test_features.py` (code version), `test_t2b2_features.py` |
| R6 | `test_features.py`; `test_encoder.py` (real processor) | R17 | `test_t2b2_features.py` |
| R7 | `test_features.py` | R18 | `test_t2b2_checks.py`; real model on Kaggle |
| R8 | `test_features.py`; `test_encoder.py` (real processor) | R19 | `test_t2b2_checks.py`; measured on Kaggle |
| R9 | `test_features.py` | R20 | `test_t2b2_features.py` |
| R10 | `test_feature_files.py`, `test_t2b2_features.py` | R21 | `test_t2b2_checks.py`; NIH run on Kaggle |
| R11 | `test_t2b2_features.py` | | |

Guardrails: `tests/integration/test_t2b2_features.py`.

## 7. The three configs

| | Real | NIH (open) | Synthetic |
|---|---|---|---|
| File | `configs/shared/features.yaml` | `configs/devrun/nih_features.yaml` | `configs/shared/features_synthetic.yaml` |
| `run_type`, ids | `real`, `mimic:` | `open`, only `nih:` | `synthetic`, only invented prefixes |
| C01 | `data/processed/manifest/images.parquet` | `data/processed/devrun_nih/images.parquet` | `data/interim/t2b2_synthetic/images.parquet` |
| C05 | `data/processed/split/split.parquet` | `data/processed/devrun_nih/split.parquet` | `data/interim/t2b2_synthetic/split.parquet` |
| C07 | `data/processed/zones/zones.parquet` | `data/processed/t2b1_nih/zones.parquet` | `data/interim/t2b2_synthetic/zones.parquet` |
| Images | `data/raw/mimic-cxr-jpg` (NOT VERIFIED) | `data/interim/nih/images` | `data/interim/t2b2_synthetic/xrays` |
| Encoder | `data/raw/encoders/rad-dino` | the same | the stand-in |
| C08 | `data/processed/features/`: `features_index.parquet` and `shards/` | `data/processed/t2b2_nih/` | `data/interim/t2b2_synthetic/features/` |
| Films per shard | 10,000 | 400 (four shards) | 20 |
| Batch size | 64 (main2.pdf, "at batch 64") | 64 | 4 |
| `workers` (not a fixed field) | 4, so that Kaggle measures the real settings; may be changed on the college machine | 4 | 2 |
| `batches_waiting` | 2 | 2 | 2 |
| Device | `cuda`, one GPU; no fallback to the CPU | `cuda` | `cpu` |
| `max_image_problems` | 0.05 TO VALIDATE | 0.05 | 0.50, because problems are planted |
| `include_test` | false | false | false |
| `visible_levels` | 0.1, 0.25, 0.5, 0.75, 1.0 | the same | the same |
| `repeat_max_difference` (only reported, card T2.B2) | 0.001 | 0.001 | 0.001 |
| `speed` (only for the speed check) | 512 films of 3000 x 2500 | none | 12 small films |
| `cut` (small run with cut films) | none | 8 films, 3056:2544, in `data/interim/t2b2/nih_cut` | 4 films |
| `figure` | none | 4 films of each run, `data/interim/t2b2/nih_weights.png` | 4 films of each run |

The last five rows were added while working (2026-12-29). All records of real and NIH runs go to `data/interim/t2b2/runs`. Every folder in this table is ignored by git.

**Inputs of the synthetic run.** `python -m tests.synthetic_features data/interim/t2b2_synthetic` writes about 60 invented films with ids `syn:...`: small JPG and PNG files (tall, wide, square, odd
sizes), C01, C05 and C07. Planted: every image reason, empty zones, zones outside the crop, `quality_ok` false, and test patients. With `--run` it also starts the script with the stand-in.

**The three encoder files,** for the real and the NIH config. KVS downloaded them on Kaggle on 2026-12-29 and measured sizes and hashes. Revision: `110cbc18d5133582e320b43d53bf5c44e410c936`.

| File | Bytes | SHA-256 |
|---|---|---|
| `config.json` | 879 | `89daf9751d9576d586dedf9543c1083211611fa3a36908db7a799b3ce7c68ede` |
| `preprocessor_config.json` | 756 | `c537fc995c30e2353f07253899618d60e9eae3d5f82473778602c007c6523b56` |
| `model.safetensors` | 346,345,912 | `dbfb9f54459c38773505de64a6ab7807bdcb392610fe1e697166342e43fb91ae` |

**The stand-in stays in `tests/`.** The script takes the function that loads the encoder as an argument, which its command line never sets. The stand-in is accepted only for `run_type: synthetic`.

**The speed check** takes encoder, batch size, number of workers and deterministic mode from the real config. Its own part `speed` holds: 512 different films of 3000 x 2500, planned file size 1.25 to 1.7 MB
(TO VALIDATE), 240,000 target films, 48 hours. The films are made in a temporary folder before the clock starts. *Tried (seed 6289):* noise of 2 grey levels and JPG quality 95 give 1.49 MB.

## 8. Test rounds and seeds

| Round | When | New variations | Seeds |
|---|---|---|---|
| 1 | Unit 1, written before the code | R1 to R9, R14 | 6251 to 6256, 6261, 6263 |
| 2 | Unit 1, before I stop | Other sizes and mask forms, films just above 518 pixels, very long films | 6271 to 6274 |
| 3 | Unit 2, written before the code | R10 to R21 | 6257 to 6260, 6262, 6264 to 6267 |
| 4 | Unit 2, before I stop | Other shard and batch sizes, several problems in one batch, a stop at another place | 6275 to 6278 |
| 5 | Kaggle, through `FEATURE_TEST_SEEDS` | More random films than on the PC | 6291 to 6294 |
| - | 2026-12-29, after the correction of one test (`test_figure_has_no_id`) | The figure with other films | 6295, 6296 |
| - | 2026-12-29, the four points after STOP 3 | Runs without the extra; figure and guide with other films | 6297 to 6299 |
| - | 2026-12-30, the fix for leftover workers | `test_feature_files.py`, guide and resume tests with other films | 6300 to 6302 |
| Later | After every fix | A test that shows the error first, then new seeds | from 6303 |

Not to be used again: 6241 to 6243 and 6281 to 6290 (measurements for the documents), 9301 (early GPU check on Kaggle), and 7411, 7412, 88031 and 70551 (KVS's own checks).

## 9. Steps: who and where

| # | Step | Who | Where |
|---|---|---|---|
| 1 | Approve this plan, then the code generation plan (stage 5) | **KVS** | - |
| 2 | **Commit 1:** documents and records | agent, after KVS's yes | [LOCAL PC] |
| 3 | Add the extra to `pyproject.toml` and `uv.lock`, and compare the lock with the trial. **Then I stop** | agent | [LOCAL PC] |
| 4 | Install the extra and check the versions (section 10) | **KVS** | [LOCAL PC] |
| 5 | Unit 1: tests, then code, test runs, planted errors | agent | [LOCAL PC], stand-in and real processor, no model weights |
| 6 | Approve Unit 1 | **KVS** | - |
| 7 | **Commit 2:** Unit 1 | agent, after KVS's yes | [LOCAL PC] |
| 8 | Unit 2: tests, then code, synthetic run, planted errors | agent | [LOCAL PC], stand-in only |
| 9 | Approve Unit 2 | **KVS** | - |
| 10 | **Commit 3:** Unit 2 | agent, after KVS's yes | [LOCAL PC] |
| 10a | **Commit 4:** no worker process stays after the main process is killed (condition of KVS for Unit 2, 2026-12-29) | agent | [LOCAL PC] |
| 11 | **Push the branch.** Kaggle can only start after this | **KVS** | [LOCAL PC] |
| 12 | Kaggle: notebook A without a GPU, then notebook B (section 11). The early GPU check passed on 2026-12-29 | **KVS** | [KAGGLE] |
| 13 | Look at the figure, paste the results back | **KVS** | [LOCAL PC] |
| 14 | Finish: enter the results and the documents | agent | [LOCAL PC] |
| 15 | **Commit 5:** documents | agent, after KVS's yes | [LOCAL PC] |
| 16 | Push again, open the pull request | **KVS** | [LOCAL PC] |
| 17 | Real run on MIMIC. T2.B2 is not complete before it | **KVS**, later | [COLLEGE MACHINE] |

**Limits on KVS's PC:** one test file at a time, at most 2 workers, about 2 minutes and 2 GB per run. If a file needs more, I split it. Before each test run I check the free memory.
Below 1.5 GB I stop and ask KVS to close programs.

**If Kaggle shows a bug,** the fix gets its own test, its own commit and one more push, each after KVS's yes.

## 10. Installing the extra (KVS, step 4)

Not before step 3. In PowerShell, in the root of the repository:

```powershell
uv pip freeze --python .\.venv\Scripts\python.exe | Set-Content "$env:TEMP\t2b2_before.txt"
uv sync --frozen --inexact --extra dev --extra encoder
uv pip freeze --python .\.venv\Scripts\python.exe | Set-Content "$env:TEMP\t2b2_after.txt"
Compare-Object (Get-Content "$env:TEMP\t2b2_before.txt") (Get-Content "$env:TEMP\t2b2_after.txt")
```

- **Download:** at most 26.5 MB, by the file sizes in the trial lock file. The largest is transformers with 14.0 MB. No model weights.
- **Expected:** `Compare-Object` lists 22 packages, all with `=>`. **A line with `<=` means that a version changed or a package disappeared:** stop and paste everything.
- **Why 22 and not 23:** `httpx2-jsfetch` is in the lock file, but it is only for Python inside a browser.
- `--frozen` uses the lock file as it is. `--inexact` removes nothing.
- *Checked with a dry run of uv against the real `.venv`, which installs nothing:* 22 new packages. Only our own package `cxr` is registered again, at the same place.

## 11. The guide `docs/t2b2_runs.md`

**Part 1, Kaggle. Two notebooks,** so that downloads and tests use no GPU time. Times are estimates; those marked * come from the results of T2.B1.

| Order | Cell | What | Time |
|---|---|---|---|
| 1 | A1, A2 | Notebook A, no accelerator: commit, machine; install | 4 to 11 min * |
| 2 | A3 | Tests of T2.B2 with seeds 6291 to 6294 and `FEATURE_REQUIRE_PROCESSOR=1` | 15 to 30 min (first planned: 5 to 10; changed after the times on the PC) |
| 3 | A4 | Whole test suite. A failure does not stop the notebook; the cell shows the exit code | 20 to 40 min (14 min * without T2.B2) |
| 4 | A5 | Cell 6 of `docs/t2b1_runs.md`: three NIH files, 4.2 GB | 5 to 15 min * |
| 5 | A6 | Cell 7 of it (`scripts/devrun_nih.py`), **then restore the two tracked files that it overwrites:** `git checkout -- reports/figures/devrun_nih_overlay.png reports/tables/devrun_nih_counts.json` | 5 to 10 min * |
| 6 | A7 | Cell 8 of it: C07. The run record now shows a clean commit | 5 to 10 min * |
| 7 | A8 | The three encoder files (346 MB), with their SHA-256 | 1 to 3 min |
| 8 | A9 | Pack images, C01, C05, C07 and encoder into `t2b2_prepared.tar`, about 1.2 GB | 1 to 2 min |
| 9 | B1 | Notebook B, with the output of notebook A as input, accelerator **GPU T4 x2** (one GPU is used; not the P100, which torch 2.16.0 does not support): commit, GPU, driver | 1 min |
| 10 | B2 | Install from `uv.lock` with the extra | 3 to 10 min * |
| 11 | B3 | One small calculation on the GPU. **If it fails: stop, and paste the output** | 1 min |
| 12 | B4 | Unpack, or copy the files if Kaggle has unpacked them, and compare the SHA-256 values | 1 to 2 min |
| 13 | B5 | Order of the tokens (R3) and the repeat check (R18) | 2 to 5 min |
| 14 | B6 | Speed check: make 512 films, then measure | 4 to 10 min |
| 15 | B7 | NIH run, delete one shard, make it again | up to 25 min at the limit of 1.39 films per second |
| 16 | B8 | Small run with cut films, and the figure | 2 to 5 min |
| 17 | B9 | Pack the results with a SHA-256 for each file, and print the size of the zip | 1 min |

**How the files get into the GPU session:** notebook A is run with "Save Version", "Save & Run All". Its files then stay as the output of that version. In notebook B: "Add Input", tab "Notebook Output", notebook A.
The names of the buttons and the folder below `/kaggle/input` are NOT VERIFIED, so cell B4 searches for the file. Both notebooks are private and hold open data only. The repository lies in `/tmp`, not in
`/kaggle/working`, so that only the packed file becomes the output of notebook A (changed while working, 2026-12-29).

**What the last cell packs:** the run records, the figure, C01, C05, C07, C08 (index, shards, `header.json`) and the side table of the NIH run, and `SHA256SUMS.txt`. The features alone have 43 MB. KVS unpacks it into
`data/interim/t2b2/kaggle/`, which git ignores. T2.B3 can then use the open features without a GPU.

**Part 2, college machine. Installed only from `uv.lock`, never with conda:**

```bash
uv sync --frozen --python 3.12 --extra dev --extra encoder
```

- **Always Python 3.12.** For Python 3.11 the lock file gives numpy 2.4.6 instead of 2.5.5, and numpy is a fixed field.
- **Without internet on the machine:** on a Linux PC (x86-64) with internet and Python 3.12, `uv export --frozen --extra dev --extra encoder --no-emit-project -o requirements.txt` and `pip download -r requirements.txt -d wheels`
  (102 packages, about 3.4 GB by the lock file). Copy both, then `uv venv --python 3.12` and `uv pip install --no-index --find-links wheels --require-hashes -r requirements.txt`. The code is found through `PYTHONPATH=src`. Python 3.12
  itself and git have to be on the machine. The repository is copied with its `.git` folder; otherwise git gives no commit, and the real run stops. The three encoder files are copied too; the script checks their SHA-256. The export was tried on the trial lock file; the rest is NOT VERIFIED.
- **If `uv.lock` has changed before G-P4:** the environment is built from the `uv.lock` of the commit in the run record. `git worktree add ../cxr-t2b2 <commit>`, then `uv sync` as above in that folder. The run uses that environment
  with the current code. So the real run must start from a clean commit, without `-dirty` or `nogit` in the record; the script checks this for real runs.
- **After the run:** the last shard is made twice and compared, then once more and compared with the file on disk (`repeat`, `repeat --stored`).
- **Before test films are added:** one non-test shard is made again in a temporary folder on the GPU of that day and compared with the stored one (R17).

## 12. What I will not do

- No change to `contracts/`, `io.py`, `runs.py`, `zone_checks.py`, `zones.py`, `chexmask.py`, `scripts/t1b1_labels.py`, `docs/setup.md`, `environment.yml`, `.github/`, existing tests, or Saad's files.
- No model weights on KVS's PC, no download inside a test, no MIMIC data or MIMIC ids anywhere outside the college machine.
- No scorer, no second encoder, no `reports/compute_check.md` (T0.B2), no minimum visible share (T2.B3).

## 13. Open risks

| Risk | What happens then |
|---|---|
| Kaggle's NVIDIA driver is too old for torch 2.16.0 | **Passed in the early check on 2026-12-29:** Tesla T4, driver 580.178.04, torch 2.16.0+cu132. Kaggle can change its machines, so cells B1 to B3 stay: they print driver and GPU, and stop. No silent run on the CPU |
| A calculation of the model has no deterministic version on the GPU | **Passed on 2026-12-29:** deterministic mode on, no error; one batch twice gave 0 different values, and two processes the same fingerprint. If it happens later, the error is reported (R18), and KVS and Saad decide |
| The script is slower than 1.39 films per second | Still open: the early check measured only the model (6.1 films per second). The real run waits. The printed shares show which side is too slow |
| The lock file changes between the trial and step 3 | I compare both. If an existing version would change, I stop |
| Another task updates `uv.lock` before G-P4 | The run at G-P4 stops with the name of the package. The environment is then built from the `uv.lock` of the commit in the run record (section 11) |
| The college machine is set up with conda, as `docs/setup.md` says | Versions without a number, Python 3.11 and another numpy. The guide forbids it, and the script stops if a fixed version differs. Point for Saad |
| The college machine has no internet | Wheels are brought along (section 11), NOT VERIFIED |
| Kaggle does not hand the output of notebook A to notebook B as expected | Cells A5 to A8 also run in notebook B. That costs 20 to 40 minutes of GPU time |

**The early GPU check** (KVS, 2026-12-29, `main` at ece1fd0, real model, 64 invented pictures, seed 9301) used transformers 5.27.1, backend "pil", sdpa and float32. It does not replace R3, R18 or R19, which
run with the finished script. All its numbers are in `GUIDE_docs/audit.md`.

## 14. Points for Saad

They are in section 7 of the requirements. The point about MIMIC images in the pretraining of RAD-DINO is an open entry in `KNOWN_ISSUES.md`, section T2.B2. The draft note
`docs/t2b2_note_pretraining.md` is not sent now.
