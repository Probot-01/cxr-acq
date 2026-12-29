# T2.B2 Requirements: RAD-DINO Zone Features

Status: approved by KVS on 2026-12-29, first with six changes, then with the proposals P1 to P4 of the execution plan and seven more points. All are worked in below. Exact words: `GUIDE_docs/audit.md`. The T2.B1 version of this file is kept as `t2-b1-requirements.md`.

**Goal:** a tested, resumable script that turns chest films and their C07 zones into C08: one frozen RAD-DINO feature of 1536 numbers per
zone. It is built on invented data. KVS runs the open NIH part on a Kaggle GPU, and the MIMIC run later.

**Words:** the list at the top of `requirement-verification-questions.md`, and these:

- **Stand-in encoder:** a tiny invented model with the same outputs as RAD-DINO. Tests use it, so they download nothing.
- **Planted error:** a mistake that a test puts in on purpose, to show that the check finds it.
- **SHA-256:** a fingerprint of a file. One changed byte gives another value.
- **Films of the run:** the films with rows in C07.

**Seeds:** every test with random input names its fixed seed, 6251 to 6267. "No seed" means that nothing in the test is random. `FEATURE_TEST_SEEDS` adds
more seeds, as `ZONE_TEST_SEEDS` does for T2.B1. Each testing round uses new ones and records them.

## 1. Criteria of the card, and where each one is shown

| Criterion | How we read it | Shown on invented data (PC, GitHub) | Shown on Kaggle (real model) | Developer only, later |
|---|---|---|---|---|
| A. Every image with zones has features | Every film of the run and every zone has **a feature or exactly one reason** (R11) | planted problems, counts equal | 1,548 NIH films, 13,932 rows | all MIMIC films of the run |
| B. Re-running gives identical values | bitwise in float16 on the same GPU (R18) | bitwise on the CPU, also after a stop | the same shard twice | the same on the college GPU |
| C. Header recorded | all fields of section 3, and a change stops the run (R16) | every field changed once | header of the NIH run | header of the MIMIC run |
| D. Masks match the image | same new size and same crop offsets (R6, R8) | our geometry; the real processor on the PC, **skipped on GitHub** | real processor, plus the figure (R21) | nothing: this needs no patient data |

T2.B2 is not complete before the MIMIC run.

## 2. Requirements

### Encoder

**R1. Exact files.** The encoder is named by model id and full commit hash; "main" is refused. A separate step downloads exactly three files by
name: `config.json`, `preprocessor_config.json` and `model.safetensors`. The run itself loads them from a local folder, without a network and
without remote code. The config holds the SHA-256 of all three, so a copied folder proves its own revision. A mismatch stops the run.
The script checks all three files before any worker starts, because the comparison of settings in R4 does not notice an extra entry in `preprocessor_config.json`.
*Test (seed 6251):* one changed byte in each file stops the run; "main" and a short hash are refused; loading works with network
access blocked; the download list has exactly these three names; one extra entry in `preprocessor_config.json` stops the run before a worker starts (seed 6265).

**R2. Shape.** Input size, patch size and vector length come from the config and must equal those of the model. The number of tokens must be
1 + 37 x 37. A mismatch stops the run.
*Test (no seed):* stand-ins with another patch size, another vector length and four extra tokens.

**R3. Outputs.** CLS is position 0 of `last_hidden_state`, and the patches are positions 1 onwards. The authors' package reads them in the same
way. The model runs in float32, with the attention implementation named in the config. torch and transformers are imported only when needed.
*Test (seed 6261):* a stand-in whose tokens carry their own position; importing `features.py` loads neither package. *Kaggle:* one patch of a film is
changed, with row and column different; the token at row x 37 + column changes most.

**R4. Processor.** The model's own processor, with the published settings. The config names the backend "pil". After loading, the script compares
`processor.backend` and every setting with the config, and stops if one differs.
*Test (no seed):* "pil" is accepted. "torchvision" without that package gives "pil" with only a warning, and our script stops. Each changed setting
stops the run. **If the real processor is not installed, the test output names the comparison that was skipped. On Kaggle a switch turns this
skip into a failure.**

### Images and masks

**R5. Reader.** Images are read as 8-bit grey at full size, with the same pixels as `_grey` in `zone_checks.py`. Nothing is clipped. Checks, in this
order: the file exists; its header can be read (JPG or PNG); at most 8 bits, taken **from the file header**; the size equals C01; the pixels can be
decoded. Each film gets exactly one reason: missing, unreadable, more than 8 bits, or wrong size.
*Test (seed 6252):* grey, RGB, RGBA and grey-with-alpha PNGs with 8 and 16 bits, a 12-bit JPG header, cut-off files, exchanged height and
width; equal pixels to `_grey`.

**R6. Geometry.** The shorter side becomes 518, the longer side int(518 x longer / shorter). The crop starts at (size - 518) // 2. **Rows and columns
have their own scale,** because the longer side is rounded down.
*Test (seed 6253):* against the real processor, on tall, wide, square and odd sizes, and on sizes where (longer side - 518) divided by 4
leaves 3. Planted errors that must be found: a crop that rounds, a crop shifted by one pixel, one scale for both directions.

**R7. Zone weights.** The weight of a patch is the exact share of its area that the zone covers, from 0 to 1, taken straight from the original mask.
Each mask is cut to its own box first, and the result is moved back.
*Test (seed 6254):* equal to a second version, written separately, that uses whole numbers; equal with and without the cut (at most
1e-12 apart); zones of one pixel, very small zones, and zones at the image edge and the crop edge.

**R8. Masks follow the image (criterion D).** Tested with a stand-in whose token is the mean grey value of its patch: a bright square (220) on a dark film (20),
and the same square as mask. The expected value is 220 if the square fills whole patches; otherwise it is worked out from the exact shares. An exact match is not
possible, because bicubic resizing blurs edges and overshoots a little. **These tolerances are fixed and are never widened to make a test pass:**

| Square, side of 1 to 6 patches | Tolerance (grey levels) | Worst case found | Mask one patch too far |
|---|---|---|---|
| fills whole patches, film not scaled | 0.01 | 0.000 | 33 or more off |
| fills whole patches, film 2 to 6 times larger | 6 | 3.99 | 33 or more off |
| any other, film 1 to 6 times larger | 3 | 1.85 | about 15 or more off |

*Measured with seeds 6281 to 6286 (1,147 invented films of at least 518 pixels) and in a search for the worst case, 6287 and 6288 (about 8 million combinations each).*
*Test (seed 6255):* sizes as in R6, from 518 pixels on; squares at the crop edge too. A mask shifted by one patch must be more than 10 grey levels off. **Only shifts that
keep the mask inside the crop count:** a mask pushed out over the crop edge still lies on the bright square, so it can differ by 0. The exact comparison of the geometry is in R6.

**R9. Zone feature.** [weighted mean of the patches; CLS], calculated in float32 and stored in float16. A value that is not finite stops the run, before or
after the rounding. Patches are counted row by row.
*Test (seed 6256):* a value worked out by hand; a planted NaN; a planted 70,000, which is too large for float16; exchanged x and y must be
found.

### Films

**R10. Reading C07.** One row group at a time, with every check of `read_zones` on each part: contract, split hash and `validate`. Across the parts:
ids in order; no film twice; nine zones per film; the number of rows read equals the number in the file's metadata; every film is a frontal film in C01.
**A test film in C07 stops the run.** The ids are checked before the model is loaded. Messages give a count, never an id.
*Test (seed 6257):* the same rows as `read_zones`; each problem planted once. No planted id may appear in any message, log or run record.

**R11. A feature or exactly one reason (criterion A).** A zone without a feature carries the reason of its image (R5), or "empty" (`area_px` 0), or
"outside the crop". It gets no row in C08, never zeros and never a copy of CLS. Zones with `quality_ok` false do get features. Three numbers are
printed: **films with at least one feature, zones with a feature,** and beside them the frontal non-test films of C01 without rows in C07. The last
ones are not "images with zones" and do not count as a failure. If the numbers do not add up, the run stops.
*Test (seed 6258):* every reason planted a different number of times, so that exchanged counters are noticed.

**Limit for image problems (part of R11).** Before the model is loaded, the script checks for every film that its image file exists. If the share of missing files is above
`max_image_problems`, it stops and prints the counts. After each shard, the same limit holds for all four image reasons of R5 together, as a share of all films of the run.
Start value 0.05, as `max_misfit` in T2.B1, TO VALIDATE. **In the G-P4 mode,** only the test films need their image files, and both shares are taken of the test films only.
*Test (seed 6266):* just below and just above the limit, before and during the run, and once more in the G-P4 mode; a wrong folder stops before the model is loaded.

**R12. Side table.** One row for every zone in C07 of the films of the run: `dicom_id`, `zone`, `visible_share`, `reason`. The visible share runs from 0 to 1
and is empty for an empty zone. The table holds image ids, so it stays in a git-ignored folder. For each zone name, the script prints how many zones
lie below each share listed in the config, for example 0.1, 0.25, 0.5, 0.75 and 1.
*Test (seed 6258):* shares worked out by hand; number of rows; `git check-ignore` on the path.

### Output

**R13. C08.** The index goes through `write_table`, with the split hash. Shards are float16 files of up to 10,000 films, in the order of the ids and of
`ALL_ZONES`. A file gets its final name only when it is complete. The index and `header.json` are written last, at the paths in
`configs/paper2/t4a3_b24.yaml`.
*Test (seed 6262):* the contract; the unchanged `FeatureStore` returns the right vector for every row and "not found" for every zone without a feature.

**R14. New batches start at each shard.** A film's place in its batch depends only on its place in the shard. A film that cannot be read is replaced by a fixed blank image,
and that output is thrown away. The last batch of a shard is filled up in the same way. So every batch has the same size. Worker processes do all the reading, resizing, cropping,
normalising and the mask weights. Their results are used in the order of the films, whichever worker is done first, and at most two finished batches wait in memory.
*Test (seed 6263):* the first films take longest and still come first. A stand-in whose result depends on the batch. One shard made alone has the same bytes. All batches have the same size, and no blank image reaches C08.
A planted version whose batches run on across shards must be found.

**R15. Resuming.** A shard counts as done when its note exists and its SHA-256 fits. A stopped run goes on and gives the same files. A deleted shard is made
again and compared with the SHA-256 in its note; the script prints whether they are equal, and stops if not. The number of workers that read
images changes nothing.
*Test (seed 6259):* a stop after one shard, a deleted shard, a cut-off shard; one and two workers.

**Late images (part of R15).** If a run is started again, every film with one of the four image reasons of R5 is looked at again. If its image can be used now, its shard is made again. This is
not a failed comparison: the script prints the number of such shards and gives them a new SHA-256. It also prints how many rows of the other films in these shards changed (expected: 0), and
goes on. If C08 was already complete, it prints that the feature-cache hash changes. In the G-P4 mode this can happen to test shards, never to a non-test shard.
*Test (seed 6267):* an image that appears, or gets its right size, between two sessions, before and after C08 is complete, and in the G-P4 mode; one changed row of another film is counted.

**R16. Fingerprint and header (criterion C).** The fixed fields of section 3 must not change between two sessions, or the run stops and names the field.
*Test (no seed):* each fixed field changed once. The run goes on if only torchvision, the GPU, the CPU, a script or the line endings of `features.py` changed.
`features.py` may import only `decode_rle` from our own code, and no module of this task in `src/` imports from `scripts/` or `tests/`. A test reads the imports.

**R17. Test films at G-P4.** As in section 3. `include_test` is false; true also needs `CXR_UNLOCK_TEST`. Before any test film is added, the guide has a step for KVS: one non-test
shard is made again in a temporary folder on the GPU of that day and compared with the stored one, as in R18 (only in float16, because the shards hold nothing else).
*Test (seed 6260):* the non-test shards keep their bytes and `FeatureStore` its vectors; one changed zone of a non-test film stops the run;
a new RCA limit alone does not; without the lock the run stops.

### Repeatability, speed, records

**R18. Repeat (criterion B).** PyTorch's deterministic mode is on. If it stops with an error, the error is reported; the script never switches the mode off.
**TF32 is switched off** for convolutions and for matrix products. PyTorch 2.16.0 allows it for convolutions by default, and the patch embedding of RAD-DINO is a convolution. On GPUs from the RTX 30 series on
it would not run in full float32 (R3). The T4 has no TF32, so Kaggle cannot show this.
A check makes one shard twice and prints the number of different values and the largest difference, in float32 before the rounding and in float16
after it, and says which of the card's two conditions is met. **If the result is not bitwise equal, it stops, and KVS and Saad decide.** With the result
it prints the versions, the GPU name, the attention implementation and the deterministic settings.
*Measured by KVS on Kaggle, 2026-12-29 (seed 9301, 64 invented pictures, not X-rays):* 0.84% of the values are 2 or more, the largest is 6.45. There the gap between two float16 values is larger than
0.001, so the card's second condition can fail through rounding alone. Bitwise equality stays the goal. One batch twice gave 0 different values. This does not replace the check.
*Test (seed 6264):* stand-in on the CPU; a planted difference of one float16 step must be found. *Kaggle:* the real model.

**R19. Speed.** The full run (240,000 films) may take at most **48 hours** (T0.B2). This is judged on **the films per second of the whole script from start to end**, with the settings
of the real config: at least 1.39. Measured with at least 512 different invented 8-bit JPGs of 3000 x 2500 and nine masks each, not with NIH films. A file has about 1.5 MB (planned: 1.25 to 1.7
MB, from the 300 to 400 GB in main3.pdf, TO VALIDATE); the mean size is printed. The time to make these films is not part of the measurement. The start of the script is included, so a short
measurement looks slower than the real run, never faster. Printed beside it, only as an explanation: the two sides (reading with masks on the CPU, the model on the GPU), and
the share of time for reading, masks and GPU. Also printed: the number of CPU cores and of reading workers, because the college machine may have others than Kaggle; the peak
GPU memory; the projected disk space. Above the limit, the real run waits for KVS's decision.
*Measured by KVS on Kaggle, 2026-12-29:* the model alone makes 6.1 to 6.2 films per second on a T4, so about 11 hours for 240,000 films; peak GPU memory 3.78 GB. This is not the speed of the whole script.
*Test (no seed):* the projection with planted times, just below and just above the limit. *Kaggle:* the measurement.

**R20. Run record and timing log.** Every run writes a record with `cxr.runs` to `data/interim/t2b2/runs`, also when it fails. It holds the counts, the times
and the feature-cache hash. A real run starts only from a clean git commit, because at G-P4 the environment may have to be built from the `uv.lock` of that commit.
It also stops if git gives no commit ("nogit" in the record).
*Test (seed 6265):* one finished and one failed run on invented data; `runs/registry.csv` is unchanged; a real run from a changed commit stops, and so does one without a commit.

**R21. NIH run and guide (KVS, Kaggle).** `docs/t2b2_runs.md` has the Kaggle cells (GPU T4 x2, one GPU used) and, as Part 2, the real run. Part 2 installs only from `uv.lock`, never with conda.
The last Kaggle cell packs the run records, the figure, and C01, C05, C07, C08 with header and side table of the NIH run, with a SHA-256 for each file, so that T2.B3 can use them without a GPU. The NIH run covers all 1,548 films in several
shards, deletes one shard and makes it again. In a second small run with its own folder, a few films are cut to 3056:2544, tall and wide, with their masks
cut in the same way. These are not part of the 13,932 rows. One figure shows some films after the crop with the 37 x 37 weights; it stays in `data/interim/t2b2`.
At Finish, `docs/datasets.md` gets an entry for the encoder: model id, revision, licence (MIT), download date, the three SHA-256 values, and the five pretraining datasets as
the disclosure for V9 (MIMIC-CXR, CheXpert, NIH ChestX-ray14, PadChest and BRAX).
*Test (no seed):* names, config keys and commands in the guide exist, as in `tests/integration/test_t2b1_checks.py`. *Kaggle:* 13,932 rows expected.

Evidence for 13,932 rows (1,548 films x 9): the `metrics.json` of the NIH run of T2.B1 says `"n_films_with_empty_zone": 0`,
`"lung_empty_or_not_given": 0` and `"heart_empty_or_not_given": 0`. All these films are square, so no zone is cut.

## 3. Header, test films at G-P4, and feature-cache hash

`FeatureStore` reads one `header.json` per folder and stays unchanged.

| Part | Fields | When test films are added at G-P4 |
|---|---|---|
| **Fixed: encoder** | `encoder_id`, `revision`, `checkpoint_hash` (SHA-256 of `model.safetensors`), SHA-256 of the two JSON files | must be the same, or the run stops |
| **Fixed: processing** | `preprocessing_config` (all processor settings, backend, geometry, mask method), `dim`, `dtype`, order of the vector | the same |
| **Fixed: calculation** | number type, attention implementation, batch size, device type, deterministic settings (deterministic mode, cuDNN benchmark off, `CUBLAS_WORKSPACE_CONFIG`, TF32 off for convolutions and for matrix products), versions of transformers, torch, pillow, numpy and safetensors | the same |
| **Fixed: run** | split hash, shard size, version of our code: SHA-256 of `src/cxr/shared/features.py` and of the RLE decoder in `src/cxr/shared/zones.py`. Line endings do not count. Scripts, guide and messages stay out | the same |
| **Fixed after the first complete run** | `feature_cache_hash_non_test`. Before G-P4, only a late image (R15) changes it, and the script says so | the same; this proves that the earlier features did not change |
| **Grows** | list of shards; for each: name, group (non-test or test), number of films and rows, SHA-256 of the file, hash of its inputs, SHA-256 of the C07 file, GPU name, CPU name | the test shards are added, the old entries stay |
| **Grows** | list of C07 files (SHA-256), number of films and rows, `includes_test`, SHA-256 of the index | extended or made anew |
| **Recorded only** | version of torchvision (R4 already checks the backend) and of Python, number of workers, git commit | may differ |
| **Changes** | `feature_cache_hash` | new value |

**How test films are added.** C07 is made again, so its SHA-256 changes. Each shard is therefore checked by the hash of its own inputs: the ids and sizes of
its films, and name, area and mask of their zones. RCA and `quality_ok` are left out, because they do not change a feature.

1. Every non-test shard must exist with its noted SHA-256, and its inputs in the new C07 must be the same. Otherwise the run stops with the number of
   shards. It never makes a non-test shard in this mode.
2. Test films get their own shards, `test_00000.npy` and so on. Non-test shards keep their names, `shard_00000.npy` and so on.
3. Index, side table and header are written again.

**Feature-cache hash.** SHA-256 over the fixed fields and, for each shard in order, its name, the SHA-256 of its file and the SHA-256 of its index rows.

- **It changes** when the encoder, the processing, a fixed version, our code, the split, a zone or the set of films changes, when a late image is added (R15), and when the test
  films are added.
- **It does not change** with the date, folders, number of workers, the names of GPU and CPU, torchvision or a new RCA limit.
- `feature_cache_hash_non_test` is the same calculation over the non-test shards only. Before G-P4 the two are equal.

**Into the run record, without a change in `runs.py`.** `start_run` is called at the beginning, without the hash. The `Run` object that it returns can be changed.
The script sets `run.feature_cache_hash` when everything is written, and `end_run` puts it into `registry.csv`. After a failed run the field stays empty.
*Test (seed 6265):* the values in registry, `metrics.json` and header are equal.

## 4. Guardrails

| Must never happen | Prevented by |
|---|---|
| A test film is embedded before G-P4 | R10, R17 |
| An id in a message, log or run record | R10, R12 |
| MIMIC data, lists of MIMIC ids or `training_images.csv` on Kaggle or in git | R1, R12, R21; an open run accepts only ids that start with `nih:` |
| Features of two different settings in one folder | R15, R16 |
| Zeros, CLS or a blank image in place of a missing feature | R11, R14 |
| A wrong image folder gives a full run of "missing" | R11, limit for image problems |
| A tolerance is widened to make a test pass | R8; a new value needs KVS's written approval |
| A silent change of backend, deterministic mode or limit | R4, R18 |
| An invented run writes to `data/processed/` | path checks as in `scripts/t2b1_zones.py`, with a test |

**A known limit:** if an image file is replaced by another one with the same name and size, the script does not notice it when it resumes.

## 5. What a zone needs from users of C08

`FeatureStore` knows neither `quality_ok` nor the visible share.

- **Minimum visible share, TO VALIDATE:** T2.B3 must settle it, from the numbers of R12. Already in `KNOWN_ISSUES.md`, section T2.B2.
- **`quality_ok`:** T2.B3 and T3.B1 (KVS) filter on it. Four existing scripts of Paper 2 do not (section 7). This goes into `KNOWN_ISSUES.md` at Finish.
- **After the real run, `features.py` and the locked versions stay as they are** until the test films are added. T6.B2 has to respect this. Already in `KNOWN_ISSUES.md`.

## 6. Not part of this task

The scorer (T2.B3), retrieval (T3.B1), a second encoder (T6.B2), T0.B2 on the college GPU, any training, and any change to `contracts/`, `io.py`, `runs.py`,
`_grey`, the code of T2.B1 or Saad's files.

## 7. Points for Saad

None of them blocks this task.

**To be decided before the first real run of T3.A2, T4.A1, T4.A2 and T4.A3: should rows with a failed mask be left out?** I followed each path to the end and
tried it on invented tables (seed 6241), where 124 of 1,240 films had `quality_ok` false. No step raised an error.

| Script | What it does with these rows | Rows used | Of these, `mask_ok` false |
|---|---|---|---|
| `scripts/t3a2_measure.py` (E2.1) | enter the measured differences; the config has no C07 path, so it cannot filter yet | 2,537 | 508 |
| `scripts/t4a1_reference.py` | fit of the reference and of B2.1 to B2.3 | 1,266 | 245 |
| the same | choice of settings on val, and B2.0 | 631 | 147 |
| `scripts/t4a2_decision.py` | calibration on cal_p2 | 640 | 116 |
| `scripts/t4a3_b24.py` | training of B2.4 (its thresholds on val too) | 1,800 | 330 |

- **Missing descriptors do not stop them.** T2.A1 gives such films no descriptors. LightGBM accepts missing values, and the linear model fills them with the median.
- **Decisions are safe.** `decide.py`, `split_decisions.py` and `temporal_probe.py` mark such rows as "indeterminate" with the reason `mask_failure`.
- **The same fits are used again** by `scripts/t4_decide_test.py` and `scripts/t6a3_e26.py`, so a fix has to reach them too.
- **T4.A4 filters:** `graph_build.py` drops these rows.

**Also:**

- `scripts/t4a3_b24.py`, line 108, records the checkpoint hash as the feature-cache hash. The header will have a field `feature_cache_hash` for this.
- **MIMIC test images in the pretraining of RAD-DINO:** see the open entry in `KNOWN_ISSUES.md`, section T2.B2.
- **`docs/setup.md` installs the full environment with conda from `environment.yml`.** That file names transformers and torchvision without a version, and Python 3.11. T2.B2 needs the versions of
  `uv.lock`, with Python 3.12, so its guide uses `uv sync --frozen`. For Python 3.11 the lock file even gives another numpy (2.4.6 instead of 2.5.5), and numpy is a fixed field.
  Should `docs/setup.md` use `uv.lock` too? T2.B2 does not change either file.

## 8. Drafts for `DECISIONS.md`

They go into the file only at Finish, after KVS's approval. Sign-off for each: KVS (pending). Not yet seen by Saad.

> **D-T2B2-1 RAD-DINO is loaded with transformers and Pillow, without torchvision**
> - Plan: main3.pdf, section 3.2, lists transformers and torchvision as mandatory.
> - Change: an optional extra `encoder` with transformers 5.27.1 and pillow 13.0.0, without torchvision. The backend is "pil", and the script stops if
>   another one was loaded.
> - Reason: the authors' own package (rad-dino 0.1.1) uses the same backend. torchvision resizes with other code, so its pixels differ slightly.
> - Effect: 23 packages are added to `uv.lock`, and no existing version changes. `environment.yml` still names torchvision; the check of the backend covers this.

> **D-T2B2-2 The zone weights are calculated in one step**
> - Plan: card T2.B2 says that masks get the resize and crop of the image and are then area-downsampled to 37 x 37.
> - Change: the covered area of each patch is taken straight from the original mask, with the same new size and crop offsets.
> - Reason: the result is the same (largest difference 0.00000009, from rounding), and it is faster. The card does not say how to resize a mask; nearest lost 23
>   of 63 very small invented zones.

> **D-T2B2-3 C07 is read in parts, not with `read_table`**
> - Reason: `read_table` needs the whole table in memory (about 17 GB for 240,000 films, projected on Kaggle). One row group needs about 75 MB.
> - All checks of `read_zones` stay, and more are added (R10). An exception like D-T2B1-3.

> **D-T2B2-4 A zone that the crop cuts gets a feature from its visible part**
> - The published processing stays. The visible share is stored in a side table. A minimum share is open, TO VALIDATE, to be settled in T2.B3.

> **D-T2B2-5 Zones with `quality_ok` false get features**
> - Plan: main2.pdf, section 4.3, excludes them from training and calls them unavailable. The card asks for features for every image with zones.
> - Reading: C08 holds their features, and every user filters with `quality_ok` from C07.
> - Reason: Paper 2 can then report such pairs as "indeterminate" instead of losing them, and a new RCA limit needs no GPU run.
