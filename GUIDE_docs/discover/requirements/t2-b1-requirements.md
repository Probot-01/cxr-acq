# T2.B1 Requirements: Anatomical Zones from CheXmask and Zone Validation

Status: approved by KVS on 27 Dec 2026, with changes to R6, R9 and R15. KVS's changes to the execution plan (same day) are worked into R1, R14, R19 and R20. The rule for open runs in R14 is from the approval of the code generation plan, same day. The local list in R9 and the message about damaged shards in R11 came with the approval of Unit 1, same day. The rounding tolerance in R19 and the stop for unknown gold ids in R17 came with the approval of Unit 2, 28 Dec 2026. R18 and R19 are met by KVS's Kaggle run on commit 9a898b9, same day (`docs/t2b1_runs.md`, section 1.5). The T1.B2 version of this file is kept as `t1-b2-requirements.md`.

**Goal:** a tested script that turns CheXmask lung and heart masks into C07 (nine zones per image), with an overlay figure and an IoU table. It is built on invented data. KVS does the open NIH check and the real run.

**Words:** RCA is CheXmask's own estimate of mask quality, from 0 to 1. IoU is the overlap of two boxes, from 0 to 1. A shard is one part of the images, saved on its own so that a stopped run can continue. The split hash is a fingerprint of the patient split.

## 1. Requirements

**Reading**

- **R1 Config.** Files, column names, id prefix and suffix, shard size, workers and all thresholds are in the config: RCA 0.7, CP fraction 0.15, shape tolerance, coverage bar 0.95, IoU bar 0.5. A missing column stops the run; the message shows column names only.
  - **Row by row:** the CheXmask file is read by row position, and a row may span several lines. A row that is cut off is an error, never skipped. Each row read by position must hold the expected id, otherwise the run stops. The message shows no id.
  - **The right file:** its SHA-256 must equal the value in the config, which comes from PhysioNet's `SHA256SUMS.txt` (my addition). A cut inside the last number of the file can only be found this way.
- **R2 Test films.** They are found by id through C01 and C05, left out before any mask is checked or decoded, and counted. `include_test` is false; true also needs `CXR_UNLOCK_TEST`.
- **R3 Strict RLE check.** It refuses an odd number of values, values that are not integers, starts or lengths below 1, and runs outside Height x Width. `decode_rle` stays as it is.
- **R4 RCA.** A value that is not a number from 0 to 1 gives an empty `rca_dice` and `quality_ok` False. Missing and invalid values are counted separately. Otherwise `quality_ok` is RCA >= 0.7.
- **R5 Size and shape.** The same shape at another size is resampled with nearest neighbour and counted. If the width/height ratios differ by more than the tolerance (start value 0.01, TO VALIDATE), there are no rows.
- **R6 Size check before the long run.** Before decoding, the script keeps only the ids, heights and widths. It prints how many mask shapes fit the image, and how many fit only with height and width exchanged. The run stops there if more than 5% do not fit (in the config, TO VALIDATE).
  - The 5% is measured on non-test frontal films with a CheXmask row, valid sizes, and a C01 size that is not square.
  - Square films fit either way and would hide an exchange, so only their number is printed. The same holds for films that are square within the tolerance of R5 (my addition).
  - If only square films are left, as in NIH, it prints "no information" instead of a pass, and the run goes on.

**Zones**

- **R7 Zone rule.** `make_zones` and `zone_bbox` reuse the existing rule, with the CP fraction from the config. A lung with 1 or 2 rows is refused, before and after resampling. The same holds for a lung whose four zones don't add up to it (my addition). With the CP fraction 0.15 that happens only at 1 and 2 rows, but at 0.25 also at 5 rows. Existing callers get the same results as before.
- **R8 Rows.** Nine rows per image: masks at C01 size, 1-based row-major RLE, inclusive boxes, prefixed ids. They pass the C07 schema, and T2.A1 can read them.
- **R9 One reason per image.** The first reason that applies counts:
  - *no rows:* (1) patient not in the split, (2) no CheXmask row, (3) duplicate id with different content, (4) image size 0 in C01, (5) invalid mask size, (6) mask shape does not match the image, (7) malformed RLE, (8) mask missing, (9) lung too small to split;
  - *nine rows, but not usable:* (10) lung mask empty or not given, (11) heart mask empty or not given, (12) RCA missing or invalid, (13) low mask quality.
  - **Images with usable zones + all reason counts = non-test frontal images.** Test images are counted separately. The run stops if the sum is wrong.
  - **Local list (KVS, 27 Dec 2026):** one line with image id and reason for each film that is not usable, next to the shards. The number of lines equals the sum of the reasons. The run prints only the path and this number.
  - **Counted only, not a reason:** films where the centre of the right lung does not lie left of the centre of the left lung. The CP rule takes the outer half from the side name, so a mirrored mask would put CP on the inner side. No row changes.
- **R10 Coverage.** The run prints "usable zones" against the 95% bar, and "has zones" beside it.

**Run**

- **R11 Shards.** Stopping and resuming, running a shard again, and 1 or 2 workers all give identical rows. Changed inputs are refused. A file gets its final name only when it is complete. A shard that cannot be read stops the run with its number and what to do (KVS, 27 Dec 2026).
- **R12 `zones.parquet`.** Built shard by shard under the conditions of answer Q3: `write_table` and `read_table` for every shard, one row group per shard, and a check for duplicate keys across all shards.
- **R13 Split hash.** Every shard and C07 carry it. Our code stops if it differs from the current split when it reads one of them back.
- **R14 Real and invented runs.** Synthetic runs refuse to write under `data/processed/`. Real runs refuse invented ids. Messages show counts and column names, never ids.
  - Open runs accept only the id prefix `nih:` and refuse every other one, also `mimic:`. So a MIMIC file can't go through the open config by mistake.
  - Every run writes a run record. Real and open NIH runs write it to `data/interim/t2b1/runs/`, because git tracks `runs/registry.csv`. Synthetic runs started by the tests write to temporary folders only.
  - No run writes into `data/processed/devrun_nih/` or over one of its input files.

**Checks of the zones**

- **R15 Overlay figure.** 5 x 5 films, drawn with the config seed from the non-test films that have zones. Only these images are opened. Titles show a number and the quality. A local file links numbers to image ids. Real runs write both to a git-ignored folder under `data/interim/`. If an image file is missing, its panel stays empty, the figure says so, and the case is counted. No other film is drawn instead.
- **R16 IoU table.** For gold and for silver: nine zone rows and four information rows (the two regions of RUZ and of LUZ alone).
  - Each row has the median and the count for `quality_ok` images and for all images, the number of empty zones and the number of missing boxes.
  - Only the `quality_ok` median of the nine zone rows can set the below-bar flag. A row without images has no median, no flag and a reason.
  - Gold rows say "not computed, decision pending".
  - The output says that silver boxes are automatic, so silver IoU compares two automatic methods.
- **R17 Box reader.** It uses the `original_*` fields and converts both boxes to one convention first. RUZ and LUZ use the smallest box around both regions, and need both.
  - Silver: the image id is taken from the file name, and files of test patients are never opened. If the names do not fit the pattern, the script stops.
  - Gold: closed by its own flag (default false) and the test lock. If no image id in the file belongs to a film of the run, the script stops.
  - Boxes are cut at the image edge, and a box without area counts as missing (approved by KVS, 27 Dec 2026).

**Around it**

- **R18 Benchmark.** Time and peak memory per image on invented masks of about 3000 x 2500, projected to 240,000 images and compared with the 12-hour limit for the planned number of workers.
- **R19 Open NIH check.** For films in both files, the rows equal those of `scripts/devrun_nih.py` (the RCA may differ by rounding, at most 1e-12), and the number left out equals the number of test films. Our rows go to `data/processed/t2b1_nih/`; the file of `devrun_nih.py` is only read.
- **R20 Guide and git.** `docs/t2b1_runs.md` covers the Kaggle steps and the real run. It names the input paths that `devrun_nih.py` expects, and compares the SHA-256 of `ChestX-Ray8.csv` with PhysioNet's before the file is used. Outputs of the real run are git-ignored.

## 2. Tests

All masks are new and invented: uneven outlines, a lung in two pieces, a heart that overlaps a lung, lungs that touch the image edge, and plain rectangles for values worked out by hand. The environment variable `ZONE_TEST_SEEDS` adds seeds to the fixed ones. "-" means that nothing is random.

| For | Planted or varied | Seeds |
|---|---|---|
| R1 | Each needed column missing once; the message has no row content; a CP fraction of 0 and of 1/3 is refused | - |
| R1, positions | Compared with pandas: rows on one line, over several lines and mixed; Windows and Linux line endings; a duplicate id; a last row without a line ending. Rows cut inside the number array and after it, in the middle and at the end: error. A position that leads to another row: stop, no id in the message. Another SHA-256: stop | 6123 |
| R2 | Test films with a mask that would fail if it were read; the counts; `include_test: true` without the lock | 6101 |
| R3 | Odd length, `nan`, `1.0 3`, start 0, `-3 2`, length 0 and below, run past the end; then random valid masks with one error added | 6102, 6103 |
| R4 | 0.7 exactly, just below 0.7, 0, 1, -0.1, 1.2, text, infinity, empty | - |
| R5 | Plain size change (up and down), ratio just below and just above the tolerance, mask rotated by 90 degrees; after resampling the size is C01 rows x cols and only 0 and 1 occur | 6104 |
| R6 | A file where all shapes fit, one with exchanged height and width, one just below and one just above the limit; no mask is decoded before the stop. **90% square films, all others exchanged: must stop.** Only square films: "no information", and the run goes on. Films that are almost square | 6105, 6120 |
| R7 | Lung heights 1, 2, 3 and 4, both sides, widths of 1 and more, random uneven masks: the four zones never overlap and add up to the lung. A lung with 5 rows and the CP fraction 0.25 is refused. Old callers against stored results | 6106, 6107 |
| R8 | Schema; hand-worked boxes; a film with known descriptors through `descriptors_from_zones` | 6108 |
| R9, R10 | A small set of films with **every** reason planted a known number of times, some films with two problems, one and two empty cells; coverage and every count equal the planted numbers. One mirrored and one normal film: count 1, rows unchanged | 6109, 6110, 6121 |
| R11 | Stop after one shard and resume; run one shard again; 1 and 2 workers; changed config, mask file, C01, split or code | 6111 |
| R12 | The same table through `write_table`: equal rows, column types and `cxr.*` metadata; `read_table` accepts the file; row groups = shards; the same key in two shards; a shard whose RCA values are all empty | 6112 |
| R13 | C07 and a shard with another hash, and with none | - |
| R14 | Forbidden output paths, invented ids in a real run, any prefix but `nih:` in an open run; planted ids are searched in all output and error messages. **A run with the real config, invented inputs and temporary paths leaves `runs/registry.csv` unchanged**, and the paths written in the real and NIH configs are git-ignored. Outputs inside `data/processed/devrun_nih/` are refused, and a file there stays unchanged | 6113 |
| R15 | The same seed gives the same films, another seed gives others; fewer than 25 films; the list of opened files; no id in the titles; a missing image file leaves its panel empty and is counted | 6114, 6115, 6122 |
| R16 | Hand-worked IoU: identical 1.0, partial, none, touching, and inclusive against half-open (1.0, and 0.81 without conversion). `quality_ok` and all images with different medians; a median of exactly 0.5; a row without images | 6116 |
| R17 | Files of test patients that would fail if opened; one of two regions missing; a box outside the image; names without an id; gold with flag and lock in all four combinations | 6117 |
| R18 | Smoke test with at most 5 images on the PC. The benchmark itself runs on Kaggle | 6118 |
| R19 | The comparison on invented tables that are equal, and with one changed row | 6119 |
| R20 | `git check-ignore` for every output path of the real config; the guide names only files and config keys that exist, and the SHA-256 in the guide equals the one in the NIH config | - |

The existing test files named in the task stay unchanged and must pass.

## 3. Guardrails

| Must never happen | How the code prevents it |
|---|---|
| A test film or gold box is read without permission | R2, R17: config flag and `CXR_UNLOCK_TEST`; every unlock is logged |
| Ids, images or tables from credentialed data reach git or a chat | R14, R15 and R20: counts only, git-ignored folders |
| A missing or empty zone looks like a normal zone | R9: `area_px` 0 and a counted reason. T2.B2 makes no feature for it (`KNOWN_ISSUES.md`) |
| A wrong mask is used without notice | R3, R5, R6 and R9 |
| The zone rule changes because of the IoU | R16 only reports. Only silver may lead to a decision |

No change to `contracts/`, `io.py`, `runs.py`, `configs/shared/zones.yaml`, Saad's files, `scripts/t0b1_devkit.py` or `scripts/devrun_nih.py`. No new dependency.

## 4. When the task is accepted

| Criterion from the card | Shown now on invented data | Developer only |
|---|---|---|
| A. Zones for at least 95% of frontal images, or the shortfall explained | R9, R10: all planted reasons are found | the MIMIC numbers |
| B. Overlays look plausible to both developers | R15: the figure is made | KVS looks at the open NIH overlays. KVS and Saad judge the MIMIC overlays |
| C. IoU table complete | R16, R17: hand-worked values match | the silver rows, and the gold rows after a decision. **Not met while gold is pending** |

Also developer only: the Kaggle runs (whole test suite, R18, R19) and the real run with its size check (R6).

## 5. Do the answers fit together?

Yes, I found no conflict. These points needed care:

1. **The hash check (Q1) and the NIH check (R19).** `devrun_nih.py` writes its C07 without a split hash, so our own check would refuse it. That file is used only as a reference in the comparison, never as our C07.
2. **The shape rule has a limit.** It cannot see a square mask that was rotated, or a mask that was mirrored or turned upside down.
   - A mirrored mask is found by the count in R9.
   - For the other two, the overlays are the only check. The same holds for a film that is mirrored itself, if CheXmask named the lungs by their position in the image.
3. **Exchanged height and width in the MIMIC file: not found.** CheXmask's public `back_mimic.py` reads `height, width = pad_row["width"], pad_row["height"]`, so the released file could have had them exchanged. KVS's check shows that they are right as stated (section 6). R5 and R6 stay, because they check every film against C01.

## 6. Checked so far, and still open

**Settled by KVS's own check (27 Dec 2026)** on the first 200 MB of the open `MIMIC-CXR-JPG.csv`, on KVS's PC. The agent did not open the file. The check compares the contour points in `Landmarks` with `Height` and `Width` and prints counts only.

- **ID column:** `dicom_id`. All columns: `dicom_id`, `Dice RCA (Mean)`, `Dice RCA (Max)`, `Landmarks`, `Left Lung`, `Right Lung`, `Heart`, `Height`, `Width`.
- **Sizes: right as stated.** Rows read 3742, skipped 1, square 115, not square 3627.

| Reading of the sizes | Films with points outside the image | Chest off centre |
|---|---|---|
| as stated | 52 (1.4%) | 0.025 |
| exchanged | 1420 (39.2%) | 0.086 |

- **The check can tell the two cases apart.** On invented files made the way of `back_mimic.py`, it pointed to "exchanged", with and without a black border (seed 6201, 400 films each).
- **Limits.** It covers about 1.5% of the file, and it looks at the points, not at the mask codes or at C01. If a few films such as the 52 are exchanged after all, R5 refuses them one by one.

**Still open**

| Point | What public sources say |
|---|---|
| How an empty mask is written | CheXmask's code writes an empty text, which fits your answer to Q2; the page does not say |
| Silver file names | `<image id>_SceneGraph.json` in the code of another project (`ttanida/rgrg`). The dataset page names the id only inside the file |
| Is `x2, y2` inclusive? | Not stated. It is a config setting; the `width` fields in the file can settle it |
| Columns of the gold box file | Not stated |
| Sources for the open NIH check | Two public Hugging Face datasets hold the files (execution plan, section 6). For `ChestX-Ray8.csv`, the SHA-256 shown there equals PhysioNet's; the guide checks the downloaded file. **Settled on Kaggle, 28 Dec 2026:** the SHA-256 of the downloaded file is right, and `images_001.zip` holds 4,999 images in `images/` |

## 7. Drafts for `DECISIONS.md`

Approved by KVS on 28 Dec 2026 and entered as D-T2B1-1 to D-T2B1-5. Number 4 is open.

1. Test films are left out of C07 until G-P4, and C07 carries the split hash (Q1).
2. The 95% bar is judged on usable zones (Q2).
3. The last step of `zones.parquet` does not use `write_table` (Q3).
4. Gold boxes are pending; only silver may lead to a new zone rule (Q4).
5. A mask with another shape gives no rows (change 1 to Part 2).
