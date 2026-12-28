# T2.B1 Code Generation Plan: Anatomical Zones from CheXmask and Zone Validation

Status: approved by KVS on 27 Dec 2026, with six changes (steps 1.8, 1.11, 1.13, 1.14, 2.8 and `KNOWN_ISSUES.md`; worked in below). R1 to R20 are in `GUIDE_docs/discover/requirements/requirements.md`, the files and jobs in `GUIDE_docs/discover/plans/execution-plan.md` (approved 27 Dec 2026).

**How each step works:** I write the tests and see them fail, write the code, run the command of the step, and tick the box. A step is done when its tests pass and ruff is clean; "Done when" names what comes on top. After two failed fixes I stop and look for the cause again. If a decision is missing, I stop and ask.

**Place:** every AGENT step runs on [LOCAL PC], on branch `t2-b1-zones`, with invented data only. Tests write to temporary folders only. `python` means `.\.venv\Scripts\python.exe`; section 9 has the settings to type first.

## 1. Functions

### In `src/cxr/shared/zones.py`

```python
def make_zones(dicom_id: str, right_lung: np.ndarray, left_lung: np.ndarray, heart: np.ndarray,
               rca_dice: float | None, rca_dice_threshold: float, cp_fraction: float) -> list[dict]

def zone_bbox(mask: np.ndarray) -> list[int]

class LungTooSmallError(ValueError)      # the message holds no id
```

| `make_zones` | Meaning | Unit |
|---|---|---|
| `dicom_id` | image id with prefix, copied into the rows | - |
| `right_lung`, `left_lung`, `heart` | 2D masks of the patient's right lung, left lung and heart, all with the same shape (image rows, image columns); above 0 means inside | pixels |
| `rca_dice` | mask quality, or None if missing or invalid | 0 to 1 |
| `rca_dice_threshold` | `quality_ok` is True from this value on | 0 to 1 |
| `cp_fraction` | height of the CP zone as a share of the lung height; no default, it comes from the config | above 0, below 1/3 |
| **returns** | nine C07 rows in the order RUZ, RMZ, RLZ, RCP, LUZ, LMZ, LLZ, LCP, CS | `area_px` in pixels, `mask_rle` 1-based and row-major |
| **raises** | `LungTooSmallError` for a lung with 1 or 2 rows, or if the four zones of a lung don't add up to it. `ValueError` if the shapes differ. An empty lung is allowed and gives zones with `area_px` 0 | - |

| `zone_bbox` | Meaning | Unit |
|---|---|---|
| `mask` | 2D mask of one zone; above 0 means inside | pixels |
| **returns** | `[x0, y0, x1, y1]`: x to the right, y down, both from 0, **last pixel included**. `[0, 0, 0, 0]` if the mask is empty; `area_px` tells this apart from a single pixel in the corner | pixels |

`split_lung_zones` and `structures_to_zones` get `cp_fraction: float = 0.15` as an optional last argument. Nothing else changes for their callers.

### In `src/cxr/shared/chexmask.py`

| Function | Input -> output |
|---|---|
| `index_rows(path, columns, wanted)` | The CSV and the ids that are allowed -> the column positions (`layout`), the number of rows, and for each id the start and length of its rows (bytes), height and width (pixels), and a hash of the row content |
| `read_row(path, start, length, expected_id, layout)` | One row -> its fields. Stops if the row is cut off or holds another id |
| `check_rle(text, shape)` | RLE text and (rows, columns) -> nothing, or an error with the kind of problem |
| `read_rca(text)` | Text -> (value or None, "missing", "invalid" or None) |
| `same_shape(a, b, tolerance)` | Two sizes (rows, columns) -> True or False |
| `size_check(films, index, settings)` | Counts of section 3, and "pass", "stop" or "no information" |
| `table_reasons(films, index, settings)` | Reasons 1 to 6 for each film |
| `resize_mask(mask, shape)` | Nearest neighbour -> mask with the C01 size |
| `film_rows(fields, film, settings)` | One film -> nine rows, or a reason of 7 to 9; for films with rows also reasons 10 to 13 and the notes to count |
| `make_shard(job)` | Up to 1,000 films -> their table, written with the split hash, and reasons and counts. This is what a worker process runs |
| `read_zones(path, current_split)` | A C07 file or shard -> its table. Stops if its split hash is missing or another one |

### In `src/cxr/shared/zone_checks.py` (Unit 2)

| Function | Input -> output |
|---|---|
| `half_open(box, inclusive)` | Box in pixels -> the same box with the end not included |
| `iou(a, b)` | Two half-open boxes -> 0 to 1 |
| `read_silver(...)`, `read_gold(...)` | Boxes in original image pixels, for the allowed films only |
| `iou_table(zones, boxes, bar)` | The table of section 4 |
| `pick_films(ids, n, seed)`, `draw_overlay(...)` | The 25 films, the figure and the local file with number and id |
| `compare_zones(ours, reference)` | Two C07 tables -> counts of equal and different rows, by column |

## 2. Config keys and start values

| Key | Real: `configs/shared/chexmask_zones.yaml` | NIH: `configs/devrun/nih_zones.yaml` | Synthetic: `configs/shared/chexmask_zones_synthetic.yaml` |
|---|---|---|---|
| `run_type` | `real` | `open` | `synthetic` |
| `seed`, `paper`, `experiment` | 0, `shared`, `T2.B1` | 0, `shared`, `T2.B1-devrun-nih` | 0, `shared`, `T2.B1-synthetic` |
| `dataset` | CheXmask 1.0.0 | CheXmask 1.0.0 | invented 1 |
| `images` (C01) | `data/processed/manifest/images.parquet` | `data/processed/devrun_nih/images.parquet` | `data/interim/t2b1_synthetic/images.parquet` |
| `split` (C05) | `data/processed/split/split.parquet` | `data/processed/devrun_nih/split.parquet` | `data/interim/t2b1_synthetic/split.parquet` |
| `chexmask` | `data/raw/chexmask/MIMIC-CXR-JPG.csv` | `data/raw/chexmask_v1/ChestX-Ray8.csv` | `data/interim/t2b1_synthetic/chexmask.csv` |
| `chexmask_sha256` | PhysioNet's value | PhysioNet's value | `null`, and the output says "not checked" |
| `columns.id` | `dicom_id` | `Image Index` | `dicom_id` |
| `id_prefix`, `id_suffix` | `mimic:`, none | `nih:`, `.png` | `syn:`, none |
| `include_test` | false | false | false |
| `runs_dir` | `data/interim/t2b1/runs` | `data/interim/t2b1/runs` | `data/interim/t2b1_synthetic/runs` |
| `shard_dir` | `data/interim/t2b1/shards` | `data/interim/t2b1/nih_shards` | `data/interim/t2b1_synthetic/shards` |
| `out` (C07) | `data/processed/zones/zones.parquet` | `data/processed/t2b1_nih/zones.parquet` | `data/interim/t2b1_synthetic/zones.parquet` |
| `shard_size`, `workers` | 1000, 8 | 500, 4 | 20, 2 |
| `settings.max_misfit` | 0.05 | 0.05 | 0.50, because many problems are planted |
| `overlay.images_root` (Unit 2) | `data/raw/mimic-cxr-jpg`, NOT VERIFIED | `data/interim/nih/images` | `data/interim/t2b1_synthetic/xrays` |
| `overlay.fig`, `overlay.ids` | `overlay.png`, `overlay_ids.csv` in `data/interim/t2b1/` | `nih_overlay.png`, `nih_overlay_ids.csv` in the same folder | the same names in `data/interim/t2b1_synthetic/` |
| `iou.out` (Unit 2) | `reports/tables/zone_iou.csv` | no `iou` part: there are no boxes for NIH | `data/interim/t2b1_synthetic/zone_iou.csv` |
| `iou.silver`, `iou.gold` | box files, NOT VERIFIED | - | invented box files |
| `benchmark` (Unit 2) | - | - | 60 films of 3000 x 2500; 1, 2 and 4 workers; target 240,000 films, 12 hours, 8 workers |

**The same in all three:**
- The other `columns`: `Right Lung`, `Left Lung`, `Heart`, `Height`, `Width`, `Dice RCA (Mean)`.
- `settings`: `rca_min` 0.7, `cp_fraction` 0.15, `shape_tolerance` 0.01 (TO VALIDATE), `coverage_bar` 0.95. The limit `max_misfit` is TO VALIDATE too.
- `overlay.n_films` 25, `iou.bar` 0.5 (TO VALIDATE), `iou.open_gold` false, `iou.box_end_included` false (NOT VERIFIED).

Workers and the parts `overlay`, `iou` and `benchmark` don't count in the fingerprint. With `workers: 1` no extra process is started, so the tests can list every file that is opened.

## 3. What a run prints

Counts only, never an id.

| Group | Counters |
|---|---|
| Films | `n_test_left_out`, `n_frontal` (frontal films that are not in test) |
| Size check | `n_sizes_checked`, `n_fit`, `n_fit_exchanged`, `n_fit_neither`, `n_square`, and the result |
| CheXmask file | `n_rows_in_file`, `n_duplicates_same` (used once), SHA-256 "as expected" or "not checked" |
| Coverage | `n_usable` and its share against the bar of 95%, `n_has_zones` and its share |
| Reasons, no rows | `patient_not_in_split`, `no_chexmask_row`, `duplicates_differ`, `image_size_zero`, `mask_size_invalid`, `shape_mismatch`, `rle_malformed`, `mask_missing`, `lung_too_small` |
| Reasons, nine rows | `lung_empty_or_not_given`, `heart_empty_or_not_given`, `rca_missing_or_invalid`, `low_quality` |
| Sum | `n_usable` + all reasons = `n_frontal`, or the run stops |
| Counted only | `n_resampled`, `n_mirrored`, `n_rca_missing`, `n_rca_invalid`, `n_films_with_empty_zone` (a zone with 0 pixels in a lung that is not empty) |
| Run | `n_shards`, `n_shards_reused`, `workers`, `seconds`, `films_per_second` |
| List | `without_usable_zones`: path and number of lines |
| Unit 2 | `n_overlay_films`, `n_overlay_images_missing`, `n_overlay_images_unusable` (unreadable, or another size than in C01); for the IoU table the number of zones below the bar, or "skipped" |

## 4. Columns of `zone_iou.csv`

26 rows: for gold and for silver nine zone rows and four information rows.

| Column | Content |
|---|---|
| `box_set` | `gold` or `silver` |
| `zone` | RUZ to CS |
| `row_type` | `zone`, or `info` for one region of RUZ or LUZ alone |
| `regions` | the ImaGenome regions behind the box |
| `median_iou`, `n_images` | only images with `quality_ok` |
| `median_iou_all`, `n_images_all` | all images |
| `n_empty_zone` | images where our zone has `area_px` 0 |
| `n_missing_box` | images without a reference box, or with a box without area |
| `iou_bar` | 0.5, from the config |
| `below_bar` | true if `median_iou` is below the bar; empty for `info` rows and for rows without a median |
| `reason` | why there is no median, for example "not computed, decision pending" for gold |

An image enters a median only if the zone is not empty and the box exists.

## 5. Unit 1: masks to C07

- [x] **1.1 AGENT: invented data** (used by R1 to R14; seed 6109)
  - Files: `tests/unit/test_chexmask.py`, then `tests/synthetic_zones.py`, `configs/shared/chexmask_zones_synthetic.yaml`
  - Tests: C01 and C05 pass their contracts; every reason is planted the stated number of times; the four special mask forms occur (uneven outline, lung in two pieces, heart over lung, lung at the image edge); the same seed gives the same files.
  - Command: `python -m pytest tests/unit/test_chexmask.py -k invented`
- [x] **1.2 AGENT: today's results** (R7; seed 6107)
  - File: `tests/fixtures/zones/old_rows.json`, with 12 invented films and the rows of today's `zones.py`. The commit of that `zones.py` is noted in the file
  - Command: `git diff --stat src/cxr/shared/zones.py`
  - Done when: the file is written and the command prints nothing, so `zones.py` was still unchanged.
- [x] **1.3 AGENT: `make_zones` and `zone_bbox`** (R7, R8; seeds 6106, 6107)
  - Files: `tests/unit/test_make_zones.py`, then `src/cxr/shared/zones.py`
  - Tests: a film worked out by hand, with **the CP zone on the outer side of each lung** and exact boxes; heights 1 to 4 on both sides; widths from 1; 5 rows with the fraction 0.25; the zones add up to the lung; old callers give the stored rows; the file still imports only numpy.
  - Command: `python -m pytest tests/unit/test_make_zones.py tests/unit/test_zones.py`
  - Done when: `tests/unit/test_zones.py` also passes, unchanged.
- [x] **1.4 AGENT: row positions** (R1; seed 6123)
  - Files: `tests/unit/test_chexmask.py`, then `src/cxr/shared/chexmask.py`
  - Tests, compared with pandas: rows on one line, over several lines and mixed; Windows and Linux line endings; a duplicate id; a last row without a line ending.
  - Tests for errors: a row cut inside the number array and after it, in the middle and at the end of the file; a missing column; a position that leads to another row. No message holds an id or row content.
  - Command: `python -m pytest tests/unit/test_chexmask.py -k positions`
- [x] **1.5 AGENT: RLE check and RCA** (R3, R4; seeds 6102, 6103)
  - Files: the same two
  - Tests: every malformed form of the requirements; a run that ends exactly at the last pixel is allowed; random valid masks with one error added; RCA 0.7, just below, 0, 1, -0.1, 1.2, text, infinity, empty.
  - Command: `python -m pytest tests/unit/test_chexmask.py -k "rle or rca"`
- [x] **1.6 AGENT: shapes and size check** (R5, R6; seeds 6104, 6105, 6120)
  - Files: the same two
  - Tests: plain size change up and down; a ratio just below and just above the tolerance; a mask rotated by 90 degrees; 90% square films with all others exchanged must stop; only square films give "no information".
  - Command: `python -m pytest tests/unit/test_chexmask.py -k shapes`
- [x] **1.7 AGENT: one film, one shard** (R8, R9; seeds 6110, 6121)
  - Files: the same two
  - Tests: each reason alone, and films with two problems, where the first reason counts; one, two and three empty cells; identical and different duplicates; one mirrored and one normal film with unchanged rows; the rows pass C07.
  - Command: `python -m pytest tests/unit/test_chexmask.py -k films`
- [x] **1.8 AGENT: the script, refusals and run record** (R1, R2, R14; seeds 6101, 6113)
  - Files: `tests/integration/test_t2b1_zones.py`, then `scripts/t2b1_zones.py`
  - Tests for test films: their masks would fail if they were read, but the run passes and counts them; `include_test: true` without the lock stops.
  - Tests for the run record: the real config with invented inputs and temporary paths leaves `runs/registry.csv` unchanged. The test runs in a temporary folder, where a forgotten `runs_dir` would go unnoticed, so it also checks that no `runs/` folder appears there.
  - Tests for open runs: `run_type: open` takes only the prefix `nih:`. `mimic:` and every other prefix are refused, in the config and in C01, and so is a missing SHA-256.
  - Tests for refusals: another SHA-256; an output inside `data/processed/devrun_nih/`, where an existing file stays unchanged; an output that is also an input; a synthetic run into `data/processed/`; invented ids in a real run. All output is searched for planted ids.
  - Command: `python -m pytest tests/integration/test_t2b1_zones.py -k refusals`
- [x] **1.9 AGENT: shards and workers** (R11; seed 6111)
  - Files: the same two
  - Tests: stop after one shard and continue; make one shard again; 1 and 2 workers give the same rows; another config, mask file, C01, split or code is refused; no unfinished file keeps its final name.
  - Command: `python -m pytest tests/integration/test_t2b1_zones.py -k shards`
- [x] **1.10 AGENT: `zones.parquet`** (R12, R13; seed 6112)
  - Files: the same two
  - Tests: equal rows, column types and `cxr.*` metadata compared with `write_table`; `read_table` accepts the file; one row group per shard; the same key in two shards stops; a shard with only empty RCA values; another split hash, and none.
  - Command: `python -m pytest tests/integration/test_t2b1_zones.py -k parquet`
- [x] **1.11 AGENT: coverage and all counts** (R6, R8 to R10; seeds 6108, 6109)
  - Files: the same two
  - Tests: every printed count equals the planted number; the sum is right; a wrong sum stops; the size check stops before any mask is decoded; `descriptors_from_zones` of T2.A1 gives the known values of an invented film.
  - **A film worked out by hand, from the CheXmask file to C07:** two lungs that clearly differ in size, with the expected `area_px` and box of all nine zones. If the values and the zone rule disagree, I stop and show KVS; the numbers are not adjusted.
  - Command: `python -m pytest tests/integration/test_t2b1_zones.py -k planted`
- [x] **1.12 AGENT: real config and `docs/t2_inputs.md`** (R1, R8, R14; nothing random)
  - Files: `tests/integration/test_t2b1_zones.py`, then `configs/shared/chexmask_zones.yaml`, `docs/t2_inputs.md` (one line: boxes include the last pixel)
  - Tests: the config loads; every path that it writes is git-ignored and outside `runs/`; its values are those of section 2.
  - Command: `python -m pytest tests/integration/test_t2b1_zones.py -k configs`
- [x] **1.13 AGENT: deliberate errors** (table below)
  - Method: I copy the code and tests to a temporary folder outside the repository, check that the copy itself is tested, change one thing, and run the tests there. Never in the project.
  - All new test files run only for the unchanged copy. For each wrong change I run only the files that should find it, one at a time: `python -m pytest -x <file>`
  - If all changes together take more than 15 minutes, I report the time so far, and the rest runs in Unit 2 on Kaggle.
  - Done when: the unchanged copy passes, and at least one test fails for every wrong change. If a change is not found, I add a test first and run all changes again.
- [x] **1.14 AGENT: close Unit 1, then stop** (new seeds 6131 to 6134)
  - Files: `tests/unit/test_chexmask.py`, `tests/integration/test_t2b1_zones.py`
  - New variations: films wider than tall, masks at half and double size, more films with two problems. Smoke test with 5 invented films of 3000 x 2500; it reports the time per film and the peak memory.
  - Commands: the three new test files of Unit 1, the four existing ones, ruff, and the synthetic run (section 9).
  - **The report shows:** the failing first run and the passing run of each new test file with pytest's summary line; ruff; **the printed counts next to the planted counts**; the table of deliberate errors.
- [x] **1.15 KVS [LOCAL PC]:** read the report, run the commands of section 9 if you like, and approve Unit 1.
- [x] **1.16 AGENT: commit 2**, after the approval. Update audit and state, run the key check, show the staged files, commit. No push.
  - Key check: `git diff --cached --name-only | xargs grep -lsE "AIza[0-9A-Za-z_-]{30}|lsv2_[a-z]{2}_"` prints nothing.

**Deliberate errors in Unit 1**

| # | Wrong change | File |
|---|---|---|
| 1 | CP on the inner side of the lung | `zones.py` |
| 2 | Box one pixel too large | `zones.py` |
| 3 | RLE starts read as 0-based | `zones.py` |
| 4 | `quality_ok` only above 0.7, not at 0.7 | `zones.py` |
| 5 | Test filter removed | `scripts/t2b1_zones.py` |
| 6 | Run record without `runs_dir` | `scripts/t2b1_zones.py` |
| 7 | Id not checked after reading by position | `chexmask.py` |
| 8 | Cut-off rows accepted | `chexmask.py` |
| 9 | Square films counted in the 5% | `chexmask.py` |
| 10 | Shape rule removed, so a rotated mask is resampled | `chexmask.py` |
| 11 | First of two different duplicates used | `chexmask.py` |
| 12a | Right and left lung exchanged when the zones are named | `zones.py` |
| 12b | Right and left lung exchanged when the columns are read | `chexmask.py` |
| 13 | Height and Width exchanged when the row is read | `chexmask.py` |

**Why this check is needed:** I tried errors 1 to 4 and a CP fraction of 0.25 on a copy of today's `zones.py`. `tests/unit/test_zones.py` and `tests/unit/test_devkit.py` found only number 3. With each of the other four they still said `14 passed`.

## 6. Unit 2: checks, benchmark and guide

**Three changes to Unit 1 first (KVS, 27 Dec 2026, with the approval of Unit 1):**

- [x] **B1 AGENT: faster `make_zones` with identical rows** (R7; seeds 6161 to 6164)
  - Files: `tests/unit/test_make_zones.py`, then `src/cxr/shared/zones.py`. Only `make_zones` changes, with two private helpers.
  - Each structure is cut to its own box, `split_lung_zones` works on that part, and boxes and RLE starts are moved back. Runs that touch over the end of a row are joined.
  - Tests: rows equal to `structures_to_zones` on 726 random films and 3 films of 3000 x 2500; time and memory before and after on the same 5 films.
- [x] **B2 AGENT: list of films without usable zones** (R9, R11; seeds 6165, 6166)
  - Files: `tests/integration/test_t2b1_zones.py`, then `src/cxr/shared/chexmask.py`, `scripts/t2b1_zones.py`.
  - `without_usable_zones.csv` in `shard_dir`: one line "image id,reason" per film, for all 13 reasons, without a header. The number of lines must equal the sum of the reasons, or the run stops. The reasons of a shard are kept in its note, so the list is complete after a stop.
- [x] **B3 AGENT: damaged shard** (R11; seeds 6167, and 6171 to 6174 after a fix)
  - Files: `tests/integration/test_t2b1_zones.py`, then `scripts/t2b1_zones.py`.
  - The message names the shard number and its two files, and says that only this shard is made anew.

- [x] **2.1 AGENT: invented X-rays and boxes** (used by R15 to R17; seeds 6114, 6117)
  - Files: `tests/unit/test_zone_checks.py`, then `tests/synthetic_zones.py`
  - Tests: images have the C01 size; silver files are named like `<image id>_SceneGraph.json`; the gold file covers only test patients; the same seed gives the same files.
  - Command: `python -m pytest tests/unit/test_zone_checks.py -k invented`
- [x] **2.2 AGENT: IoU and the table** (R16; seed 6116)
  - Files: `tests/unit/test_zone_checks.py`, then `src/cxr/shared/zone_checks.py`
  - Tests, worked out by hand: identical 1.0, partial, none, touching; `[0, 0, 9, 9]` against `[0, 0, 10, 10]` is 1.0; a median of exactly 0.5 has no flag; different medians for `quality_ok` and all images; empty zones, missing boxes and rows without images; 26 rows with the columns of section 4.
  - Command: `python -m pytest tests/unit/test_zone_checks.py -k iou`
- [x] **2.3 AGENT: box readers** (R17; seed 6117)
  - Files: the same two
  - Tests: silver files of test patients would fail if they were opened; names without an id stop; only the `original_*` fields are used; RUZ and LUZ need both regions; boxes are cut at the image edge; gold with flag and lock in all four combinations.
  - Command: `python -m pytest tests/unit/test_zone_checks.py -k boxes`
- [x] **2.4 AGENT: overlay figure** (R15; seeds 6114, 6115, 6122)
  - Files: the same two
  - Tests: the same seed gives the same films and another seed gives others; fewer than 25 films; only the drawn images are opened; no id in the titles; a missing image leaves its panel empty, is counted and named in the figure, and no other film is drawn.
  - Command: `python -m pytest tests/unit/test_zone_checks.py -k overlay`
- [x] **2.5 AGENT: figure and table in the script** (R14 to R17; seed 6115)
  - Files: `tests/integration/test_t2b1_checks.py`, then `scripts/t2b1_zones.py`
  - Tests: figure, local id file and table from start to end; "skipped" without images or boxes; the note that silver boxes are automatic; changed figure settings continue with the old shards; no id in the output.
  - Command: `python -m pytest tests/integration/test_t2b1_checks.py -k script`
- [x] **2.6 AGENT: benchmark** (R18; seed 6118)
  - Files: `tests/integration/test_t2b1_checks.py`, then `scripts/t2b1_open_checks.py`
  - Tests: at most 5 films; the output holds time and peak memory per film, C07 size on disk and in memory, the projection to 240,000 films, and "within the limit" or "above the limit".
  - Command: `python -m pytest tests/integration/test_t2b1_checks.py -k benchmark`
- [x] **2.7 AGENT: comparison for NIH** (R19; seed 6119)
  - Files: `tests/unit/test_zone_checks.py`, `tests/integration/test_t2b1_checks.py`, then `src/cxr/shared/zone_checks.py`, `scripts/t2b1_open_checks.py`, `configs/devrun/nih_zones.yaml`
  - Tests: equal tables; one changed value in each column; a missing film; the number left out against the number of test films; the reference file stays unchanged.
  - Command: `python -m pytest tests/unit/test_zone_checks.py tests/integration/test_t2b1_checks.py -k comparison`
- [x] **2.8 AGENT: guide and git-ignore** (R20; nothing random)
  - Files: `tests/integration/test_t2b1_checks.py`, then `.gitignore`, `docs/t2b1_runs.md`
  - Tests: every output of the real and NIH configs is git-ignored; the guide names only files and config keys that exist; its SHA-256 equals the one in the NIH config.
  - Guide: numbered Kaggle cells (commit hash, machine limits, download of single files, SHA-256, suite, benchmark, both NIH scripts), then the real run and what may leave the college machine. It also tells KVS to enter dataset, version, download date and SHA-256 in `docs/datasets.md` (main3.pdf, section 3.4).
  - Command: `python -m pytest tests/integration/test_t2b1_checks.py -k guide`
- [x] **2.9 AGENT: notes and drafts**
  - Files: `KNOWN_ISSUES.md`. The five drafts for `DECISIONS.md` go into the report, not into the file, until KVS approves the wording.
  - Command: `git diff --stat DECISIONS.md`
  - Done when: the command prints nothing.
- [x] **2.10 AGENT: deliberate errors** (table below)
  - Method, time limit and "done" as in 1.13.
  - Command, in each copy: `python -m pytest tests/unit/test_zone_checks.py tests/integration/test_t2b1_checks.py`
- [x] **2.11 AGENT: close Unit 2, then stop** (new seeds 6141 to 6144)
  - Files: `tests/unit/test_zone_checks.py`, `tests/integration/test_t2b1_checks.py`
  - New variations: boxes partly outside the image, odd image sizes, other shard sizes.
  - Commands: the five new test files, the four existing ones, ruff, and the synthetic run (section 9).
  - The report shows the same parts as in Unit 1, and also the figure and the IoU table from invented data.
- [x] **2.12 KVS [LOCAL PC]:** look at the report, the figure and the guide, and approve Unit 2.
- [x] **F1 to F4 AGENT: the four fixes of the approval** (KVS, 28 Dec 2026; seeds 6171, 6172, 6175, 6176, 7412)
  - F1 `compare_zones`: the RCA may differ by rounding, at most 1e-12. F2 the test with another CheXmask file.
    F3 the number of files in cell 9 of the guide. F4 `read_gold` stops if no image id matches.
- [x] **2.13 AGENT: commit 3**, after the approval. No push.
  - Key check: `git diff --cached --name-only | xargs grep -lsE "AIza[0-9A-Za-z_-]{30}|lsv2_[a-z]{2}_"` prints nothing.

**Deliberate errors in Unit 2**

| # | Wrong change | File |
|---|---|---|
| 1 | IoU without converting the boxes | `zone_checks.py` |
| 2 | Below-bar flag also at exactly 0.5 | `zone_checks.py` |
| 3 | Empty zones enter the median as 0 | `zone_checks.py` |
| 4 | One region is enough for RUZ | `zone_checks.py` |
| 5 | Silver files of test patients opened | `zone_checks.py` |
| 6 | Gold opened without its flag | `scripts/t2b1_zones.py` |
| 7 | Another film drawn when an image is missing | `zone_checks.py` |
| 8 | Comparison ignores `mask_rle` | `zone_checks.py` |
| 9 | Runs that touch at the image edge are not joined (KVS, 27 Dec 2026) | `zones.py` |
| 5b, 10, 11 | Added by me: silver files of test patients opened after the unlock; the list without the reasons 1 to 6; a damaged shard with the raw message | `scripts/t2b1_zones.py` |
| 12, 13 | With the four fixes (KVS, 28 Dec 2026): RCA tolerance 1e-3; no error if no gold id matches | `zone_checks.py` |

## 7. KVS's runs after Unit 2

Exact cells and commands come with `docs/t2b1_runs.md` in step 2.8.

- [x] **3.1 KVS [LOCAL PC]:** push the branch.
- [x] **3.2 KVS [KAGGLE]:** set up the notebook, print the commit hash, download the three files, compare the SHA-256.
- [x] **3.3 KVS [KAGGLE]:** run the whole test suite with `ZONE_TEST_SEEDS` set to 6151 to 6154. (Done in two cells: the five files of T2.B1 with these seeds, then the whole suite with the fixed seeds.)
- [x] **3.4 KVS [KAGGLE]:** run the benchmark.
- [x] **3.5 KVS [KAGGLE]:** run `scripts/devrun_nih.py`, then our script, then the comparison.
- [x] **3.6 KVS [LOCAL PC]:** look at the NIH overlays and paste the outputs back.
- [x] **3.7 AGENT [LOCAL PC]:** compare the outputs with R18 and R19, and record them with the commit hash. If a run fails, I find the cause before I change anything; fixes get new seeds from 6181 on.

## 8. Finish

- [x] **4.1 AGENT [LOCAL PC]:** every criterion with PASS or FAIL and its evidence, the developer-only list, audit and state, key check, staged files. The Kaggle results need one more commit of documents; I ask for it here.
- [x] **4.2 KVS [LOCAL PC]:** approve the wording for `DECISIONS.md` and the last commit.
- [ ] **4.3 KVS [COLLEGE MACHINE], later:** the real run, with `docs/t2b1_runs.md`.
- [ ] **4.4 KVS and Saad [COLLEGE MACHINE], later:** judge the MIMIC overlays.

## 9. Commands

```powershell
# from the repository folder
$env:PYTHONPATH="src"; $env:MPLBACKEND="Agg"
$py = ".\.venv\Scripts\python.exe"

& $py -m pytest tests/unit/test_make_zones.py                   # Unit 1
& $py -m pytest tests/unit/test_chexmask.py
& $py -m pytest tests/integration/test_t2b1_zones.py
& $py -m pytest tests/unit/test_zones.py tests/unit/test_devkit.py tests/unit/test_acquisition.py   # existing
& $py -m pytest tests/integration/test_t0b1_end_to_end.py
& $py -m ruff check src tests scripts

& $py -m tests.synthetic_zones data/interim/t2b1_synthetic      # invented inputs, then the synthetic run
& $py scripts/t2b1_zones.py --config configs/shared/chexmask_zones_synthetic.yaml

& $py -m pytest tests/unit/test_zone_checks.py                  # Unit 2
& $py -m pytest tests/integration/test_t2b1_checks.py

$env:ZONE_TEST_SEEDS="7 8 9"                                    # adds seeds; afterwards: Remove-Item Env:ZONE_TEST_SEEDS
```

On this PC I run at most two test files at the same time.

## 10. Open risks

1. **Speed.** The real run may need 3 to 12 hours with 8 workers. Step 3.4 decides. If it is too slow, I propose a faster way with identical rows and wait.
2. **Windows and Linux.** Worker processes start in the same way on both systems, but the first Linux run is on Kaggle.
3. **Silver boxes.** If the real file names don't hold the image id, the reader stops and needs a decision.
4. **Two square cases stay invisible:** a square mask that was rotated, and a mask that is upside down. Only the overlays can show them.
