# T2.B2 Requirement Verification Questions

RAD-DINO zone features (S3, contract C08). The T2.B1 version of this file is kept as `t2-b1-requirement-verification-questions.md`.

Status: answered by KVS on 2026-12-29: A to Q1 to Q6, with conditions. The requirements are in `requirements.md`.

**Words used here**

- **Patch:** RAD-DINO cuts the 518 x 518 image into 37 x 37 squares of 14 x 14 pixels. It gives one vector of 768 numbers per square.
- **CLS:** one more vector of 768 numbers, for the whole image.
- **Zone weight:** how much of a patch a zone covers, from 0 to 1.
- **Visible share:** the part of a zone that is left after the centre crop, from 0 to 1.
- **Backend:** the library that resizes the image, Pillow ("pil") or torchvision.
- **Shard:** one part of the images, saved on its own, so that a stopped run can continue.
- **Extra:** a list of optional packages in `pyproject.toml`. `dev` is one already.
- **float32, float16:** numbers stored with about 7 and about 3 correct digits.

**Sources:** the quotes were checked on 2026-12-29 in main2.pdf, main3.pdf and the code at `ece1fd0`. All measurements use invented
masks and images. Nothing was installed, and `pyproject.toml` and `uv.lock` are unchanged.

## Part 1. Questions

### Q1. Which packages and which backend?

**Based on**

- main3.pdf, section 3.2, lists transformers and torchvision as mandatory. `environment.yml` names both without a version.
- `pyproject.toml` and `uv.lock` have neither. Pillow is in the lock only because matplotlib needs it.
- The authors' own package, rad-dino 0.1.1, uses the Pillow backend (`use_fast=False`).
- Trial on a copy of the lock file, with the extra of option A: `packages before 75, after 98; added 23; removed []; changed versions {}`.
  With torchvision it is 24.

**Options**

- A. **(Recommended)** A new extra, `encoder = ["transformers==5.27.1", "pillow==13.0.0"]`. Backend "pil", no torchvision.
  `.github/workflows/tests.yml` stays as it is. *Reason: it follows the authors' own package, changes no installed version, and touches
  nothing that Saad depends on.*
- B. Like A, but GitHub also installs the extra, so the workflow file changes to `.[dev,encoder]`. GitHub then compares our geometry with
  the real processor too. It installs with pip, not from the lock, so the other new packages can change at any time and break
  the tests for both developers.
- C. Put both packages into `dev`. The workflow file stays as it is, but every developer and GitHub install them. Same risk as B.
- D. Add torchvision and use its backend, as main3.pdf lists it. Its resizing gives slightly different pixels than the authors' package.
- Other (please describe).

**What A means**

- **GitHub checks** our geometry, weights, pooling, shards and resuming with a stand-in encoder. It **skips** the comparison with the real
  processor. That test runs on your PC and on Kaggle, and the guide says that it must not be skipped there.
- The script checks `processor.backend` after loading. On a machine with torchvision, transformers would otherwise take torchvision when
  no backend is named.
- NOT VERIFIED: that the processor loads without torchvision. I read this in the source code. The first test after the installation
  shows it.
- The draft for `DECISIONS.md` is in Part 3.

[Answer]: **A**, with conditions (KVS, 2026-12-29, own words):

> A. The processor loads with backend="pil" without torchvision: tried with transformers 5.27.1 and pillow 13.0.0, from a
> local folder with the published settings. When "torchvision" was named, it gave "pil" with only a warning. So the script
> compares processor.backend with the config and stops if they differ. Test both cases. A skipped comparison with the real
> processor must be visible in the test output, and it counts as a FAIL on Kaggle.

**Follows from it:** R1 and R4. This settles the point NOT VERIFIED above: KVS has loaded the processor without torchvision.

### Q2. What happens to a zone that the centre crop cuts?

**Based on**

- Card T2.B2: "with its own processor (shorter side 518, centre crop)".
- Worked out for a film of 3056 x 2544: it becomes 622 x 518, and the crop removes 52 rows at the top and 52 at the bottom, 16.7% in all.
  On a tall film this can hit the CP zones and the upper zones. On a wide film it can hit the outer parts of the lungs.

**Options**

- A. **(Recommended)** Keep the published processing and make the feature from the visible part. Store the visible share of every zone in a
  side table and count the cut zones. A minimum share is decided later, TO VALIDATE. *Reason: we have no evidence yet for a limit, and
  one can be set later without the GPU.*
- B. Set a minimum share now. Zones below it get no feature and their own reason. The number would be a guess, and changing it later means
  a new GPU run.
- C. Fill the film up to a square before resizing, so that nothing is cut. This departs from the card and from the published processing,
  and the lungs become smaller. It needs a decision entry.
- D. Embed two crops per film and combine them. Twice the GPU time, and also not the published processing.
- Other (please describe).

**What A means:** a zone with 2% visible gets a feature that looks like any other. Users of C08 only see the difference in the side table.
The scorer (T2.B3) is the first place where the minimum has to be settled.

[Answer]: **A**, with conditions (KVS, 2026-12-29, own words):

> A. The side table holds image ids, so it stays in a git-ignored folder. It has one row for every zone in C07 of the films
> in this run: dicom_id, zone, visible share, and the reason if there is no feature. Print how many zones are below a few
> visible shares, by zone name, so that T2.B3 can choose the minimum from numbers. Add "minimum visible share, TO VALIDATE"
> to KNOWN_ISSUES.md as a point that T2.B3 must settle.

**Follows from it:** R12. The point for `KNOWN_ISSUES.md` is entered there (section T2.B2).

### Q3. Do films with `quality_ok` false get features?

**Based on**

- main2.pdf, section 4.3: images with an RCA below 0.7 "are flagged and excluded from training, and their zones are reported as
  unavailable". RCA is CheXmask's own estimate of mask quality.
- Card T2.B2: "Every image with zones has features."
- **This is a conflict:** "unavailable" could also mean that such zones get no feature.
- **`FeatureStore` does not know `quality_ok`.** It returns a vector for every row in the index and gives no warning.
- `build_pair_table` (`src/cxr/paper2/inputs.py`) keeps only pairs with a score on both films. Without a feature there is no score, so the
  pair disappears without being counted. With a score, `src/cxr/paper2/decide.py` marks it "indeterminate" with the reason `mask_failure`.

**Who has to filter, and what happens if they forget**

| User of C08 | Has to do | If forgotten |
|---|---|---|
| T2.B3, scorer (KVS, not written) | train and calibrate on `quality_ok` rows only; still give scores for the others | the frozen scorer learns from wrong zones, in both papers |
| T3.B1, bank (KVS, not written) | only `quality_ok` rows in the bank and as queries | neighbours come from wrong zones, and the result on H1.4 is wrong |
| T4.A3, B2.4 (Saad, written) | train and set thresholds on `mask_ok` rows only | **it does forget:** `scripts/t4a3_b24.py`, lines 114 and 118, check only that features exist. Its decisions are safe, its training is not |
| T4.B3 and T6.B2 (KVS, not written) | report such zones as unavailable | metrics include zones that main2.pdf excludes |

Nobody would notice a missing filter: there is no error, only slightly wrong numbers.

**Options**

- A. **(Recommended)** Yes, for every zone with `area_px` above 0. Users filter with `quality_ok` from C07. The table above goes into
  `KNOWN_ISSUES.md`, and Saad gets the point about T4.A3. *Reason: Paper 2 can then report such pairs as "indeterminate" instead of losing
  them, and a new RCA limit needs no GPU run.*
- B. No features for them, with the reason `low_quality`. Nobody can forget the filter. But Paper 2 loses these pairs without counting them,
  and a new RCA limit means a new GPU run.
- C. Like A, and the side table of Q2 also holds a copy of `quality_ok`. Users find both warnings in one place, but the copy can become
  outdated if C07 is made again.
- Other (please describe).

For scale: 23 of the 1,548 NIH films (1.5%) have `quality_ok` false. For MIMIC the share is not known.

[Answer]: **A**, with conditions (KVS, 2026-12-29, own words):

> A. Your table is not complete. I found no check of mask_ok or quality_ok in scripts/t3a2_measure.py (E2.1),
> scripts/t4a1_reference.py (fit of the reference and the baselines) and scripts/t4a2_decision.py (calibration on cal_p2).
> They use these zones through the scores. Check this yourself, trace each path to the end, and add what you confirm to
> the table and to the points for Saad: "to be decided before the first real run of T3.A2, T4.A1, T4.A2 and T4.A3". It
> does not block this task. Do not change his files. My own T2.B3 and T3.B1 filter on quality_ok.

**Checked by the agent (2026-12-29):** confirmed. I followed each path in the code to the end and tried it on invented tables (seed 6241, 124 of 1,240
films with `quality_ok` false). These rows have to be added to the table above:

| User of the zones, through the scores | Has to do | What happens now |
|---|---|---|
| T3.A2, E2.1 (Saad, written) | leave out rows with a failed mask, or report them apart | no check, and no path to C07 in its config. 508 of 2,537 rows used have a failed mask |
| T4.A1, reference and B2.0 to B2.3 (Saad, written) | the same for fit and val | `mask_ok` is there but not used: 245 of 1,266 rows in fit, 147 of 631 in val |
| T4.A2, decision (Saad, written) | the same for cal_p2 | calibration without the check: 116 of 640 rows. Its decisions are safe |
| T4.A3, B2.4 (Saad, written) | see above | 330 of 1,800 training rows |

`scripts/t4_decide_test.py` and `scripts/t6a3_e26.py` use the same fits again. T4.A4 (`src/cxr/paper2/graph_build.py`) does leave these rows out.
No file of Saad was changed. **Follows from it:** R11, and section 7 of `requirements.md`.

### Q4. How is the whole C07 file read?

**Based on**

- `KNOWN_ISSUES.md`, section T2.B1: the table needs about 17 GB in memory for 240,000 films (projected on Kaggle).
- `scripts/t2b1_zones.py` writes one row group per shard, so about 240 parts of at most 9,000 rows. A row group is a part of a Parquet file
  that can be read alone.
- `read_table` always loads the whole file. Changing `src/cxr/shared/io.py` is excluded from this task.

**Options**

- A. **(Recommended)** Read one row group after the other, with the same checks as `read_zones`: contract name, split hash, and `validate`
  on every part. Two checks go across the parts: no film appears twice, and the ids are in order. This is an exception to "use
  `read_table`", like D-T2B1-3, and gets a decision entry. *Reason: by the projection, one part needs about 75 MB instead of 17 GB, and no
  check is lost.*
- B. Use `read_zones` as it is. No exception is needed, but about 17 GB are taken before the model is loaded.
- C. Read the ids first, then only the rows of the films in the current shard. Little memory, but the file is searched again for every shard.
- Other (please describe).

[Answer]: **A**, with conditions (KVS, 2026-12-29, own words):

> A. Also check that the number of rows read equals the number in the file's metadata. Every film must be in C01 and must
> not be a test patient in C05. A test film in C07 stops the run, with a count and no id.

**Follows from it:** R10.

### Q5. How is a mask turned into 37 x 37 weights?

**Based on**

- Card T2.B2: "Masks are transformed with the same resize and crop as the image, then area-downsampled to 37 x 37."
- main2.pdf, equation (1), uses "area-weighted" masks. Neither says how the mask is resized in the first step.

**Comparison** with the exact area shares, worked out in whole numbers; for seed 6213 with separately written code, so that the one-step
method is not checked against itself. Seeds 6211, 6212 and 6213: 21 invented films in seven sizes (3056 x 2544, 2544 x 3056, 1024 x 1024, 2777 x 2021, 1023 x 1537, 2021 x 2517, 401 x 333), 252 zones. "Very small" are
invented zones of 1 x 1, 3 x 2 and 6 x 9 pixels. All values are errors of a weight between 0 and 1.

| Method | CP: largest, mean | Very small: largest, mean | Other zones: largest, mean | Range | Zones lost |
|---|---|---|---|---|---|
| Area, exact, one step (seed 6213) | 0, 0 | 0, 0 | 0, 0 | 0 to 1 | 0 |
| Area, exact, by way of the 518 image | 0.00000007, 0.00000001 | 0.000000002, 0.0000000002 | 0.00000009, 0.00000001 | 0 to 1 | 0 |
| Area, Pillow's BOX filter | 0.033, 0.0031 | 0.021, 0.0016 | 0.045, 0.0021 | 0 to 1 | 0 |
| Nearest | 0.041, 0.0089 | 0.021, 0.0035 | 0.063, 0.0047 | 0 to 1 | **23 of 63 very small zones** |
| Bilinear | 0.0073, 0.0006 | 0.0046, 0.0003 | 0.011, 0.0003 | 0 to 1 | 0 |
| Bicubic, like the image | 0.0043, 0.0004 | 0.0034, 0.0003 | 0.0057, 0.0002 | **-0.005 to 1.005** | 0 |

- **For normal zones the choice matters little.** Every method places at least 98.7% of the weight on the right patches.
- **For very small zones it matters.** Bilinear puts up to 26% of the weight on wrong patches, and nearest loses some zones completely.

**Options**

- A. **(Recommended)** Exact area shares in one step: same new size and same crop offsets as the image, then the covered area of each patch
  straight from the original mask. *Reason: it has no error, and it is the fastest exact way (40 ms per zone on your PC, against 135 ms by
  way of the 518 image).*
- B. Bilinear with Pillow. A known function and small errors, but 58 ms per zone and less exact for very small zones.
- C. Nearest. As fast as A, but it can lose a zone.
- D. Pillow's BOX filter. It is called "area", but it counts whole pixels only, so it is not exact.
- Other (please describe).

**What A means:** the card names two steps and A does them in one. The result is the same (largest difference 0.00000009, from rounding).
The unit test of the card stays: it checks the weights against the image that the real processor returns.

[Answer]: **A**, with conditions (KVS, 2026-12-29, own words):

> A, with two conditions.
> - Cut each mask to its own box before the calculation, and move the result back. In a trial with 24 invented zones this
>   gave the same weights (largest difference 1e-15) in 3.4 ms instead of 27.8 ms. Without it, 40 ms per zone means about
>   24 core hours for 240,000 films. Test that both ways agree, also for a zone at the image edge.
> - Rows and columns have their own scale, because the new longer side is rounded down. Do not use one scale for both.
> Add the difference from the card's wording (one step instead of two, same result) to the drafts for DECISIONS.md.

**Checked by the agent:** both ways give the same weights. With cumulative sums (seed 6243, 27 zones of three films): 15.0 ms with the cut and 363 ms
without, difference 0. With matrices (seed 6242): 42.4 ms and 386 ms, largest difference 1.8e-15. So the cut helps a lot, but I did not reach 3.4 ms on
your PC, which was busy at the time. The time that counts is measured on Kaggle (R19). **Follows from it:** R6, R7 and the draft D-T2B2-2.

### Q6. What if re-running a shard is not bitwise equal?

**Based on**

- Card T2.B2: "bitwise in float16 on the same GPU, or max abs difference < 10^-3".
- float16 can only store certain values. The gap between two neighbours is 0.00098 for values from 1 to 2, and 0.00195 from 2 to 4.
- Test with seed 6231: two million values per range, each compared with itself plus 0.000001, both rounded to float16.

| Values | Differ after rounding | Largest difference | Limit 0.001 |
|---|---|---|---|
| 0 to 1 | 1.13% | 0.000488 | kept |
| 1 to 2 | 0.10% | 0.000977 | kept |
| 2 to 4 | 0.05% | 0.001953 | **broken** |
| 4 to 8 | 0.02% | 0.003906 | **broken** |

So a harmless difference of one millionth can break the second condition. How large RAD-DINO's values are is NOT VERIFIED.

*Added on 2026-12-29:* KVS measured it on Kaggle with 64 invented pictures (seed 9301), not with X-rays: 0.84% of the values are 2 or more, the largest is 6.45.
So bitwise equality stays the goal.

**Options**

- A. **(Recommended)** Aim for bitwise equality, with PyTorch's deterministic mode switched on. If Kaggle does not reach it, stop and show the
  differences in float32 before rounding and in float16 after it. You and Saad then decide. *Reason: the limit stays as it is, and you
  decide on real numbers.*
- B. Apply the limit to the float32 values before rounding. Sensible, but it changes the criterion, so it needs Saad and a decision entry now.
- C. Store float32 instead. Twice the disk space, and it breaks contract C08, which says float16.
- Other (please describe).

**What A means:** deterministic mode makes PyTorch use only calculations that repeat exactly, or stop with an error. Its cost in speed is
measured on Kaggle.

[Answer]: **A**, with conditions (KVS, 2026-12-29, own words):

> A. Print the versions, the GPU name, the attention implementation and the deterministic settings with the result. If the
> deterministic mode stops with an error, report it. Do not switch it off silently.

**Follows from it:** R18.

## Part 2. Assumptions

Agreed by KVS on 2026-12-29, with changes to 2 and 8 and the new number 10. The changed text is below.

1. **T0.B2 stays separate.** This task prints speed and memory on Kaggle. The college GPU is measured later.
2. **Criterion A** is read as "a feature or exactly one reason". Two numbers are reported: films with at least one feature, and zones with
   a feature. Beside them, and not as a failure: the frontal non-test films of C01 that have no rows in C07. *(Changed by KVS.)*
3. **Bit depth comes from the file itself,** not from `im.mode`. Pillow 13.0.0 opens 16-bit RGB, RGBA and grey-with-alpha PNGs as 8-bit
   without a warning; only plain 16-bit grey stays `I;16` (tested with seeds 6201 and 6202). For a JPG with 12 bits Pillow gives an error,
   so our reader looks at the file header first and reports "more than 8 bits", not "unreadable".
4. **Only JPG and PNG are read.** Any other file type counts as unreadable.
5. **One reason per image,** the first that applies: missing, unreadable, more than 8 bits, wrong size. All zones of such an image carry
   that reason. Otherwise a zone can be empty (`area_px` 0) or lie fully outside the crop.
6. **The model runs in float32.** The number type and the attention implementation are named in the config. transformers' default is `sdpa`;
   both are part of the fingerprint.
7. **CLS is stored with every zone of a film,** as equation (1) asks: 27,648 bytes per film with nine zones, about 6.6 GB for 240,000.
8. **On Kaggle** I expect 1,548 films and 13,932 rows, because these films have no empty zone and are square. *Evidence asked for by KVS,* from
   `data/interim/t2b1/kaggle/t2b1/runs/shared-T2.B1-devrun-nih-20261228-9a898b9-s0/metrics.json`: `"n_films_with_empty_zone": 0`. That number counts
   only empty zones of a lung that has a mask, so two more are needed: `"lung_empty_or_not_given": 0` and `"heart_empty_or_not_given": 0`.
   With `"n_with_rows": 1548` this gives 1,548 x 9 = 13,932.
9. **The header when test films are added at G-P4** is settled in the requirements, not here.
10. **Speed (new, KVS).** The full run may take at most 48 hours, on the slower of the two sides: reading and masks on the CPU, or the model on the GPU.

## Part 3. Drafts for `DECISIONS.md`

Moved to `requirements.md`, section 8: D-T2B2-1 to D-T2B2-5. They go into `DECISIONS.md` only at Finish, after KVS's approval.

## Part 4. Points for Saad (none blocks this task)

1. **Rows with a failed mask are used in T3.A2, T4.A1, T4.A2 and T4.A3** (Q3). To be decided before the first real run of T3.A2, T4.A1, T4.A2 and T4.A3.
   Details: `requirements.md`, section 7.
2. **T4.A3 records the checkpoint hash as the feature-cache hash** (line 108). This task defines a real feature-cache hash, which also changes
   when the zones or films change.
3. **Pretraining on MIMIC:** `docs/t2b2_note_pretraining.md`, a draft for Saad and the mentor.
