# T2.B1 Requirement Verification Questions

Anatomical zones from CheXmask (S3) and zone validation. The T1.B2 version of this file is kept as `t1-b2-requirement-verification-questions.md`.

Status: all six questions were answered by KVS on 26 Dec 2026, and Part 2 is agreed with three changes. The exact words are in `GUIDE_docs/audit.md`.

**Words used here**

- **RCA:** CheXmask's own estimate of how good a mask is, from 0 to 1.
- **Has zones:** both lungs and the heart have at least one pixel.
- **Usable zones:** has zones, and `quality_ok` is True (RCA of at least 0.7).
- **Shortfall:** the frontal images without usable zones. Each one gets exactly one reason.
- **IoU:** overlap of two boxes, from 0 (none) to 1 (identical).
- **Gold and silver boxes:** gold boxes were drawn by hand for 500 patients. Silver boxes were made automatically.
- **Below-bar flag:** the mark in `zone_iou.csv` for a zone with a median IoU below 0.5.

**Sources:** the quotes were checked on 26 Dec 2026 in main2.pdf, main3.pdf and the code at `8f9ac07`. Measurements use invented masks only.

## Part 1. Questions

### Q1. Are films of test patients left out of C07 until G-P4?

**Based on**

- main3.pdf, section 2, rule 5: "Nothing touches test patients until the pre-registration is locked (gate G-P4), except to count them."
- main3.pdf, card T4.B3: "Preparing truth (zones, mapping) is allowed before G-P4; computing any metric is not."
- main3.pdf, section 4: "Every table that depends on the split carries the split hash in its Parquet metadata."
- `configs/shared/n1.yaml`, line 12: `include_test: false    # stays false until G-P4 (D-T1B1-2)`

**Options**

- A. **(Recommended)** Leave them out and only count them, as T1.B1 does. `include_test` is false in the config, and true also needs `CXR_UNLOCK_TEST`. Coverage is measured on the non-test frontal images. C07 is made again at G-P4. *Reason: it follows rule 5, and apart from the gold boxes (Q4) nothing in this task needs test films before G-P4.*
- B. Include them from the start. This needs the test lock open now and a new decision entry.
- C. Leave them out, except the MS-CXR and ImaGenome gold patients that T4.B3 needs. This also needs a decision entry now, before T4.B3 has begun.
- D. Make their zones now, but in a second file behind the lock. No reader uses it, and it touches test patients just like B.
- Other (please describe).

**What A means**

- C07 then depends on the split. The script passes the split hash to `write_table`, which stores it in the file, and writes it into the run record. The contract does not change.
- **`read_table` does not check this hash for C07.** The schema has `"split_dependent": false`, and `src/cxr/shared/io.py`, line 114, checks only `if c.split_dependent:`. I tried it: a file with hash `aaa`, read with the current hash `bbb`, gave its 9 rows and no error. If the split ever changes, an old C07 is not refused.
- T4.B3 needs no exception now. `include_test: true` would open all test patients, not only the ones T4.B3 needs, so T4.B3 must settle how to limit that.

[Answer]: A. Our own code compares the split hash of C07 with the current split (`read_metadata`) whenever it reads C07 or a shard back, and stops if it differs.

### Q2. When does an image count as having zones, and what is written for an empty lung or heart?

**Based on**

- main2.pdf, section 4.3: "Images whose mask quality (RCA mean Dice) is below 0.7 are flagged and excluded from training, and their zones are reported as unavailable."
- main3.pdf, card T2.B1: "quality_ok = rca_dice >= 0.7", and zones for at least 95% "of frontal images or the shortfall explained".
- `src/cxr/shared/zones.py`, line 101: `quality_ok = bool(rca_dice is not None and rca_dice >= rca_dice_threshold)`. Empty masks play no part in it.

**Options**

- A. **(Recommended)** Report both numbers. The 95% bar is judged on **usable zones**, and "has zones" is shown beside it. "Low mask quality" is one of the shortfall reasons; those images keep nine rows with `quality_ok` False. A readable mask with an empty lung or heart also keeps nine rows, with `area_px` 0 for the empty zones. A missing or malformed mask gets no rows. *Reason: it follows main2.pdf, keeps the card's rule for `quality_ok`, and loses no information.*
- B. Count as in A, but an image with an empty lung or heart gets no rows.
- C. Count as in A, but set `quality_ok` to False for all nine rows if a lung or the heart is empty. This differs from the card, so it needs a decision entry.
- D. Rows as in A, but judge the 95% bar on "has zones". Images with a low RCA then count as covered, although main2.pdf calls their zones unavailable.
- Other (please describe).

**What each option means for later code,** for a film with an empty heart and a good RCA:

| | A and D | B | C |
|---|---|---|---|
| Rows in C07 | nine, `CS` with `area_px` 0 | none | nine, all `quality_ok` False |
| F5: is the `CS` zone usable for `src/cxr/paper2/pairs.py`, line 114? | **yes, wrongly** | no | no |
| F6: reason given by T2.A1 | "heart mask is empty" | "no zones" | "mask quality" |
| Lung descriptors of that film | kept | lost | lost |

With an empty lung, T2.A1 says "a lung mask is empty" under A and D.

**What A leaves open:** three readers of Paper 2 look only at `quality_ok`: `pairs.py`, `graph_build.py` and `inputs.py`. They would use an empty zone as if it were normal. These are Saad's files, so I don't change them. I would add a note for Saad in `KNOWN_ISSUES.md` (readers should also require `area_px > 0`), and the run would print how many such zones exist.

**Please confirm: what an empty cell means.** An empty mask and an empty RLE cell look the same in the file: `encode_rle` writes `''` for an empty mask, and the strict check allows no run of length 0. My proposal for A:

- One or two empty cells: those structures are empty. Reason "empty lung" or "empty heart", nine rows.
- All three cells empty: the mask is missing. Own reason, no rows.

How CheXmask itself writes an empty mask is NOT VERIFIED.

[Answer]: A. Confirmed: one or two empty cells give nine rows; three empty cells mean the mask is missing and give no rows. The reasons are called "lung mask empty or not given" and "heart mask empty or not given", because we cannot tell the two apart. Safeguard: T2.B2 makes no feature for a zone with `area_px` 0. The note for Saad is then only about the counts in T3.A1 and T3.A3, and blocks nothing.

### Q3. How is C07 stored, if one file needs about 16 GB in memory?

**Based on**

- `src/cxr/shared/io.py`: `write_table` turns one whole table into one file (line 93), and `read_table` loads the whole file (line 122: `df = pd.read_parquet(path)`).
- `configs/shared/acquisition.yaml`: `zones: data/processed/zones/zones.parquet`. All readers expect this one file.
- main3.pdf, section 3.1: the approved machine has "32 GB RAM".

**Measured on invented masks, projected to 240,000 images**

| | Per image | 240,000 images |
|---|---|---|
| On disk | 44.8 KB | about 11 GB |
| Table in memory | 68.6 KB | about 16.5 GB |
| **Highest memory while T2.A1 reads the file** | about 3.4 times the table | **about 56 GB** |

I measured the last row by reading files of 1,000 and 3,000 invented images the way `scripts/t2a1_acquisition.py` does. Both gave about the same factor. The projection is an estimate.

**Options**

- A. **(Recommended)** Each shard is a valid C07 file, written with `write_table`. `zones.parquet` is then built shard by shard, with the same metadata and a check for duplicate keys. *Reason: our own run then needs memory for one shard only, and the readers find the file they expect.*
- B. Collect everything in memory and call `write_table` once. Simple, but it needs well over 16.5 GB.
- C. Keep only the shards, without `zones.parquet`. All readers and their configs would have to change.
- D. As A, but wait with this step until Saad and you have decided how the readers get C07 in smaller parts.
- Other (please describe).

**Said plainly**

- The last step of A **does not use `write_table`**, because that function needs the whole table at once. This is an exception to your rule 2, and your answer decides it. A test will show that the result equals a file from `write_table`.
- A solves the writing, not the reading. At about 56 GB, **T2.A1 would not fit into 32 GB**. The Paper 2 scripts for T3 and T4 read the whole file too, although the code I checked (`pairs.py`, `graph_build.py`, `inputs.py`) uses only `quality_ok`. Changing that means changing `io.py` or Saad's scripts, so it is a point for Saad before the real run. It does not block our code.

[Answer]: A. The last step may skip `write_table`; this exception to rule 2 is approved for this step only. Conditions: every shard is written with `write_table` and read back with `read_table`; one row group per shard; duplicate keys are checked across all shards; the file gets its final name only when complete; a test compares it with a file from `write_table`. The 56 GB for T2.A1 (a projection) is a point for Saad before the real run.

### Q4. What happens with the gold boxes, which belong to test patients?

**Based on: three lines that conflict**

- main3.pdf, card T2.B1: "IoU of zone bounding box with mapped ImaGenome boxes on gold and silver".
- main3.pdf, section 2, rule 5: "Nothing touches test patients until the pre-registration is locked (gate G-P4), except to count them." Section 5.2 puts every ImaGenome gold patient into the test split.
- main3.pdf, gate G-P2, which comes before G-P4: "Must see: zone overlays and IoU".

D-T1B2-1 does not solve this. It opens the gold patients' reports "for the T1.B2 validation only", and names their images as not opened.

**Options**

- A. **(Recommended)** Use silver boxes of non-test patients only. The gold rows are in the table and say "not computed, decision pending". Only silver may lead to a new zone rule. *Reason: if zones were re-specified because of gold results, the zone rule would be tuned on test patients.*
- B. Ask Saad and the mentor now for a decision entry that opens gold for this one table. Silver alone still decides about a new zone rule.
- C. Decide now that gold waits until G-P4. The rows then say "after G-P4", and G-P2 sees silver only.
- D. Open gold, and let gold and silver both decide about a new zone rule. Not advised, because of the reason under A.
- Other (please describe).

**What A means**

- The IoU table is not complete in the sense of the card until the gold decision. Criterion C stays "not met yet".
- The gold decision needs Saad, and the mentor as for D-T1B2-1. It blocks only the gold rows, not the code.
- That decision has to cover two things: opening the boxes, and making zones for these 1,000 films, because Q1 leaves them out of C07.

[Answer]: A. The reader for gold boxes is built and tested on invented boxes. It stays closed by its own config flag (default false) and the test lock. How the gold films get zones is part of the later decision, which is needed before gate G-P2. For silver, the image id is used to leave out test patients before a box file is opened.

### Q5. Two ImaGenome regions belong to RUZ, and two to LUZ. Which box is compared?

**Based on**

- main2.pdf, section 4.3: IoU "between each zone's bounding box and the corresponding Chest ImaGenome box(es)". It expects several boxes, but does not say how to combine them.
- `configs/shared/zones.yaml`, lines 329 and 330: `right upper lung zone: RUZ` and `right apical zone: RUZ    # top of the upper third`. Lines 334 and 335 are the same for the left side.

**Options**

- A. **(Recommended)** Compare with the smallest box around both. Add an information row for each region alone, which decides nothing. If one of the two boxes is missing, the image is left out of the main row and counted. *Reason: our zone is the whole upper third, so both regions together are the fair counterpart.*
- B. Compare with the "upper lung zone" box only.
- C. Compute the IoU with each box and take the better one. This makes the result look better than it is.
- D. Compare with the exact area covered by the two boxes, without the corners between them. This is no longer an IoU of two boxes.
- Other (please describe).

[Answer]: A. The information rows never get a below-bar flag. A row with no images has no median, no flag and a stated reason.

### Q6. Which images decide the below-bar flag?

**Based on** main2.pdf, section 4.3: images with an RCA below 0.7 have zones that "are reported as unavailable", and "zones with median IoU below 0.5 are re-specified before use".

**Options**

- A. **(Recommended)** Images with `quality_ok` decide. The median over all images is shown beside it, with counts for both. *Reason: only these zones are used later, so the zone rule should be judged on them.*
- B. All images decide, and the median over the `quality_ok` images is shown beside it.
- C. A zone is flagged if either of the two medians is below 0.5.
- D. Use only the `quality_ok` images, and do not show the other median.
- Other (please describe).

In every option, an image enters the median of a zone only if the zone is not empty and has a reference box. Empty zones and missing boxes are counted in their own columns.

[Answer]: A.

## Part 2. Assumptions

Agreed by KVS on 26 Dec 2026, with three changes: see the rows marked "changed" (two of them also change the order of the reasons). "KVS" means KVS's first message of that day about these questions; "mine" means that I proposed it.

| Topic | How it is handled | From |
|---|---|---|
| Tiny lungs | `split_lung_zones` stays unchanged for existing callers. `make_zones` refuses a lung that is less than 3 rows high, before and after resampling. The image gets no rows and the reason "lung too small to split". Checked for heights 1 to 3,000: only 1 and 2 count pixels twice | KVS |
| Tests for tiny lungs | Heights 1, 2, 3 and 4, both sides, widths of 1 and more, and random uneven masks with a new seed | KVS |
| A lung with no pixels | It counts as empty (Q2), not as too small | mine |
| Strict RLE check | Refuses an odd number of values, values that are not integers, starts below 1 (also negative ones such as `-3 2`), lengths below 1, and runs outside Height x Width | KVS |
| CP fraction | It comes from the config, 0.15. The config accepts only values above 0 and below 1/3, because a larger CP would reach into the middle third | mine |
| Order of the reasons (changed) | The first one that applies counts: patient not in the split; no CheXmask row; duplicate id with different content; image size 0 in C01; invalid mask size; mask shape does not match the image; malformed RLE; mask missing; lung too small to split; lung mask empty or not given; heart mask empty or not given; RCA missing or invalid; low mask quality | KVS |
| Duplicate ids | Identical rows are used once and counted. Rows that differ give no zones, because we cannot know which one is right | mine |
| Patient not in the split | No rows and an own reason. `read_table` removes only patients that are known to be in test, so an unknown patient would slip through | mine |
| Different shape (changed) | If mask and image differ in width/height ratio by more than the tolerance, no rows are written, with the reason "mask shape does not match the image". The same shape at another size is resampled and counted. The tolerance is in the config, TO VALIDATE | KVS |
| RCA (changed) | A value that is not a number, or is outside 0 to 1, is treated like a missing one: `rca_dice` empty, `quality_ok` False. The two cases are counted separately | KVS |
| An empty zone in a lung that is not empty | Possible: an invented right lung with a medial tip gave `RCP` 0 pixels. The image still "has zones", and the case is counted | mine |
| Overlay figure (changed) | 25 films drawn with the config seed from the non-test films that have zones, whatever their quality. Titles show a number and the quality, never an id. A small local file in the same git-ignored folder links each number to its image id | KVS |
| Open NIH check | `devrun_nih.py` also makes zones for test patients, our script does not. The rows are compared for the films that are in both, and the number left out must equal the number of test films | mine |
| Run time limit | 12 hours in total, with the planned number of workers on the target machine. At the speeds measured so far, 240,000 images need 89 hours on one core at this PC's speed, or 24 hours at 0.36 s per image. Without any loss from sharing the work, that is at least 8 or 2 workers | KVS |
| Speed | No faster code for now. The Kaggle benchmark decides. If it is over the limit, I propose a faster way with identical rows and wait for your approval | KVS |

## Part 3. Not verified

These points can only be checked with the files or on the sites. Each gets a config entry or a check that stops with a clear message.

1. The name of the ID column in `MIMIC-CXR-JPG.csv`.
2. How CheXmask writes an empty mask.
3. The file layout and id fields of the ImaGenome silver and gold boxes, and whether `x2, y2` are inclusive.
4. The names and folder layouts of the Kaggle datasets for the open NIH check.

## Part 4. Notes to write later

Not written yet. They go into `KNOWN_ISSUES.md` with the code.

1. `include_test: true` would open all test patients, not only the MS-CXR and gold ones. T4.B3 must settle how to limit that.
2. main3.pdf, section 3.1, says "every other step runs on CPU in minutes to an hour". This does not hold for the zones at the speed measured so far.
3. For Saad, if you agree: readers of C07 should also require `area_px > 0` (Q2), and reading the whole file needs more memory than the planned 32 GB (Q3).
