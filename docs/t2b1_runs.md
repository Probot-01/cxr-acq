# T2.B1: the Kaggle checks and the real run

For KVS. Part 1 runs on Kaggle with invented masks and open NIH files. Part 2 runs on the approved college machine with
MIMIC.

**Part 1 ran on 2026-12-28 on commit `9a898b9`, and all nine cells passed (section 1.5). Part 2 has not run.** The times at the
cells and in Part 2 are estimates.

- The zone script: `scripts/t2b1_zones.py`. The two open checks: `scripts/t2b1_open_checks.py`.
- What is decided: `GUIDE_docs/discover/requirements/t2-b1-requirements.md`.

## Part 1: Kaggle

**No MIMIC data goes to Kaggle.** This also holds for CheXmask's file for MIMIC: it is open, but it lists MIMIC image
ids. Cell 6 downloads three NIH files by their full names and nothing else.

### 1.1 Before you start

1. **[LOCAL PC]** Push the branch: `git push -u origin t2-b1-zones`. Write down the commit: `git rev-parse --short HEAD`.
2. **[KAGGLE]** New notebook. Settings on the right side:

| Setting | Value |
|---|---|
| Sharing | private |
| Accelerator | none (CPU) |
| Internet | on (Kaggle asks for a verified phone number) |
| Input data | none; the cells download everything |

Run the cells in order, in one session. If a cell stops with a red error, **don't go on**. Paste the last 30 lines back.
The only exception is cell 4. If the session ends, start again at cell 1.

### 1.2 Cells

**Cell 1. Get the code, show the commit and the machine.** About 1 minute.

```python
import os, shutil, subprocess

REPO = "/kaggle/working/cxr-acq"
PY = "/tmp/venv/bin/python"
ENV = {**os.environ, "PYTHONPATH": "src", "MPLBACKEND": "Agg", "UV_PROJECT_ENVIRONMENT": "/tmp/venv"}
ENV.pop("CXR_UNLOCK_TEST", None)

def run(command, folder=REPO, **more):
    """Run a command, show its output, and stop the cell if it fails."""
    p = subprocess.Popen(command, shell=True, cwd=folder, env={**ENV, **more}, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"the command stopped with exit code {p.returncode}")

shutil.rmtree(REPO, ignore_errors=True)
run(f"git clone -q -b t2-b1-zones https://github.com/Probot-01/cxr-acq.git {REPO}", folder="/kaggle/working")
run("git log -1 --format='commit %h, %ad: %s' --date=short")
run("nproc; free -g | head -2; df -h /kaggle/working /tmp")
```

*You should see:* the commit that you pushed, the number of cores, the memory and the free disk space.
*Paste back:* everything. If the commit is another one, stop: the push is missing.

**Cell 2. Install the pinned versions.** 3 to 10 minutes. They come from `uv.lock`, in their own folder, so Kaggle's
packages don't matter.

```python
run("pip install -q uv && uv sync --frozen --extra dev --python 3.12 -q")
run(f"{PY} -c 'import sys, numpy, pandas, pyarrow, matplotlib; "
    f"print(sys.version.split()[0], numpy.__version__, pandas.__version__, pyarrow.__version__, matplotlib.__version__)'")
```

*You should see:* `3.12.x 2.5.5 3.1.2 26.0.1 3.11.2`. Only the first number may differ in its last part.
*Paste back:* this line.

**Cell 3. The tests of T2.B1, with new seeds.** 10 to 25 minutes.

```python
run(f"{PY} -m pytest tests/unit/test_make_zones.py tests/unit/test_chexmask.py tests/unit/test_zone_checks.py "
    "tests/integration/test_t2b1_zones.py tests/integration/test_t2b1_checks.py --durations=5",
    ZONE_TEST_SEEDS="6151 6152 6153 6154")
```

*You should see:* a last line like `N passed in ...`, without `failed`.
*Paste back:* the last 15 lines.

**Cell 4. The whole test suite.** 10 to 30 minutes.

```python
run(f"{PY} -m pytest --durations=5")
```

*You should see:* `N passed`, perhaps with a few `skipped`.
*Paste back:* the last 15 lines. If only tests of other tasks fail (their names don't contain `t2b1`, `make_zones`,
`chexmask` or `zone_checks`), go on with cell 5.

**Cell 5. The benchmark: 60 invented films of 3000 x 2500.** 2 to 5 minutes.

```python
run(f"{PY} scripts/t2b1_open_checks.py benchmark")
```

*You should see:* seconds per film and peak memory for 1, 2 and 4 workers, `projected_hours`, and
`result: within the limit` or `result: above the limit`. The limit is 12 hours with 8 workers for 240,000 films.
*Paste back:* everything. With `above the limit`, the real run waits until we have found a faster way.

**Cell 6. Download three open NIH files and check them.** 5 to 15 minutes, 4.2 GB.

```python
import hashlib, zipfile
from pathlib import Path

HF = "https://huggingface.co/datasets"
FILES = {
    "data/raw/nih/images_001.zip": f"{HF}/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/images/images_001.zip",
    "data/raw/nih/Data_Entry_2017_v2020.csv":
        f"{HF}/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/Data_Entry_2017_v2020.csv",
    "data/raw/chexmask_v1/ChestX-Ray8.csv":
        f"{HF}/ming0100/chexmask/resolve/main/OriginalResolution/ChestX-Ray8.csv"}
for path, url in FILES.items():
    run(f"mkdir -p {Path(path).parent} && curl -sSfL --retry 3 -o {path} {url} && ls -l {path}")

EXPECTED = "48766ab0268235d63666bb2bacbd9f642b33fce7c1be40b9e1ecb381605545fa"
sha = hashlib.sha256()
with open(f"{REPO}/data/raw/chexmask_v1/ChestX-Ray8.csv", "rb") as f:
    while block := f.read(2**24):
        sha.update(block)
print("SHA-256 as expected:", sha.hexdigest() == EXPECTED)
print("PhysioNet's own line:")
run("curl -sS https://physionet.org/files/chexmask-cxr-segmentation-data/1.0.0/SHA256SUMS.txt | grep ChestX-Ray8")
names = zipfile.ZipFile(f"{REPO}/data/raw/nih/images_001.zip").namelist()
print("images in the folder images/:", sum(n.startswith("images/") and n.endswith(".png") for n in names))
```

*You should see:* sizes 2010553014, 9003499 and 2192460565; `SHA-256 as expected: True`; PhysioNet's line with the same
value; and `images in the folder images/: 4999`.
*Paste back:* everything.

- **If the SHA-256 is not as expected,** don't use the file. It is a community copy. Delete it, download it from PhysioNet
  and run cell 6 from `EXPECTED` on again:
  `run("rm data/raw/chexmask_v1/ChestX-Ray8.csv && curl -sSfL -o data/raw/chexmask_v1/ChestX-Ray8.csv https://physionet.org/files/chexmask-cxr-segmentation-data/1.0.0/OriginalResolution/ChestX-Ray8.csv")`
- **If it finds 0 images,** the zip has another inner folder. Stop and paste `print(names[:3])`.

**Cell 7. The older NIH script, whose zones we compare with.** 5 to 10 minutes.

```python
run(f"{PY} scripts/devrun_nih.py --devkit-src src")
```

*You should see:* `"subset_images": 2000`, `"subset_patients": 528`, `"zone_rows": 18000` and
`"quality_ok_images": 1971`, as in `docs/devrun_open_data.md`.
*Paste back:* everything.

**Cell 8. Our script on the same films, then the comparison.** 5 to 10 minutes.

```python
run(f"{PY} scripts/t2b1_zones.py --config configs/devrun/nih_zones.yaml")
run(f"{PY} scripts/t2b1_open_checks.py nih")
```

*You should see:*

- `chexmask_sha256: as expected`.
- `size_check: no information`. All NIH films are square, so this is right.
- `n_test_left_out` + `n_frontal` = 2000.
- `share_usable` near 0.98, and `reached`.
- `n_overlay_films: 25`, `n_overlay_images_missing: 0`, `n_overlay_images_unusable: 0`, `iou: skipped`.
- In the comparison: `n_left_out` equals `n_test_films`, every number under `different` is 0, and `result: equal`.
- `largest_rca_difference: 0.0`, or a value around 1e-16. That is rounding: the two scripts read the same text in two
  ways. Up to 1e-12 counts as equal; anything larger is counted under `different`, in the line `rca_dice`.

*Paste back:* everything.

**Cell 9. Pack the results.** Seconds.

```python
base = Path(REPO) / "data/interim"
files = [base / "t2b1/nih_overlay.png", base / "t2b1/nih_overlay_ids.csv",
         *(p for name in ("t2b1/runs", "t2b1_synthetic/runs") for p in (base / name).rglob("*") if p.is_file())]
with zipfile.ZipFile("/kaggle/working/t2b1_kaggle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, p.relative_to(base))
print(len(files), "files in t2b1_kaggle.zip")
```

*You should see:* `13 files in t2b1_kaggle.zip`: three files for each of the three runs (`config.yaml`, `env.json`,
`metrics.json`), one `registry.csv` in each of the two runs folders, the figure and its list. More files are normal if you
ran cell 5 or cell 8 twice.

Download `t2b1_kaggle.zip` (Output, `/kaggle/working`). On your PC, unzip it into `data/interim/t2b1/kaggle/`. Git
ignores this folder.

### 1.3 Look at the figure [LOCAL PC]

Open `data/interim/t2b1/kaggle/t2b1/nih_overlay.png`. For each of the 25 films:

1. The outlines follow the lungs and the heart.
2. RUZ, RMZ, RLZ and RCP lie on the **left side of the image**. That is the patient's right side.
3. RCP and LCP lie at the **outer** lower corners, not next to the heart.
4. Nothing is upside down or turned by 90 degrees.

*Paste back:* the numbers of the panels where something is wrong, and what. Not the figure.

### 1.4 Enter the dataset

main3.pdf, section 3.4, asks for the version, the date and the SHA-256 of every dataset. In `docs/datasets.md`, enter the
name, version, download date and SHA-256 of `ChestX-Ray8.csv`, and that it came from the copy `ming0100/chexmask`. For the
download of 2026-12-28 this is done.

### 1.5 Results of 2026-12-28

Run by KVS on commit `9a898b9`, with 4 cores, 31 GB of memory, Python 3.12.3 and pandas 3.1.2.

| Cell | Result |
|---|---|
| 3, tests of T2.B1 with seeds 6151 to 6154 | `1083 passed in 474.55s` |
| 4, whole test suite | `1937 passed in 819.07s` |
| 5, one film of 3000 x 2500 | 0.322 s with 1 worker, 0.337 s with 2, 0.468 s with 4; at most 334 MB per worker |
| 5, projected for 240,000 films | 3.98 hours with 8 workers (limit 12), 7.1 GB on disk, 17.4 GB for the whole table in memory |
| 6, three open files | sizes and SHA-256 as expected, 4999 images |
| 7, older NIH script | 2000 images, 528 patients, 18000 zone rows, 1971 images with `quality_ok` |
| 8, our script | 452 test films left out; 1525 of 1548 films usable (98.5%, bar 95%); the other 23 have low quality |
| 8, comparison | 13932 of 13932 rows equal, `largest_rca_difference: 0.0`, `result: equal` |
| 9, files | `13 files in t2b1_kaggle.zip` |
| Figure, section 1.3 | all 25 films plausible (KVS); two notes in `KNOWN_ISSUES.md`, section T2.B1 |

- **Square films only.** All NIH films are square and none was resampled. The size check and the resampling are therefore tested
  on invented films only.
- **The projection assumes that 8 workers are as fast per film as 4.** With 4 workers it is about 7.9 hours. It leaves out
  reading the CheXmask file, the figure and the IoU table.
- **`9a898b9-dirty` in the run records of cell 8** comes from cell 7, which overwrites two tracked files (a figure and a table of
  counts). The zone code was unchanged: its fingerprint in `metrics.json` equals that of the commit.
- The look at the NIH figure is evidence from open data. It does not replace the look at the MIMIC figure by both developers.

## Part 2: the real run on the college machine

Only after the machine is approved. Only KVS works there. The commands are for Linux.

### 2.1 Before you start

All of these must be true:

- [x] Part 1 is done, with `result: equal` and `result: within the limit` (2026-12-28, section 1.5).
- [ ] The branch is merged or checked out, and `git status` is clean.
- [ ] C01 (`data/processed/manifest/images.parquet`, T1.A1) and C05 (`data/processed/split/split.parquet`, T1.A2) are the
      real tables, and Saad has frozen the split hash.
- [ ] These files are there, downloaded with your own access. The last three paths are NOT VERIFIED; if they differ, change
      the key in `configs/shared/chexmask_zones.yaml` on this machine.

| File | Config key |
|---|---|
| CheXmask 1.0.0, folder OriginalResolution, the file for MIMIC-CXR-JPG | `chexmask` |
| MIMIC-CXR-JPG 2.1.0, images | `overlay.images_root` |
| Chest ImaGenome 1.0.0, silver scene graphs, unpacked, in a folder with nothing else in it | `iou.silver` |
| Chest ImaGenome 1.0.0, gold boxes. **They stay closed:** `iou.open_gold` is false until it is decided | `iou.gold` |

- [ ] At least 30 GB of free disk space.
- [ ] `docs/datasets.md` has the version, download date and SHA-256 of each file (main3.pdf, section 3.4).

If the images or the silver boxes are not there yet, write `overlay: null` or `iou: null`. The zones are made without
them. When the files are there, put the part back and run again: finished shards are used again.

```bash
cd <repository folder>
export PYTHONPATH=src MPLBACKEND=Agg
unset CXR_UNLOCK_TEST                       # this run never needs it
python -m pytest tests/unit/test_make_zones.py tests/unit/test_chexmask.py tests/unit/test_zone_checks.py
```

### 2.2 Settle two points about the silver boxes

The first command shows the form of the file names. Every longer piece of an id is replaced by `#`.

```bash
SILVER=data/raw/chest-imagenome/silver_dataset/scene_graph
ls $SILVER | sed -E 's/[0-9a-f]{4,}/#/g' | sort | uniq -c | sort -rn | head -5
```

*You should see:* one line, a number and `#-#-#-#-#_SceneGraph.json`. If the ending is another one, write it into
`iou.silver_suffix`. If there are more lines, move the other files out of the folder.

The second command opens the boxes of up to 200 films. Test patients are left out through C01 and C05. It prints counts
only.

```bash
python - <<'END'
import collections, json, pathlib
from cxr.shared.io import read_table
folder = pathlib.Path("data/raw/chest-imagenome/silver_dataset/scene_graph")
split = read_table("split", "data/processed/split/split.parquet")
images = read_table("images", "data/processed/manifest/images.parquet", split_df=split)      # no test patients
names = images.loc[images["is_frontal"], "dicom_id"].str.removeprefix("mimic:")
files = [p for n in names[:2000] if (p := folder / f"{n}_SceneGraph.json").exists()][:200]
count = collections.Counter(files=len(files))
for path in files:
    for thing in json.loads(path.read_text())["objects"]:
        x1, x2, w = (thing.get(k) for k in ("original_x1", "original_x2", "original_width"))
        count["field missing" if None in (x1, x2, w) else f"width - (x2 - x1) = {w - (x2 - x1)}"] += 1
print(count)
END
```

- Mostly 0: x2 is the first pixel outside. Leave `iou.box_end_included` false.
- Mostly 1: x2 is the last pixel inside. Set `iou.box_end_included` to true.
- Anything else, or `files` is 0: stop and paste the line back.

### 2.3 Run

About 4 hours for the zones with 8 workers, or 8 hours with 4, if the machine is as fast as Kaggle (section 1.5). Then up to an
hour for joining, figure and table.

```bash
mkdir -p data/interim/t2b1
nohup python scripts/t2b1_zones.py --config configs/shared/chexmask_zones.yaml > data/interim/t2b1/real_run.txt 2>&1 &
tail -f data/interim/t2b1/real_run.txt      # Ctrl+C ends only the display
```

**After a stop, start the same command again.** It goes on with the next shard. Don't change the config, the input files or
the code in between, or it refuses the old shards. The number of `workers` may change.

The first lines come after some minutes. Look at them before you leave:

- `chexmask_sha256: as expected`.
- `size_check: pass`. With `stop`, more than 5% of the mask sizes don't fit the images. Paste the counts back.

| Message | What to do |
|---|---|
| `the CheXmask file is not the one whose SHA-256 is in the config` | Download the file again. Don't change the value |
| `overlay.images_root: not found`, `iou.silver: not found` | Correct the path, or set the part to null |
| `... files in the silver folder are not named <image id>...` | Section 2.2 |
| `cannot continue the shards in ..., different ...` | An input changed. If that is right, delete the folder in `shard_dir` and start again |
| `shard 12 cannot be read ... delete ...` | Delete the two files that it names, and start again. Only this shard is made anew |
| `... do not have the id prefix mimic:` | C01 is not the MIMIC table |

### 2.4 Results

| File | Content | May it leave the machine? |
|---|---|---|
| `data/processed/zones/zones.parquet` | the zones (C07) | **No** |
| `data/interim/t2b1/shards/without_usable_zones.csv` | image id and reason, one line per film | **No** |
| `data/interim/t2b1/overlay.png` | 25 real X-rays | **No** |
| `data/interim/t2b1/overlay_ids.csv` | number in the figure and image id | **No** |
| `data/interim/t2b1/runs/` | run records: counts, settings, paths | **No** |
| `data/interim/t2b1/real_run.txt` | the printed lines: counts and medians | The printed counts and medians, see below |
| `reports/tables/zone_iou.csv` | medians and counts by zone | Only after you and Saad agree to commit it |

- **Printed counts and medians** hold no ids. Whether small counts may be shared is TO VALIDATE against the data use
  agreement, as in `docs/t1b2_real_run.md`. If in doubt, ask the mentor first.
- **Error messages from the table in section 2.3,** and errors named `ChexmaskError`, `SizeCheckError`, `BoxError` or
  `TestLockError`, hold no ids. Copy only the last line, nothing above it.
- **Every other Python error is unexpected** and may show ids. **Never** copy it, send it or paste it into an AI service.
- Run the commands in a plain terminal, not in one that an AI assistant can read.

1. **Coverage.** `share_usable` should be at least 0.95. If it is not, the reasons below it explain the shortfall. The list
   `without_usable_zones.csv` has as many lines as the sum of the reasons.
2. **Mirrored films.** `n_mirrored` counts films whose right lung lies right of the left lung. A large number means that the
   lungs may be exchanged. Paste the number back.
3. **IoU table.** Zones with `below the bar` are looked at again before they are used. Silver boxes are automatic, so a low
   value does not say which of the two is wrong. The gold rows say `not computed, decision pending`.
   The form of the image ids in the gold file is **NOT VERIFIED** (they may have an ending like `.dcm`). It has to be
   settled together with the decision about the gold boxes (D-T2B1-4 in `DECISIONS.md`, open). If later no id in the gold file
   fits a film of the run, the script stops with a `BoxError`.
4. **Figure.** You and Saad check all 25 panels with the list in section 1.3, each for yourself, then compare. Write down the
   panel numbers and what is wrong. Saad has to agree before the zones are used.

*Paste back:* the printed counts, the nine silver medians, and the panel numbers with a problem.
