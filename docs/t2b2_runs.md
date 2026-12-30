# T2.B2: the Kaggle checks and the real run

For KVS. Part 1 runs on Kaggle with invented films and open NIH files. Part 2 runs on the approved college machine with
MIMIC.

**Neither part has run yet.** All times are estimates; those marked * come from the results in `docs/t2b1_runs.md`.

- The feature script: `scripts/t2b2_features.py`. The checks: `scripts/t2b2_checks.py`.
- What is decided: `GUIDE_docs/discover/requirements/requirements.md`.

## Part 1: Kaggle

**No MIMIC data goes to Kaggle.** This includes lists of MIMIC image ids. The model repository of RAD-DINO holds such a
list, `training_images.csv`. So never download the whole repository: cell A8 fetches three files by name and nothing else.

There are two notebooks. **Notebook A** downloads, tests and prepares without a GPU. **Notebook B** uses the GPU.

### 1.1 Before you start

1. **[LOCAL PC]** Push the branch: `git push -u origin t2-b2-features`. Write down the commit: `git rev-parse --short HEAD`.
2. **[KAGGLE]** Make the two notebooks with these settings:

| Setting | Notebook A | Notebook B |
|---|---|---|
| Sharing | private | private |
| Accelerator | none (CPU) | **GPU T4 x2** (one GPU is used; the P100 does not work with torch 2.16.0) |
| Internet | on | on |
| Input data | none | the output of notebook A (section 1.3) |

If a cell stops with a red error, **don't go on**. Paste the last 30 lines back.

### 1.2 Notebook A

Put all nine cells in, then "Save Version" and "Save & Run All". This takes 1 to 2 hours, and you can close the browser. Open the
finished version, read the output from A1 to A9, and paste back what each cell asks for.

**A1. Helper functions, the code, the machine.** About 1 minute.

```python
import hashlib, json, os, shutil, subprocess, tarfile, zipfile
from pathlib import Path

REPO = "/tmp/cxr-acq"                                  # not /kaggle/working: only the packed results are kept there
PY = "/tmp/venv/bin/python"
ENV = {**os.environ, "PYTHONPATH": "src", "MPLBACKEND": "Agg", "UV_PROJECT_ENVIRONMENT": "/tmp/venv"}
ENV.pop("CXR_UNLOCK_TEST", None)

def run(command, folder=None, stop=True, **more):
    """Run a command, show its output, and stop the cell if it fails."""
    p = subprocess.Popen(command, shell=True, cwd=folder or REPO, env={**ENV, **more}, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() and stop:
        raise RuntimeError(f"the command stopped with exit code {p.returncode}")
    print("exit code", p.returncode)

def files_of(parts):
    """All files at these paths of the repository. A path without a file stops the cell."""
    found = []
    for part in parts:
        path = Path(REPO) / part
        new = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        if not new:
            raise FileNotFoundError(part)
        found += new
    return found

def sums(files):
    """SHA-256 and path of each file, one per line."""
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(REPO).as_posix()}\n" for p in files)

shutil.rmtree(REPO, ignore_errors=True)
run(f"git clone -q -b t2-b2-features https://github.com/Probot-01/cxr-acq.git {REPO}", folder="/tmp")
run("git log -1 --format='commit %h, %ad: %s' --date=short")
run("nproc; free -g | head -2; df -h /kaggle/working /tmp")
```

*You should see:* the commit that you pushed, the number of cores, the memory and the free disk space.
*Paste back:* everything. If the commit is another one, stop: the push is missing.

**A2. Install the pinned versions.** 3 to 10 minutes *.

```python
run("pip install -q uv && uv sync --frozen --extra dev --extra encoder --python 3.12 -q")
run(f"{PY} -c 'import sys, numpy, torch, transformers, PIL; "
    f"print(sys.version.split()[0], numpy.__version__, torch.__version__, transformers.__version__, PIL.__version__)'")
```

*You should see:* `3.12.x 2.5.5 2.16.0+cu132 5.27.1 13.0.0`. Only the first number may differ in its last part.
*Paste back:* this line.

**A3. The tests of T2.B2, with new seeds.** 15 to 30 minutes.

```python
run(f"{PY} -m pytest tests/unit/test_features.py tests/unit/test_encoder.py tests/unit/test_feature_files.py "
    "tests/integration/test_t2b2_features.py tests/integration/test_t2b2_checks.py --durations=5",
    FEATURE_TEST_SEEDS="6291 6292 6293 6294", FEATURE_REQUIRE_PROCESSOR="1")
```

*You should see:* a last line like `N passed in ...`, without `failed` and without `skipped`.
*Paste back:* the last 15 lines.

**A4. The whole test suite.** 20 to 40 minutes. This cell goes on after a failure.

```python
run(f"{PY} -m pytest --durations=5", stop=False)
```

*You should see:* `N passed`, perhaps with a few `skipped`, and `exit code 0`.
*Paste back:* the last 15 lines. With another exit code, start notebook B only if all failed tests belong to other tasks
(their names don't contain `t2b2`, `test_features`, `test_encoder` or `test_feature_files`).

**A5. Download three open NIH files and check them.** 5 to 15 minutes *, 4.2 GB.

```python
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
if sha.hexdigest() != EXPECTED:
    raise RuntimeError("ChestX-Ray8.csv is not the expected file")
```

*You should see:* sizes 2010553014, 9003499 and 2192460565, and `SHA-256 as expected: True`.
*Paste back:* everything. If the SHA-256 is not as expected, see cell 6 in `docs/t2b1_runs.md`.

**A6. The older NIH script: images, C01 and C05.** 5 to 10 minutes *. It overwrites two files that git tracks. The second line
puts them back, so that the run records show a clean commit.

```python
run(f"{PY} scripts/devrun_nih.py --devkit-src src")
run("git checkout -- reports/figures/devrun_nih_overlay.png reports/tables/devrun_nih_counts.json")
run("git status --short")
```

*You should see:* `"subset_images": 2000`, `"subset_patients": 528`, and **no file name** between the last two lines
`exit code 0`.
*Paste back:* everything.

**A7. The zones (C07).** 5 to 10 minutes *.

```python
run(f"{PY} scripts/t2b1_zones.py --config configs/devrun/nih_zones.yaml")
```

*You should see:* `n_frontal: 1548`, `share_usable` near 0.98, and `reached`.
*Paste back:* everything.

**A8. The three encoder files.** 1 to 3 minutes, 346 MB.

```python
run(f"{PY} scripts/t2b2_checks.py fetch --config configs/devrun/nih_features.yaml")
```

*You should see:* `config.json`, `preprocessor_config.json` and `model.safetensors`, each with its size and
`SHA-256 as in the config`. The sizes are 879, 756 and 346345912 bytes.
*Paste back:* everything. If a SHA-256 is another one, the cell stops. Don't change the value in the config.

**A9. Pack the files for notebook B.** 1 to 2 minutes, about 1.2 GB.

```python
PREPARED = ["data/interim/nih/images", "data/processed/devrun_nih/images.parquet",
            "data/processed/devrun_nih/split.parquet", "data/processed/t2b1_nih/zones.parquet",
            "data/raw/encoders/rad-dino"]
files = files_of(PREPARED)
known = Path(REPO) / "data/interim/t2b2/prepared.sha256"
known.parent.mkdir(parents=True, exist_ok=True)
known.write_text(sums(files))
with tarfile.open("/kaggle/working/t2b2_prepared.tar", "w") as t:
    for p in [*files, known]:
        t.add(p, p.relative_to(REPO).as_posix())
print(len(files), "files in t2b2_prepared.tar")
```

*You should see:* `2006 files in t2b2_prepared.tar`: 2000 images, C01, C05, C07 and three encoder files.
*Paste back:* this line.

### 1.3 Notebook B

Hand over the files first: "Add Input", tab "Notebook Output", then notebook A. The names of these buttons are
**NOT VERIFIED**. Then run the cells one after the other in one session, about 1 to 1.5 hours of GPU time.

**B1. The same helper functions and the same code, then the GPU.** Copy cell A1 into a first cell and run it. Then:

```python
run("nvidia-smi")
```

*You should see:* the same commit as in notebook A, and two GPUs named `Tesla T4`. In the check of 2026-12-29 the driver was
580.178.04.
*Paste back:* everything.

**B2. Install the pinned versions.** 3 to 10 minutes *.

```python
run("pip install -q uv && uv sync --frozen --extra dev --extra encoder --python 3.12 -q")
```

*You should see:* `exit code 0`.

**B3. One small calculation on the GPU.** 1 minute.

```python
code = ("import torch; x = torch.ones(1000, 1000, device='cuda'); "
        "print(torch.__version__, torch.cuda.get_device_name(0), float((x @ x)[0, 0]))")
run(f'{PY} -c "{code}"')
```

*You should see:* `2.16.0+cu132 Tesla T4 1000.0`.
*Paste back:* everything. **If it fails, stop here.** There is no run on the CPU instead.

**B4. Unpack, and compare the SHA-256 values.** 1 to 2 minutes.

```python
LIST = "data/interim/t2b2/prepared.sha256"
tars, lists = ([p for p in Path("/kaggle/input").rglob(name) if p.is_file()]
               for name in ("t2b2_prepared.tar", "prepared.sha256"))
if not tars and not lists:
    raise FileNotFoundError("t2b2_prepared is not below /kaggle/input: add the output of notebook A")
if len(tars or lists) > 1:
    raise RuntimeError(f"t2b2_prepared is there {len(tars or lists)} times: keep only one input")
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO, filter="data")
    known = (Path(REPO) / LIST).read_text()
else:                                                  # Kaggle has unpacked the tar by itself
    known, there = lists[0].read_text(), lists[0].parents[len(Path(LIST).parts) - 1]
names = [line.split("  ", 1)[1] for line in known.splitlines()]
if not tars:
    for name in names:
        (Path(REPO) / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(there / name, Path(REPO) / name)
print("found as", "a tar file" if tars else "unpacked files")
same = sums([Path(REPO) / name for name in names]) == known
print(len(names), "files, SHA-256 as in notebook A:", same)
if not same:
    raise RuntimeError("the SHA-256 values differ from those of notebook A")
```

*You should see:* `found as a tar file` or `found as unpacked files`, then `2006 files, SHA-256 as in notebook A: True`. It is
**NOT VERIFIED** whether Kaggle unpacks a tar file by itself, so the cell can do both.
*Paste back:* these two lines. If nothing is found, run A5 to A8 in this notebook instead. That costs 20 to 40 minutes of GPU
time.

**B5. Order of the tokens, and the repeat check.** 3 to 12 minutes.

```python
run(f"{PY} scripts/t2b2_checks.py tokens --config configs/devrun/nih_features.yaml")
run(f"{PY} scripts/t2b2_checks.py repeat --config configs/devrun/nih_features.yaml")
```

*You should see:*

- First: `n_places: 6`, `n_wrong_places: 0` and `result: as expected`.
- Then: `n_films: 400`, `n_rows: 3600`, `n_different_float32: 0`, `n_different_float16: 0` and
  `result: equal in every bit`.

*Paste back:* everything. **If a value differs in float16, the cell stops. You and Saad then decide.** The last line before
the error says whether the largest difference is below 0.001. A difference only in float32 does not stop the cell; paste it
back too.

**B6. The speed: 512 invented films of 3000 x 2500, about 1.5 MB each.** 5 to 15 minutes.

```python
run(f"{PY} scripts/t2b2_checks.py speed --config configs/shared/features.yaml")
```

*You should see:* `mean_file_size: as planned`, `films_per_second` of at least 1.39, `projected_hours`, and
`result: within the limit`. The limit is 48 hours for 240,000 films.
*Paste back:* everything. With `above the limit`, the real run waits for your decision. `films_per_second_of_each_side` and
`share_of_time_in_a_worker` show which side is too slow.

**B7. The NIH run, then one shard deleted and made again.** Up to 25 minutes.

```python
RUN = f"{PY} scripts/t2b2_features.py --config configs/devrun/nih_features.yaml"
shards = Path(REPO) / "data/processed/t2b2_nih/shards"

def state():
    values = [p for p in files_of(["data/processed/t2b2_nih/shards"]) if p.suffix == ".npy"]
    return sums(values), json.loads((shards / "header.json").read_text())["feature_cache_hash"]

run(RUN)
before = state()
(shards / "shard_00001.npy").unlink()
run(RUN)
after = state()
print("shards as before:", after[0] == before[0], "- feature-cache hash as before:", after[1] == before[1])
```

*You should see:*

- `n_films: 1548`, `n_zones: 13932`, `n_shards: 4`, `n_frontal_without_rows: 0`.
- `films with at least one feature: 1548 of 1548` and `zones with a feature: 13932 of 13932`.
- 0 in every line of `films_by_reason`, `zones_by_reason` and `zones_below_share`. All these films are square, so the crop cuts
  nothing.
- In the second run: `n_shards_done_before: 3`, `n_shards_made_again: 1`, and
  `shards made again: 1, with the same SHA-256 as before`.
- Last: `shards as before: True - feature-cache hash as before: True`.

*Paste back:* everything.

**B8. A small run with cut films, and the figure.** 2 to 5 minutes. It cuts eight films and their masks to the shape 3056 x 2544,
tall and wide. They lie in their own folder and don't belong to the 13,932 rows.

```python
run(f"{PY} scripts/t2b2_checks.py cut --config configs/devrun/nih_features.yaml")
run(f"{PY} scripts/t2b2_checks.py figure --config configs/devrun/nih_features.yaml")
```

*You should see:* `cut films: 4 tall, 4 wide`, sizes `1024 x 852` and `852 x 1024`, `n_films: 8`, and for the figure
`n_films_cut: 4`. Some zones may now be `empty` or `outside_crop`.
*Paste back:* everything.

**B9. Pack the results.** 1 minute.

```python
RESULTS = ["data/interim/t2b2/runs", "data/interim/t2b2/nih_weights.png", "data/processed/devrun_nih/images.parquet",
           "data/processed/devrun_nih/split.parquet", "data/processed/t2b1_nih/zones.parquet", "data/processed/t2b2_nih"]
files = files_of(RESULTS)
with zipfile.ZipFile("/kaggle/working/t2b2_kaggle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, p.relative_to(REPO).as_posix())
    z.writestr("SHA256SUMS.txt", sums(files))
size = os.path.getsize("/kaggle/working/t2b2_kaggle.zip") / 1e6
print(len(files), "files in t2b2_kaggle.zip,", round(size, 1), "MB")
```

*You should see:* the number of files and the size of the zip. The features alone have 43 MB before packing.
*Paste back:* this line.

Download `t2b2_kaggle.zip` (Output, `/kaggle/working`) **before you end the session**. On your PC, unzip it into
`data/interim/t2b2/kaggle/`. Git ignores this folder. T2.B3 can use these open features without a GPU.

### 1.4 Look at the figure [LOCAL PC]

Open `data/interim/t2b2/kaggle/data/interim/t2b2/nih_weights.png`. It shows eight films as the encoder sees them. Each film
has two panels: without and with the weights of its zones. Films 5 to 8 were cut to another shape.

1. The coloured zones follow the lungs and the heart, also in films 5 to 8. The title of the panel says how many zones are not
   shown, because they are empty or outside the crop.
2. RUZ, RMZ, RLZ and RCP lie on the **left side of the image**. That is the patient's right side.
3. Nothing is upside down, turned or shifted.
4. Patches at the edge of a zone are paler than those inside it.

*Paste back:* the numbers of the films where something is wrong, and what. Not the figure.

## Part 2: the real run on the college machine

Only after the machine is approved. Only KVS works there. The commands are for Linux.

### 2.1 Before you start

All of these must be true:

- [ ] Part 1 is done: `result: equal in every bit`, `result: within the limit`, and the figure looks right.
- [ ] The branch is merged or checked out, the folder has its `.git` folder, and `git status --short` shows nothing. A real run
      stops if a file is changed or if git gives no commit, because at G-P4 the environment may have to be built from this commit.
- [ ] C01 (`data/processed/manifest/images.parquet`, T1.A1) and C05 (`data/processed/split/split.parquet`, T1.A2) are the
      real tables, and Saad has frozen the split hash.
- [ ] C07 (`data/processed/zones/zones.parquet`, T2.B1) is there, and you and Saad have checked its figure.
- [ ] The images of MIMIC-CXR-JPG 2.1.0 are at `images_root`. An image file is this folder plus the column `path` of C01.
      This is **NOT VERIFIED**.
- [ ] One GPU with at least 5 GB of free memory (3.8 GB were used on Kaggle). The driver must fit torch 2.16.0; 580.178.04 did on
      Kaggle.
- [ ] At least 15 GB of free disk space. The features need about 7 GB (calculated for 240,000 films).

**If a path or the number of `workers` differs on this machine,** don't change the tracked config. Git would then report a changed
file, and the run would stop. Change a copy in a folder that git ignores, and use its path in every command below:

```bash
mkdir -p data/interim/t2b2
cp configs/shared/features.yaml data/interim/t2b2/features_here.yaml
```

Leave everything under `encoder` and the number after `shard_size` as they are.

### 2.2 Install

**Only from `uv.lock`, never with conda.** `docs/setup.md` describes conda; for this run it does not hold, because its versions have
no fixed numbers. **Always Python 3.12:** for 3.11 the lock file gives another numpy, and numpy is one of the fixed fields.

```bash
cd <repository folder>
uv sync --frozen --python 3.12 --extra dev --extra encoder
source .venv/bin/activate
export PYTHONPATH=src MPLBACKEND=Agg
unset CXR_UNLOCK_TEST                       # this run never needs it
nvidia-smi
```

**Without internet on the machine (NOT VERIFIED):** prepare a folder on a Linux PC (x86-64) with internet and Python 3.12. It lies
beside the repository, not in it, so that `git status` stays empty.

```bash
mkdir -p ../cxr-offline
uv export --frozen --extra dev --extra encoder --no-emit-project -o ../cxr-offline/requirements.txt
pip download -r ../cxr-offline/requirements.txt -d ../cxr-offline/wheels      # about 3.4 GB
```

Copy this folder and the repository with its `.git` folder to the machine. Python 3.12, git and uv have to be there. Then, instead of
`uv sync`:

```bash
uv venv --python 3.12
uv pip install --no-index --find-links ../cxr-offline/wheels --require-hashes -r ../cxr-offline/requirements.txt
```

### 2.3 The encoder files and four checks

```bash
CONFIG=configs/shared/features.yaml                      # or data/interim/t2b2/features_here.yaml
python scripts/t2b2_checks.py fetch --config $CONFIG     # needs internet
```

Without internet, copy the three files of cell A8 into `data/raw/encoders/rad-dino/`. Every command below compares their
SHA-256 values with the config. **Never copy or download the whole model repository:** it holds a list of MIMIC image ids.

```bash
FEATURE_REQUIRE_PROCESSOR=1 python -m pytest tests/unit/test_features.py tests/unit/test_encoder.py tests/unit/test_feature_files.py
python -m pytest tests/integration/test_t2b2_features.py
python scripts/t2b2_checks.py tokens --config $CONFIG
python scripts/t2b2_checks.py speed --config $CONFIG
```

*You should see:* `N passed` twice, `result: as expected`, and `result: within the limit`. The films of these checks are
invented. With `above the limit`, wait and tell Saad. If only the reading is slow, more `workers` help.

### 2.4 Run

Up to 48 hours. The projection of section 2.3 is better than this number.

```bash
mkdir -p data/interim/t2b2
nohup python scripts/t2b2_features.py --config $CONFIG > data/interim/t2b2/real_run.txt 2>&1 &
tail -f data/interim/t2b2/real_run.txt      # Ctrl+C ends only the display
```

**To stop the run,** find its process id and end it with a plain `kill`. The workers then end by themselves.

```bash
pgrep -u "$(id -un)" -af '[p]ython.*scripts/t2b2_features.py'     # shows the process id of the run
kill <process id>
sleep 5
pgrep -u "$(id -un)" -af '[p]ython.*scripts/t2b2_features.py'     # must show nothing
pgrep -u "$(id -un)" -af '[m]ultiprocessing'                      # must show nothing of this run
```

**The last command can also show your other Python programs.** So don't end a process only because it is in this list. Run the
command once before you start the run, too: what it shows then belongs to other programs.

These commands were tried on Linux on 2026-12-30, on a copy with invented films, a stand-in encoder and 2 workers. The run and
both workers had ended 5 seconds after `kill`, `header.json` did not exist, and the same command went on after the 5 finished
shards and completed all 20. The option `-u` was not part of that test: **NOT VERIFIED**.

**After a stop, start the same command again.** It keeps the finished shards and goes on with the next one. The number of `workers`
may change. Everything else stays as it is: the config, C01, C05, C07, the installed versions and the code.

**If images come later,** start the same command again too. Films whose image was missing or could not be used are looked at
again, and their shards are made anew (`n_shards_late`). If C08 was complete before, its feature-cache hash changes. Tell everyone who
uses the old one.

**Apart from that, the image folder must not change during and after the run.** The script does not notice if an image file is
replaced by another readable one of the same size after its shard is finished. The features then still belong to the old image.
Add late images only while no run is going, and never replace an image that could be used.

| Message | What to do |
|---|---|
| `a real run starts only from a clean git commit` | `git status --short` shows the file. Put changes into a copy of the config (section 2.1) |
| `image files are missing: ... more than max_image_problems` | `images_root` is the wrong folder, or images are missing. Don't raise the limit |
| `images cannot be used: ... more than max_image_problems` | Too many images are missing, unreadable, have more than 8 bits or another size than in C01. Paste the counts back |
| `encoder file ... does not have the SHA-256 of the config` | Get this file again. Don't change the value |
| `not installed: ...` | The extra `encoder` is missing. Install as in section 2.2 |
| `the shards in shard_dir were made with other settings: ...` | The named setting or version changed. Go back to the old one |
| `... finished shards in shard_dir do not fit the films, sizes and zones ...` | C01 or C07 changed after the start. Go back to the old files, or start in a new `shard_dir` |
| `... was made again, but it is not the same as before` | Stop. You and Saad decide |
| `the config asks for a GPU, but PyTorch finds none` | Check `nvidia-smi` and the driver |

### 2.5 The repeat check on this GPU

The task asks for the same values when a shard is made again. Do this after the run. The last shard is the smallest: its number is
`n_shards` minus 1.

```bash
python scripts/t2b2_checks.py repeat --shard <n_shards minus 1> --config $CONFIG
python scripts/t2b2_checks.py repeat --stored --shard <n_shards minus 1> --config $CONFIG
```

- The first command makes the shard twice and compares the two. Nothing on disk is read for this.
- The second command makes it once and compares it with the file on disk. So it shows that the stored shard is the one that this
  GPU makes.

*You should see:* `result: equal in every bit` twice. If not, the features are not used yet. You and Saad decide.

### 2.6 Results

| File | Content | May it leave the machine? |
|---|---|---|
| `data/processed/features/features_index.parquet` | image id, zone, shard and row (C08) | **No** |
| `data/processed/features/shards/` | features of real films, notes and `header.json` | **No** |
| `data/processed/features/zone_visibility.parquet` | image id, visible share and reason of every zone | **No** |
| `data/interim/t2b2/runs/` | run records: counts, settings, paths | **No** |
| `data/interim/t2b2/real_run.txt` | the printed lines: counts, times, hashes | The printed counts, see below |

- **Printed counts, times and hashes** hold no ids. Whether small counts may be shared is TO VALIDATE against the data use
  agreement, as in `docs/t1b2_real_run.md`. If in doubt, ask the mentor first.
- **The messages in the table of section 2.4** hold no ids. Copy only the last line, nothing above it.
- **Every other Python error is unexpected** and may show ids. **Never** copy it, send it or paste it into an AI service.
- Run the commands in a plain terminal, not in one that an AI assistant can read.

1. **Coverage.** `films with at least one feature` and `zones with a feature`. Every zone without a feature has one reason in
   `zones_by_reason`.
2. **Films without zones.** `n_frontal_without_rows` counts frontal films outside the test split that have no zones in C07. They
   have no features either. This is not an error of this run.
3. **The crop.** `zones_below_share` counts, for each zone, how many are visible by less than 10%, 25%, 50%, 75% and 100%.
   No smallest share is fixed yet; T2.B3 needs one.
4. **Write down** the commit, the feature-cache hash and the name of the GPU. They are also in `header.json`.

*Paste back:* the printed counts and the two results of section 2.5.

### 2.7 Later: the test films at G-P4

**Not before G-P4 is passed, and only KVS opens the lock.** The features of the other films stay as they are, bit by bit. Keep this
order; step 2 is not possible after step 3.

**Step 1. The environment.** Look up the commit of the run in `header.json`, field `git_commit` under `recorded`. If
`git diff --stat <commit> -- uv.lock` shows a line, the versions have changed since. Then build the old environment beside the
repository, and use it with the current code:

```bash
git worktree add ../cxr-t2b2 <commit>
(cd ../cxr-t2b2 && uv sync --frozen --python 3.12 --extra dev --extra encoder)
source ../cxr-t2b2/.venv/bin/activate
export PYTHONPATH=src
```

**Step 2. One stored shard against the GPU of the day.** The lock stays closed. The check makes the shard in memory and
changes nothing.

```bash
python scripts/t2b2_checks.py repeat --stored --shard <n_shards minus 1> --config $CONFIG
```

*You should see:* `result: equal in every bit`. If not, stop: the test films would get other features than the rest. You and Saad
decide.

**Step 3. C07 again, now with test films (T2.B1, D-T2B1-1).** Keep a copy of the old file. Make a copy of
`configs/shared/chexmask_zones.yaml` in `data/interim/t2b1/`, with `include_test: true` and a new `shard_dir`. This step is
**NOT VERIFIED**.

```bash
cp data/processed/zones/zones.parquet data/interim/t2b1/zones_without_test.parquet
CXR_UNLOCK_TEST=1 python scripts/t2b1_zones.py --config data/interim/t2b1/zones_gp4.yaml
```

**Step 4. The features of the test films.** Make a copy of the config of the real run, `data/interim/t2b2/features_gp4.yaml`, and
change only `include_test` to true.

```bash
CXR_UNLOCK_TEST=1 python scripts/t2b2_features.py --config data/interim/t2b2/features_gp4.yaml
echo "lock: [$CXR_UNLOCK_TEST]"             # must show: lock: []
```

*You should see:* `feature_cache_hash_non_test` with the same value as in the real run. The script stops if one zone of another film
changed, or if one of the old shards is damaged. It never makes an old shard again in this step.
