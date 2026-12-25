# T1.B1: checks to run on Kaggle

For KVS. Two checks that this PC cannot do: the CheXbert loader with the real weights, and the merge of a full-size C06.

**Invented text only.** Never upload MIMIC, ImaGenome or any other patient data to Kaggle, not even one sentence.

Status: the cells for our own code were tested on a PC with invented files. The parts that need the real weights, a GPU or CheXbert's own program have not been run yet.

## 1. Before you start [LOCAL PC]

1. Read `LICENSE.pdf` in <https://github.com/stanfordmlgroup/CheXbert>. Continue only if it allows this use, and a private upload of the weights to Kaggle. The merge test (section 4) does not need the weights.
2. Download the checkpoint from the link in CheXbert's README.
3. Upload it to Kaggle as a **private** dataset, for example `chexbert-weights`.

## 2. Notebook setup [KAGGLE]

Settings: GPU T4, Internet on, private notebook. The branch must be pushed first.

```bash
!git clone -b t1-b1-n1 <address of our repository> /kaggle/working/repo
!git clone https://github.com/stanfordmlgroup/CheXbert /kaggle/working/CheXbert
!pip install -q "transformers<5"
!pip install -q --no-deps -e /kaggle/working/repo
!python -c "import transformers, torch; print(transformers.__version__, torch.__version__)"
!nvidia-smi --query-gpu=name --format=csv
```

Restart the notebook session once, then run this cell. Change `ORIGINAL` to the path of your upload.

```python
import hashlib, os, subprocess, sys, time
from pathlib import Path

import pandas as pd
import torch
import yaml

REPO, WORK = Path("/kaggle/working/repo"), Path("/kaggle/working/check")
ORIGINAL = Path("/kaggle/input/chexbert-weights/chexbert.pth")
WORK.mkdir(exist_ok=True)
os.chdir(REPO)
sys.path[:0] = [str(REPO), str(REPO / "src")]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
```

## 3. CheXbert check [KAGGLE]

### 3.1 Convert the checkpoint

CheXbert's weights were made with an old version of transformers. Our loader refuses files that hold code, and refuses names it does not know. This cell writes a plain file with the same weights. It removes one entry only, `position_ids`, and only if it is the plain counter 0, 1, 2, ... that newer versions no longer store.

```python
try:
    saved = torch.load(ORIGINAL, map_location="cpu", weights_only=True)
    print("safe loading: works")
except Exception as e:
    print("safe loading: refused,", type(e).__name__)
    saved = torch.load(ORIGINAL, map_location="cpu", weights_only=False)      # only here, never on the approved machine
state = dict(saved["model_state_dict"])
for name in [k for k in state if k.endswith("position_ids")]:
    ids = state.pop(name).flatten()
    assert torch.equal(ids, torch.arange(len(ids))), f"{name} is not a plain counter"
    print("removed", name)
CONVERTED = WORK / "chexbert_weights.pt"
torch.save({"model_state_dict": state}, CONVERTED)
back = torch.load(CONVERTED, map_location="cpu", weights_only=True)["model_state_dict"]
assert back.keys() == state.keys() and all(torch.equal(back[k], state[k]) for k in state)
print("sha256_original: ", sha256(ORIGINAL))
print("sha256_converted:", sha256(CONVERTED))
```

### 3.2 Get the public BERT files

CheXbert's program looks for `bert-base-uncased` on an old server that may no longer answer. A folder with that name next to the program is used instead. Our loader reads only the small text files in it.

```python
from huggingface_hub import snapshot_download

BERT = Path("/kaggle/working/CheXbert/src/bert-base-uncased")
snapshot_download("bert-base-uncased", local_dir=BERT,
                  allow_patterns=["config.json", "vocab.txt", "tokenizer_config.json", "pytorch_model.bin"])
```

### 3.3 Write the invented texts

```python
import cxr.shared.reports_n1 as n1
from tests.synthetic_n1 import (REVIEW_G1, REVIEW_G2, REVIEW_G6, REVIEW_H1, REVIEW_H2, REVIEW_H3, SENTENCES,
                                generated, joined_locations, linked_findings)

n1.configure(REPO / "configs/shared/n1_synthetic.yaml")
pool = [*SENTENCES, *generated(), *(t for t, *_ in joined_locations()), *(t for t, *_ in linked_findings()),
        *(t for t, _ in REVIEW_G1 + REVIEW_G2 + REVIEW_G6 + REVIEW_H1 + REVIEW_H2 + REVIEW_H3)]
texts = list(dict.fromkeys(c for t in pool for c in n1.split_clauses(t)))
pd.DataFrame({"Report Impression": texts}).to_csv(WORK / "texts.csv", index=False)
patterns = n1.label_clauses(texts)
print(len(texts), "invented texts")
```

### 3.4 Run CheXbert's own program

It needs its own old environment: Python 3.8, torch 1.4.0 and transformers 3.0.2 (from CheXbert's `environment.yml`). It reads the **original** checkpoint, so this also checks the conversion. The planned `tokenizers 0.8.1rc1` is no longer on PyPI. Version 0.8.1 replaces it; CheXbert splits text with a different, pure Python tokenizer, so this should not change any label.

```bash
!pip install -q uv
!uv venv --python 3.8 /kaggle/working/old
!uv pip install -q --python /kaggle/working/old/bin/python torch==1.4.0 tokenizers==0.8.1 pandas==1.0.3 numpy==1.18.1 scipy==1.4.1 scikit-learn==0.22.1 statsmodels==0.11.1 tqdm regex filelock requests packaging sentencepiece==0.1.91 sacremoses
!uv pip install -q --no-deps --python /kaggle/working/old/bin/python transformers==3.0.2
```

```python
r = subprocess.run(["/kaggle/working/old/bin/python", "label.py", f"-d={WORK / 'texts.csv'}", f"-o={WORK}",
                    f"-c={ORIGINAL}"], cwd="/kaggle/working/CheXbert/src", capture_output=True, text=True)
print(r.returncode, r.stderr[-1500:])
```

The return code must be 0. If not, send me the printed lines.

### 3.5 Run our loader and compare

Both programs must give the same labels for every text.

```python
def ours(device):
    cfg = yaml.safe_load((REPO / "configs/shared/n1.yaml").read_text())["settings"]
    cfg["zones_file"] = str(REPO / "configs/shared/zones.yaml")
    cfg["chexbert"].update(checkpoint=str(CONVERTED), bert_dir=str(BERT), device=device,
                           sha256_original=sha256(ORIGINAL), sha256_converted=sha256(CONVERTED))
    path = WORK / f"n1_{device}.yaml"
    path.write_text(yaml.safe_dump({"settings": cfg}))
    n1.configure(path)
    b = n1.backend()
    start = time.perf_counter()
    out = n1.label_clauses(texts)
    print(f"{device}: ran on {b.device}, {len(texts) / (time.perf_counter() - start):.0f} texts per second")
    return out


def compare(theirs, labels, names):
    """Texts where a condition differs. ``theirs``: CheXbert's table (empty, 1, 0, -1)."""
    code = {1.0: "POS", 0.0: "NEG", -1.0: "UNC"}
    bad = []
    for text, (_, row), got in zip(texts, theirs.iterrows(), labels, strict=True):
        for condition, finding in names.items():
            want = code.get(row[condition], "UNM")
            if want != got.get(finding, "UNM"):
                bad.append((text, finding, want, got.get(finding, "UNM")))
    return bad


names = {c: f for c, f in n1._get().lex.chexbert_conditions.items() if f}
theirs = pd.read_csv(WORK / "labeled_reports.csv")
gpu = ours("cuda")
bad = compare(theirs, gpu, names)
print("CheXbert against our loader:", len(bad), "different of", len(texts) * len(names))
print(*bad[:20], sep="\n")
cpu = ours("cpu")
print("GPU against CPU:", sum(a != b for a, b in zip(gpu, cpu)), "different texts")
```

**Pass:** 0 different in both lines. If not, send me the printed lines (they are invented text) and do not change the status.

### 3.6 Where CheXbert and our patterns disagree

This is not a pass or fail check. It shows which wording rules CheXbert does not share, for T1.B2.

```python
rows = [(f, p.get(f, "UNM"), c.get(f, "UNM")) for p, c in zip(patterns, gpu) for f in names.values()]
table = pd.DataFrame(rows, columns=["finding", "patterns", "chexbert"])
print(table[table["patterns"] != table["chexbert"]].value_counts().head(40))
```

### 3.7 What to bring back

1. Both SHA-256 values, for `configs/shared/n1.yaml`.
2. The two result lines of 3.5. `status` becomes `VERIFIED` only if both say 0 different.
3. The versions of transformers and torch, the GPU name, and the texts per second on GPU and CPU. The full run can be estimated from that speed. The approved machine should use the same transformers version.

Delete the private dataset and the notebook output if the licence asks for it.

## 4. Merge test with about 8 million invented rows [KAGGLE]

Optional, no GPU and no weights needed. It uses the script's own merge step. On our PC, 0.7 million rows took 41 seconds. The estimate for 8 million is about 8 minutes and 3.5 GB.

```python
import importlib.util, resource, shutil
sys.path[:0] = [str(REPO), str(REPO / "src")]
from cxr.shared.io import read_table, split_hash, write_table
from tests.synthetic_n1 import build_world

spec = importlib.util.spec_from_file_location("t1b1_labels", REPO / "scripts/t1b1_labels.py")
job = importlib.util.module_from_spec(spec)
sys.modules["t1b1_labels"] = job
spec.loader.exec_module(job)

COPIES, STUDIES = 93, 2000                       # 93 x 2,000 studies x 43 rows = 8.0 million rows
base = WORK / "merge"
world = build_world(base / "world", n_random=STUDIES, edge_cases=False)
cfg = yaml.safe_load((REPO / "configs/shared/n1_synthetic.yaml").read_text())
cfg.update(studies=str(world.studies), split=str(world.split), report_root=str(world.reports), imagenome=None,
           shard_size=5000, shard_dir=str(base / "shards"), pilot_dir=str(base / "pilot"),
           out=str(base / "labels.parquet"), out_distribution=str(base / "distribution.csv"))
(base / "c.yaml").write_text(yaml.safe_dump(cfg))
os.chdir(base)                                   # the run record of this test stays out of the repository
n_read = job.main(str(base / "c.yaml"))["n_read"]

h = split_hash(read_table("split", world.split))
one = read_table("labels_n1", base / "labels.parquet", current_split_hash=h)
shards = []
for i in range(COPIES):
    part = one.assign(study_id=f"syn:x{i:03d}-" + one["study_id"].str[4:])
    shards.append(write_table("labels_n1", part, base / f"copy_{i:03d}.parquet", split_hash=h))
start = time.perf_counter()
merged = job.merge(shards, n_read * COPIES, base / "all.parquet", h)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
print(f"{len(merged):,} rows, {time.perf_counter() - start:.0f} seconds, highest memory {peak:.1f} GB")
os.chdir(REPO)
shutil.rmtree(base)
```

**Bring back:** the last printed line. The approved machine needs clearly more free memory than that number.
