# T1.B1: CheXbert check and merge test

> **CheXbert check: PENDING, do not run on Kaggle or Colab.**
> Clause 5 of CheXbert's `LICENSE.pdf` forbids moving the software to another location without Stanford's written permission. So neither the weights nor CheXbert's program go to Kaggle or Colab.
>
> It may run in one of two ways:
> 1. later on the approved machine, with the weights and the program downloaded there directly from Stanford, or
> 2. on Kaggle, after Stanford has given written permission.
>
> Until then the `chexbert` backend stays NOT VERIFIED.

| Check | Status |
|---|---|
| CheXbert loader with the real weights (sections 1 to 3) | PENDING |
| Merge of a full-size C06 (section 4) | DONE |

**Invented text only**, in both ways. Real reports are never part of this check. No patient data goes to Kaggle, not even one sentence.

The cells for our own code were tested on a PC with invented files. The parts that need the real weights, a GPU or CheXbert's own program have not been run yet.

## 1. Before you start [APPROVED MACHINE]

1. Ask whether the approved machine may be used for this, and whether it can reach the internet for the downloads.
2. Use an account or a container that **cannot read the patient data**. CheXbert's own program loads its weights in an old way that can run code hidden in the file.
3. Download the checkpoint on that machine, directly from the link in CheXbert's README. Do not copy it from another computer.

With Stanford's written permission, the same steps work in a private Kaggle notebook. Ask first how the weights may get there.

## 2. Setup [APPROVED MACHINE]

The commands are for Linux. The approved machine is not known yet, so they may have to change. Our branch must be pushed or merged first.

```bash
mkdir -p ~/chexbert_check && cd ~/chexbert_check
git clone -b t1-b1-n1 <address of our repository> repo          # or main, after the merge
git clone https://github.com/stanfordmlgroup/CheXbert CheXbert
python -m venv new && . new/bin/activate
pip install -e "./repo" "transformers<5" huggingface_hub uv
python -c "import transformers, torch; print(transformers.__version__, torch.__version__)"
```

Put the downloaded checkpoint into `~/chexbert_check` as `chexbert.pth`. Then start Python in this environment and run the cells below in order, in one session.

```python
import hashlib, os, subprocess, sys, time
from pathlib import Path

import pandas as pd
import torch
import yaml

FOLDER = Path.home() / "chexbert_check"
REPO, WORK, ORIGINAL = FOLDER / "repo", FOLDER / "check", FOLDER / "chexbert.pth"
WORK.mkdir(exist_ok=True)
os.chdir(REPO)
sys.path[:0] = [str(REPO), str(REPO / "src")]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
```

## 3. CheXbert check [APPROVED MACHINE]

### 3.1 Convert the checkpoint

CheXbert's weights were made with an old version of transformers. Our loader refuses files that hold code, and refuses names it does not know. This cell first tries to load the file safely, which runs no code from it.

**If it prints "refused", stop.** This is likely, because the file was probably saved in an old format. KVS decided (Q6) to convert such a file only on Kaggle, away from the real reports. That is not allowed now, so KVS has to decide again. Do not run CheXbert's own program (3.4) either.

If safe loading works, the cell writes a plain file with the same weights. It removes one entry only, `position_ids`, and only if it is the plain counter 0, 1, 2, ... that newer versions no longer store.

```python
try:
    saved = torch.load(ORIGINAL, map_location="cpu", weights_only=True)
except Exception as e:
    raise SystemExit(f"safe loading: refused, {type(e).__name__}. Stop here and ask KVS.") from None
print("safe loading: works")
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

BERT = FOLDER / "CheXbert/src/bert-base-uncased"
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
cd ~/chexbert_check
uv venv --python 3.8 old
uv pip install --python old/bin/python torch==1.4.0 tokenizers==0.8.1 pandas==1.0.3 numpy==1.18.1 scipy==1.4.1 scikit-learn==0.22.1 statsmodels==0.11.1 tqdm regex filelock requests packaging sentencepiece==0.1.91 sacremoses
uv pip install --no-deps --python old/bin/python transformers==3.0.2
```

```python
r = subprocess.run([str(FOLDER / "old/bin/python"), "label.py", f"-d={WORK / 'texts.csv'}", f"-o={WORK}",
                    f"-c={ORIGINAL}"], cwd=FOLDER / "CheXbert/src", capture_output=True, text=True)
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
gpu = ours("auto")                                # the GPU if there is one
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
3. The versions of transformers and torch, the GPU name, and the texts per second on GPU and CPU. The full run can be estimated from that speed. It must use the same transformers version.

## 4. Merge test: DONE

KVS's reviewer merged **8,008,320 invented rows** with the script's own `merge()`: **120 seconds, at most 2.8 GB of memory**, on Linux.

This is about the size of the real C06 without test patients. With test patients (after G-P4) it has about 9.8 million rows, so plan for about a quarter more. The test code is in the version of this file in commit 4739825.
