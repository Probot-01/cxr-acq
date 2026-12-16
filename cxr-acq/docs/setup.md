# Setup

## Light (code and tests only, any laptop)

```bash
git clone <repo> && cd cxr-acq
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
pytest
```

## Full (approved machine with GPU)

```bash
conda env create -f environment.yml
conda activate cxr-acq
conda-lock -f environment.yml -p linux-64     # pin versions once, commit conda-lock.yml
pytest
```

Requirements: NVIDIA GPU with at least 12 GB, 32 GB RAM, at least 1 TB free disk.
Raw data goes under `data/raw/<dataset>/` (or a symlink to it) and is never committed.
