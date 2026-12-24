# Reproducing the papers (T7.A1)

Credentialed data cannot be shared, so the package regenerates every table and figure from the original
sources. KVS runs it independently from a fresh clone on the approved machine; the number audit then
compares the rerun with the original NUMBERS.md and checks every number in the manuscripts.

## 1. Data access

Get each dataset from its own source under your own credentials (never copy it from a colleague):

| Dataset | Used for | Where | Access |
|---|---|---|---|
| MIMIC-CXR-JPG, MIMIC-CXR (reports, DICOM headers) | everything | PhysioNet | credentialed account, training, data use agreement |
| MS-CXR-T | E2.3, E2.5, E2.8 | PhysioNet | credentialed |
| Chest ImaGenome (gold) | E2.3, E2.8, change graph labels | PhysioNet | credentialed |
| PadChest | E2.4 | BIMCV | registration / data use terms |
| CheXpert Plus | E2.4 order-only check | Stanford AIMI | data use terms |

Access terms change: check each page before you start, and record the version you downloaded in
`docs/datasets.md`. Put the files where `configs/shared/*.yaml` expect them (`data/raw/...`).

## 2. Environment

```
conda env create -f environment.yml     # lock with conda-lock on the approved machine (KNOWN_ISSUES)
pip install -e ".[dev]"
make check                              # lint + unit and integration tests on invented data
```

## 3. One command per paper

```
python scripts/reproduce.py --paper p2 --dry-run                  # see the steps
python scripts/reproduce.py --paper p2                            # all steps without test access
CXR_UNLOCK_TEST=1 python scripts/reproduce.py --paper p2 --unlock-test   # + the confirmatory steps
python scripts/reproduce.py --paper p1 ...                        # Paper 1 (KVS steps still pending)
```

The steps are listed in `configs/reproduce/paper{1,2}.yaml`. Rules:

- Run from a fresh clone checked out at the `code_commit` in `configs/prereg.yaml`, with an empty
  `runs/`: the confirmatory scripts refuse a dirty tree, another commit, a different split hash or a
  second run of the same experiment.
- `CXR_UNLOCK_TEST` is passed only to steps marked `test: true`, and only with `--unlock-test`.
- Steps that need people (audit sheets, `--record` entries in DECISIONS.md) are not rerun; their marked
  sheets and records must be in place. A pipeline file with `--record` is refused.
- `status: pending` steps are listed and skipped: they belong to scripts that do not exist yet
  (KVS's B tasks, the test-split C13 decisions; see KNOWN_ISSUES).
- Every run writes `reports/reproduce/<paper>_<utc>.log` with each step's output and missing outputs.

## 4. Number audit

```
python scripts/number_audit.py registry                     # NUMBERS.md vs runs/registry.csv and metrics.json
python scripts/number_audit.py compare original/NUMBERS.md NUMBERS.md --pipeline configs/reproduce/paper2.yaml
python scripts/number_audit.py manuscript paper2/main.tex   # every \nb{key}{shown} vs NUMBERS.md
```

- `registry`: every block in NUMBERS.md points at an `ok` run of the same experiment, and each value
  equals the run's `metrics.json` where the run recorded it.
- `compare`: an independent rerun reproduces each number exactly (at the 4 decimals NUMBERS.md shows),
  or within the tolerance listed for that key in the pipeline file (GPU non-determinism; the tolerances
  are TO VALIDATE and must be written down before the rerun).
- `manuscript`: write each number in the manuscript as `\nb{<NUMBERS.md key>}{<shown value>}` with
  `\newcommand{\nb}[2]{#2}` in the preamble. The audit checks the shown value at its own precision
  (`71\%` against 0.7104 passes). Other decimals and percentages are listed in
  `reports/audit/number_audit_manuscript_unchecked.csv` for a check by hand.

Outputs go to `reports/audit/`; the audit log for G-P7 is these CSVs plus the reproduce log.

## 5. What can be shared

| Artefact | Share? |
|---|---|
| Code (this repository) | yes, under the repository licence (TO SET: no LICENSE file yet) |
| Configs, prereg.yaml, NUMBERS.md, DECISIONS.md | yes |
| Split hash (`data/processed/split/split.sha256`) | yes (non-identifying) |
| Patient lists, split table, C-tables, report text | no (derived from credentialed data) |
| Model weights trained on MIMIC-CXR (reference, graph, probe heads) | only if the PhysioNet terms allow it: TO VALIDATE |

Third-party models (scorer backbone, BioViL-T, RAD-DINO, TILA): record each one's licence and version in
`docs/datasets.md` from its model card before use. These licences are not checked here (TO VALIDATE).
