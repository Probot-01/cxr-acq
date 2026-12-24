# T3 inputs without a contract

T3.A1-A3 read the contract tables (C01, C03, C04, C05, C07, C09, C11) through `cxr.shared.io`.
Four inputs have no contract yet. Each is a small CSV made on the approved machine; the paths
are set in `configs/paper2/*.yaml`. None of them may contain report text.

| Input | Used by | Columns | Notes |
|---|---|---|---|
| Benchmark changed pairs | T3.A1 | `source` (`MS-CXR-T` or `ImaGenome-gold`), `pair_key`, `v0`, `v1`, optional `o0`, `o1`, `finding` | One row per pair and finding. Only view transitions are counted. These patients are in the held-out test split, so the views must be attached on the approved machine; the T3 code never reads test rows of C03. |
| N2 precision | T3.A1 | `n2_precision` in `configs/paper2/feasibility.yaml` | From the T2.A2 audit. While it is null, the E2.0 decision is marked provisional. |
| TAIX-Ray probe and grades | T3.A2 (E2.0b) | `subject_id`, `study_order`, `finding`, `probe_score`, `scorer_logit`, `grade` | `probe_score` comes from the probe trained on TAIX-Ray features; `scorer_logit` from the frozen scorer. |
| ImaGenome comparison relations | T3.A3 | `prior_study`, `current_study`, `finding`, `zone`, `relation` (`worsened`, `improved`, `no change`) | `zone` is empty when the ImaGenome region does not map to one of our nine zones; such rows are counted as unmapped. |

Commands (from the repository root, after the inputs exist):

```
python scripts/t3a1_feasibility.py            # add --record once, on real data, to append to DECISIONS.md
python scripts/t3a2_measure.py                # only after T3.A1 gave GO or NARROW; --record as above
python scripts/t3a3_graph_counts.py
```

Runtime: with the full bootstrap and permutation settings (2,000 each), T3.A2 takes on the order
of half an hour on one CPU core for all findings and zones.
