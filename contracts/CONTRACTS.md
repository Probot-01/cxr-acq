# Interface contracts

Each `C*.schema.json` lists the columns of one exchange table: `dtype` (string, int, float,
bool, date, datetime, list[int], list[string]), `nullable`, and optional `allowed` values.
`split_dependent: true` means the Parquet file must carry the split hash (`cxr.split_hash`
metadata) and is refused if the hash differs from the current split.

| ID | Table | Owner | Split-dependent |
|---|---|---|---|
| C01 | images | A (Saad) | no (built before the split) |
| C02 | studies | A | no (built before the split) |
| C03 | pairs | A | no (built before the split) |
| C04 | retakes | A | no (built before the split) |
| C05 | split | A | defines the hash |
| C06 | labels_n1 | B (KVS) | yes |
| C07 | zones | B | no |
| C08 | features_index (+ .npy shards) | B | no |
| C09 | scores | B | yes |
| C10 | acq | A | no |
| C11 | stable_pairs | A | yes |
| C12 | p1_predictions | B | yes |
| C13 | p2_decisions | A | yes |
| C14 | run_registry (CSV) | both | no |
| C15 | prereg.yaml | both | written at G-P4 |
| C16 | change_graph_nodes, change_graph_edges | A | yes |

Versioning: minor (1.x) adds columns; major (2.0) renames or removes columns and needs both
developers' sign-off and a `DECISIONS.md` entry. Fixtures: `tests/fixtures/C*_*.parquet`,
rebuilt with `python scripts/make_fixtures.py`.

Contract rules: UNM is never NEG; identifiers carry a source prefix (`mimic:`, `nih:`,
`taix:`, `vindr:`, ...); an indeterminate decision always has a reason; a C16 edge is never a self-loop.
