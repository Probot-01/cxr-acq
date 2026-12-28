# T2.A1 and T2.A2: inputs, stand-ins and commands

Both tasks were written before their B-side inputs exist. They read the contract tables through
`cxr.shared.io`, and the tests use invented stand-ins (`tests/synthetic_t2.py`) that follow the
contracts and the T2.B1 / T1.B1 task cards. Check the points marked "confirm" when the B outputs land.

## T2.A1 acquisition descriptors (C10)

| Input | From | Used for |
|---|---|---|
| C01 images | T1.A1 | view, posture, rows, cols, is_frontal |
| C07 zones | T2.B1 | `mask_rle` per zone (right lung = RUZ+RMZ+RLZ+RCP, left = L*, heart = CS), `rca_dice`, `quality_ok` |
| C05 split | T1.A2 | OOD bounds fitted on fit images only |
| C06 labels (optional) | T1.B1 | descriptor-vs-label AUROC (should be weak) |
| C11 + C03 + C04 (optional) | T2.A2 | restrict the AUROC check to stable-pair films |

Confirm with T2.B1: masks are at image size (C01 rows x cols) and use the CheXmask RLE convention
(1-based starts, row-major; `settings.rle_base`). The decoder works on run segments, not full
masks, so it costs about 5 ms per 3000 x 2500 image (about 30 minutes for MIMIC frontals on one core).
Boxes in C07 (`bbox`: x0, y0, x1, y1) include the last pixel; an empty zone has `[0, 0, 0, 0]` and `area_px` 0.

```
python scripts/t2a1_acquisition.py      # configs/shared/acquisition.yaml
```

Outputs: C10 `data/processed/acq/acq.parquet`, `reports/tables/t2a1_ood_bounds.csv`,
`t2a1_descriptor_distribution.csv` (by view and posture), `t2a1_missing_reasons.csv`,
`t2a1_label_auroc.csv` (when C06 exists), `reports/figures/t2a1_descriptors_by_view_posture.png`.
The run prints the acceptance check "AP films show lower g_insp than PA".

## T2.A2 explicit-stable pairs N2 (C11) and the precision audit

| Input | From | Used for |
|---|---|---|
| C03 pairs, C02 studies | T1.A1 | pairs; `report_path` of the current study |
| Report text | approved machine, `report_root` | read in memory only; never written out |
| C06 labels | T1.B1 | which zones of the current study mention the finding (POS/NEG/UNC) |
| C04 retakes | T1.A1 | C1 rows (accepted retakes x `c1_valid_zones`) |
| ImaGenome comparison relations CSV | approved machine | drop (pair, finding) with worsened/improved; same CSV as T3.A3 |

Text reading uses a built-in section/sentence splitter and finding term lists (`configs/paper2/n2.yaml`).
Confirm with T1.B1: once `cxr.shared.reports_n1` exists with `sentences()` and `label_sentence()`,
set `settings.reader: n1` so N2's sentence indices match C06 `sentence_ids`.

```
python scripts/t2a2_stable_pairs.py     # writes C11, candidates, counts, and reports/tables/n2_audit.csv
# both developers fill mark_saad / mark_kvs (correct | incorrect) independently, then adjudicated
python scripts/t2a2_audit.py            # precision (Wilson CI), Cohen's kappa, per view transition
```

`n2_audit.csv` holds identifiers (`pair_id`, `finding`, sentence ids `<study_id>#<index>`) and marks
only. It is never overwritten once it exists. The final precision then goes into
`configs/paper2/feasibility.yaml` (`n2_precision`) for T3.A1.
