# Paper 2 main evaluation (T5.A1, T5.A2)

Scripts, inputs and the definitions they use. All levels, bounds, margins, seeds and the
bootstrap size come from `prereg.yaml` (C15); the script configs in `configs/paper2/` name
files only and reject any other key. `configs/paper2/prereg_paper2.template.yaml` shows the
Paper 2 section that `src/cxr/paper2/prereg.py` expects (T4.J1 writes the real file).

| Step | Script | Config | Outputs |
|---|---|---|---|
| T5.A1, E2.2 | `scripts/t5a1_e22.py` | `t5a1_e22.yaml` | `reports/tables/e2_2.tex` (+ `.csv`, `_worst.csv`), `reports/figures/e2_2.pdf` |
| T5.A2, E2.3 | `scripts/t5a2_e23.py` | `t5a2_e23.yaml` | `e2_3.tex`, `e2_3_matched.tex` (+ CSVs), `reports/figures/e2_3_risk_coverage.pdf` |
| T5.A2, PadChest pairs | `scripts/t5a2_prepare_padchest.py` | `t5a2_padchest.yaml` | `data/processed/padchest/padchest_pairs.parquet`, pair counts |
| T5.A2, E2.4 | `scripts/t5a2_e24.py` | `t5a2_e24.yaml` | `e2_4.tex` (+ `.csv`) |

## Confirmatory and rehearsal runs

* `--split test` (default) is the confirmatory run. It needs `CXR_UNLOCK_TEST=1`, a clean tree at
  the commit in `prereg.yaml`, and the pre-registered split hash. It writes the tables, updates
  the experiment's block in `NUMBERS.md`, and records `runs/confirmatory/<experiment>.json`.
* A second confirmatory run is refused unless `--rerun-reason "..."` is given; the reason is
  appended to `reports/deviations.md`.
* `--split val` (E2.2, E2.3) or `--rehearsal` (E2.4) is a rehearsal: no test access, outputs get
  a `_rehearsal_<split>` suffix, nothing goes to `NUMBERS.md`.
* Every run writes a run record (C14) with the prereg file's SHA-256.

## Definitions

* Unit: one C13 row, i.e. (pair_id, finding, zone). A false change on a stable row is a decision
  in {worse, new, improved, resolved}.
* Strata: view transition `v0>v1` from C03 (and posture when `cross_posture`). Pairs outside the
  pre-registered strata are reported as `other` and never chosen as the worst stratum.
* Denominator: `fcr_denominator: all` counts indeterminate rows as "no false change";
  `decided` leaves them out. The indeterminate rate is always reported beside the rate.
* Bounds: one-sided exact Clopper–Pearson (`src/cxr/stats/binomial.py`, checked against SciPy).
  H2.2 holds for a method when every stratum's upper bound is at most the pre-registered limit.
* Three-class benchmarks: new -> worse, resolved -> improved, indeterminate = abstention, which
  counts as a miss in recall and is left out of precision (`*_decided` metrics leave it out).
* Zones to a finding-level call: worse if some zone is worse and none improved; improved
  symmetrically; both -> indeterminate (conflict); else any indeterminate zone -> indeterminate;
  else stable.
* Matched operating point (H2.3): the reference method keeps its own decisions; its false-change
  rate on the test stable rows is the target. Each comparator's continuous score (`margin` =
  distance outside [q_lo - Q_k, q_hi + Q_k], or raw `delta_s`) is thresholded at the smallest value
  whose rate on the same rows does not exceed the target. The patient-cluster bootstrap redoes
  this matching in every replicate. Non-inferiority p-value: share of replicates with
  difference <= -margin; Holm over worse and improved.
* Risk–coverage: decided items ranked by |largest directional score| (distance from the band
  edge); coverage counts abstentions in its denominator.
* E2.4: only `role == eval` pairs with the `unchanged` label are evaluated, every (finding, zone)
  row of such a pair is a stable row, and recalibration and evaluation patients must not overlap.

## Expert change labels (input to E2.3)

Parquet, not a contract: `benchmark` (ms_cxr_t | imagenome_gold), `pair_id` (as in C03),
`finding`, `label` in {improved, stable, worse}, `zone` (null; zone-level labels are refused
for now). Mapping the benchmark files to this table belongs to the data-preparation task.

## Open points (to be decided before G-P4)

1. `fcr_denominator`: all or decided.
2. The H2.2 limit at alpha = 0.05 (the plan states 0.12 only for alpha = 0.1).
3. Rows of one patient are correlated, so Clopper–Pearson on rows is optimistic; a
   patient-level alternative (one row per patient, or a cluster bootstrap) may be wanted.
4. PadChest: "unchanged" marks some entity as unchanged, not necessarily the whole study; the
   split into recalibration and evaluation parts is a patient hash (50/50 by default). Using
   `MethodLabel == Physician` pairs as the evaluation part is an alternative (column kept).
5. CheXpert Plus pairs need their own preparation script (same columns as the PadChest table).
6. B2.4 (probe) has no continuous score in C13, so it is reported at its own operating point and
   is not part of the matched comparison.
