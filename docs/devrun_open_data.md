# Open-data dev run and code check (24 Dec 2026)

## 1. E2.0b on TAIX-Ray (the one reportable open-data result)

Subset: shard 1 of 37 of TLAIM/TAIX-Ray (512 px). Probe trained on 1,904 images
(434 patients), tested on 1,000 images from 162 patients with two or more studies.
Encoder: microsoft/rad-dino pooled features, CPU. Probe: ridge regression on the
grade. The `scorer_logit` column is a stand-in (logistic regression on grade >= 2),
because scorer S4 does not exist yet. Script: `scripts/devrun_taix_e20b.py`.
Result: `reports/tables/e2_0b_taix_subset.csv` (95% CI by patient bootstrap, 1,000 draws).

| Finding | rho probe vs grade | 95% CI | rho delta-s vs delta-grade (838 pairs) |
|---|---|---|---|
| pulmonary_opacities_right | 0.60 | 0.54 to 0.66 | 0.32 |
| pulmonary_opacities_left | 0.60 | 0.53 to 0.66 | 0.26 |
| pleural_effusion_right | 0.59 | 0.53 to 0.64 | 0.45 |
| heart_size | 0.57 | 0.48 to 0.65 | 0.14 |
| pleural_effusion_left | 0.52 | 0.44 to 0.59 | 0.28 |
| pulmonary_congestion | 0.45 | 0.35 to 0.53 | 0.20 |
| atelectasis_right | 0.45 | 0.38 to 0.51 | 0.25 |
| atelectasis_left | 0.36 | 0.27 to 0.45 | 0.27 |

All eight findings pass rho > 0.3, so none is excluded. atelectasis_left is the weak
one: its CI reaches below 0.3. The change check (delta-s vs delta-grade) is weaker
than the level check for every finding. This is a small subset; the full 37 shards
would tighten the CIs.

Bug found and fixed: TAIX-Ray PNGs are 16-bit (values up to 4095). PIL
`convert("RGB")` saturated most pixels to white and gave rho 0.05 to 0.20. The script
now rescales to 8-bit first (`to_rgb8`).

## 2. NIH ChestX-ray14 pipeline test (not reportable)

Script: `scripts/devrun_nih.py`, using KVS's dev kit from branch `t0-b1-devkit`.
2,000 images from 528 patients in `images_001.zip`, 1,472 pairs, CheXmask v1.0.0
masks found for all 2,000, 18,000 zone rows. All tables pass the contracts.
Overlay of masks on 20 real X-rays: `reports/figures/devrun_nih_overlay.png`.
The masks line up well, which closes KVS's open alignment item.

T2.A1 acquisition descriptors (`configs/devrun/nih_acquisition.yaml`) ran on 1,525
films. The first run failed its acceptance check: mean g_insp was 1.05 on AP and 0.99
on PA, but AP should be lower.

Cause (found 24 Dec): the data, not the formula. NIH resized every original film to
1024 x 1024. AP originals are mostly landscape (width/height median 1.22, PA 1.00), so
squashing them to a square stretches them vertically and lung height grows against
chest width. On 107 patients with both views, AP lung height was 8% taller in pixels
and chest width 5% narrower than on their own PA film, and g_insp correlated with the
original aspect ratio (r = 0.58).

Fix: `image_geometry` takes `pixel_aspect` (physical pixel height / width, 1 when the
image is native) and `descriptors_from_zones` reads it from an optional C01 column.
Only g_insp mixes rows and columns, so the other descriptors are unchanged. The
dev-run script fills it from NIH's original size and pixel spacing.

| On 107 same-patient AP/PA pairs | AP minus PA (95% CI) | patients with AP lower |
|---|---|---|
| g_insp as before | +0.106 (0.079 to 0.130) | 24% |
| g_insp with pixel_aspect | -0.068 (-0.085 to -0.050) | 80% |
| lung height / widest chest width, with pixel_aspect | -0.059 (-0.074 to -0.043) | 82% |

With the fix the check passes: AP 0.889 (n 458) against PA 0.987 (n 1067). The current
formula holds up on the paired test, and the widest-width variant is no better, so
the formula stays as it is. MIMIC DICOMs keep their native pixels, so `pixel_aspect`
is 1 there; any source that resizes images must fill it.

## 3. Code check

Tests: `py -3.13 -m pytest -q` collects 292 tests. All pass, 1 skipped, once
`lightgbm` is installed. It is declared in `pyproject.toml` but was missing from the
environment, which caused 4 failures and 8 errors.

Works (tested on fixtures): contracts C01 to C16, manifest and split with leakage
tests, T2.A1 acquisition descriptors, T2.A2 audit and stable pairs, T3 feasibility,
measurement and graph counts, T4 reference, decision, B24 and graph, T5 E22 to E24
and E28, T6 E25, E26 and graph ablation, T7.A1 prereg, reproduce and number audit.

Missing:
- Workstream B (KVS): N1 reader, T2.B1 zones on this branch, C08 features, scorer S4,
  Paper 1. The dev kit is on KVS's unmerged branch `t0-b1-devkit`.
- Interface gap: KVS's NIH C01 table leaves `rows` and `cols` at 0, so RLE decoding
  fails. The dev-run script fills them from CheXmask Height and Width.
- Open items in `KNOWN_ISSUES.md`: C11 path mismatches between T3, T4 and T5 configs;
  `inputs.py` overlaps `pairs.py`; `w_max` and `absent_threshold` unset; the OOD rule
  makes about 20% of rows indeterminate; 34 thresholds marked TO VALIDATE.

Needs real data: everything from T1.A1 on (MIMIC-CXR, MS-CXR-T, Chest ImaGenome,
PadChest, CheXpert Plus), including the posture reader and benchmark lists.
