# Decisions

One entry per decision that changes a contract, the split, a threshold or the method.
Format: ID, date, decision, reason, who signed off.

## D-P0-1 (2026-12-16) Configuration system
Plain YAML validated with pydantic v2 (`src/cxr/config.py`), not hydra. Reason: fewer moving
parts, unknown keys are rejected, configs are copied verbatim into run records.
Sign-off: Saad, KVS (pending).

## D-P0-2 (2026-12-16) Contracts v1.0
Schemas C01 to C14 written from the implementation plan, Section 4. Additions beyond the plan:
- C07 `zones` has a `mask_rle` column (the plan says masks are stored as RLE).
- C08 is stored as an index table (`dicom_id, zone, shard, row`) plus `.npy` shards; the
  encoder id, checkpoint hash and preprocessing config are required header fields.
- C12 `state` is one of present / absent / uncertain (methodology, Paper 1 output).
- C13 `decision` is one of stable / worse / new / improved / resolved / indeterminate, and
  `reason` is required when the decision is indeterminate.
- C14 run registry columns fixed (see `contracts/C14_run_registry.schema.json`).
- C01-C04 (images, studies, pairs, retakes) are not split-dependent: the split (C05) is built
  from them, so they cannot carry its hash. Tables derived after the split carry the hash.
- Extra rule checks: no pair with prior == current study; UNM rows cite no sentences.
Sign-off: Saad, KVS (pending).

## Split hash
Not set yet (T1.A2).

## D-T0B1-1 (2026-12-18) CheXmask RLE order & C01 view normalization
- **CheXmask RLE order:** Real `ChestX-Ray8.csv` RLE masks are **row-major (`order="C"`)**, not column-major (`order="F"`). Visual inspection in M7 (`reports/figures/devkit_masks.png`) caught 90° transposed masks under `order="F"`; `encode_rle`/`decode_rle` in `src/cxr/shared/zones.py` were updated to `order="C"` and re-verified on `devkit_masks.png` and `zones.parquet` bounding boxes.
- **Malformed RLE:** `decode_rle` pairs starts and lengths with `zip(..., strict=True)`, so an odd-length RLE raises `ValueError` instead of being silently truncated (unit test `test_decode_rle_odd_length_raises_value_error`).
- **C01 `view` normalization:** `_norm_view` in `src/cxr/shared/devkit.py` returns `"UNKNOWN"` (uppercase) to match `contracts/C01_images.schema.json`.
- **Manual M7 visual verification:** KVS inspected `reports/figures/devkit_masks.png` by eye after the `order="C"` fix and confirmed the mask **orientation** is correct (no 90° transpose). This was an orientation check only; anatomical alignment of the masks against the original X-rays was **not** verified.
- **T0.B1 real-data counts:** `115,839` images/studies (`112,120` NIH + `3,719` TAIX-Ray), `34,524` patients, `81,315` pairs, `1,009,080` zone rows, `2,000` NIH & `2,000` TAIX-Ray subset images (`reports/tables/devkit_counts.json`).
Sign-off: KVS (2026-12-19).
