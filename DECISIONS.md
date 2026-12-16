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
