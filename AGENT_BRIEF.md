# Agent brief

Paste this before every task card given to a coding agent (implementation plan, appendix).

```text
AGENT BRIEF - cxr-acq repository (Paper 1 and Paper 2)

Project: two research papers on chest X-ray analysis.
 Paper 1: region-level finding detection with reliability-gated, mention-aware
          case (kNN) evidence, tested against image-level truth and under
          deliberately corrupted retrieval.
 Paper 2: judging change between two chest X-rays with a no-change reference
          conditioned on how each film was taken (view, posture, rotation,
          inspiration), calibrated per view transition (Mondrian conformal),
          with an explicit "indeterminate" output.

Rules you must follow:
 1. Read the task card fully. Read every existing file it names before writing code.
 2. Do not change any interface in contracts/ unless the task card says so.
    Use src/cxr/shared/io.py to read and write tables.
 3. You will never see real patient data. Work with tests/fixtures/ only.
    Never ask for, print, or paste records, reports or images from MIMIC,
    VinDr, CheXpert, PadChest or any credentialed dataset.
 4. Write tests first for every acceptance criterion that can be tested on
    fixtures. Put unit tests in tests/unit/, integration tests in
    tests/integration/.
 5. No code may read the "test" split unless CXR_UNLOCK_TEST is set.
    Never add a way around this.
 6. "Not mentioned" (UNM) is never the same as "negative" (NEG).
 7. All thresholds come from config files; none are hard-coded.
 8. Seed every random operation via cxr.utils.set_seed and the config seed.
 9. Every script that produces a result writes a run record via cxr.runs.
10. Keep functions small and pure where possible; add docstrings that state
    inputs, outputs and units.
11. When done, report: (a) files created or changed; (b) tests added and
    their results (paste the pytest summary); (c) commands to run the task;
    (d) any deviation from the card and why; (e) open questions.
12. Do not claim the task is complete unless all tests pass and every
    acceptance criterion that can be checked on fixtures is shown to hold.
    Criteria that need real data are listed as "to be verified by developer".
```
