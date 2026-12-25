# T1.B1 Requirement Verification Questions

Four-state report reader N1. The T0.B1 version of this file is kept as `t0-b1-requirement-verification-questions.md`.

## Part 1. Already answered by KVS (D1 to D12, 25 Dec 2026)

| ID | Topic | Answer in one line |
|---|---|---|
| D1 | Public functions | The card's five functions plus `sections(raw)`; `label_sentence` takes one argument; a sentence id is a position from 0 |
| D2 | Valid pairs (G1) | The 43 pairs of `c1_valid_zones`, PROVISIONAL, kept equal by a test |
| D3 | Rows | One row per study and valid pair, including UNM; invalid pairs get no row and are counted |
| D4 | States (G2, G3) | Resolved is NEG, possible is UNC, clear lungs are UNM, normal heart size is NEG, heart size without a judgement is UNC |
| D5 | Negation | Covers whole lists and stops at "but" |
| D6 | Zones (G5) | Per finding and per clause; `zone_inferred` is False only when side and level are both given, or for CS |
| D7 | Retrocardiac | LLZ, or RLZ if right, with `zone_inferred=True` |
| D8 | Aggregation (G5) | POS beats UNC beats NEG; unlocalised mentions still spread, and are counted |
| D9 | ImaGenome (G4) | Invented input; overrides text POS and NEG only |
| D10 | Sections (G8) | FINDINGS and IMPRESSION; otherwise the whole report without history-type sections |
| D11 | Backends (G2) | `chexbert`, `patterns` and a test double; never a silent fallback |
| D12 | Script (G7, G9). Saad approved leaving out test patients (D-T1B1-2). | `scripts/t1b1_labels.py`, test patients left out by default, shards, resume, merge |

G6 (sentence ids) is answered by the C06 contract: a list of integers.

D13 to D20 were added by KVS on 25 Dec 2026 with the answers below. They are written out once, in requirements.md, as R13 to R20. Saad approved D15 (D-T1B1-3). KVS added M1 to M9 on the same day; they are R22 to R30.

## Part 2. Questions

Q1 to Q4 came from conflicts between a decision and the repository, a contract or main3.pdf. Q5 and Q6 came up while adding D13 to D20. All six are answered.

### Q1. Does the labeller read whole sentences or clauses?

**Conflict:** main3.pdf says "CheXbert run locally per sentence". D6 assigns zones per clause. In "Small right effusion, no left effusion", a sentence-level labeller can give only one state for effusion, so one side would be wrong.

- A. **(Recommended)** Label each clause. `label_sentence` still accepts a full sentence and merges its clauses (POS beats UNC beats NEG). *Reason: states and zones then come from the same piece of text, and Saad's N2 already calls `label_sentence` on clauses.*
- B. Label the whole sentence, as the card says, and use clauses only for zones.
- C. `patterns` labels clauses; `chexbert` labels whole sentences.
- D. Label the sentence, and label its clauses only when they name the same finding more than once.
- Other (please describe).

Cost of A: CheXbert's README describes whole reports as input, so clauses are further from what it was made for. T1.B2 would measure this.

[Answer]: A. Recorded as a departure from main3.pdf and approved by Saad (D-T1B1-1). A sentence with one clause must be labelled exactly as a whole sentence.

### Q2. How should the `chexbert` backend run the model?

**Conflict:** CheXbert's `requirements.txt` pins torch 1.4.0 and transformers 2.5.1. Our `environment.yml` has Python 3.11 and `pytorch>=2.3`. CheXbert's own code and our environment cannot share those versions.

- A. **(Recommended)** Write our own small loader that uses our torch and transformers, imported only when `chexbert` is chosen. *Reason: one environment, and no report text is written to temporary files.* I can test it here only with a fake model. You would try the real weights on Kaggle with invented reports, after checking the licence.
- B. Run CheXbert's own `label.py` in a separate environment. It reads and writes CSV files that contain report text, so those files must stay on the approved machine and be deleted afterwards.
- C. Build only the interface and the missing-weights error now. Add the loader when you have the weights and the licence.
- D. Put CheXbert's old versions into our environment. This would break the pinned setup.
- Other (please describe).

[Answer]: A. Our own code, not a copy. torch and transformers are imported only for `chexbert`. All files are local. `weights_only=True`. A missing or unexpected weight name is an error. NOT VERIFIED until our loader and CheXbert's original code give identical labels on Kaggle.

### Q3. What if a report names a finding only in zones that are not valid for it?

**Conflict:** main3.pdf says "UNM if no mention". With D3, "right apical effusion" gives no valid zone, so every effusion row of that study becomes UNM although effusion **was** mentioned.

- A. **(Recommended)** Keep D3: the rows are UNM, and the run reports how many studies and findings are affected. *Reason: it is the choice you made, it never invents a location, and the count shows whether it matters.*
- B. Write UNC in all valid zones with `zone_inferred=True`, meaning "mentioned, place unclear".
- C. Give the mention's state to all valid zones with `zone_inferred=True`.
- D. Write no rows for that finding in that study. Saad's code reads a missing row as UNM, so the effect there is the same as A.
- Other (please describe).

[Answer]: A. States are per zone, so UNM is correct for the valid zones that were not named. Keep the counter.

### Q4. What about a study with no readable report?

**Conflict:** D3 gives "each study" one row per valid pair. In C02, `report_path` can be null, and a file can be missing. UNM means "the report does not mention it", which is not true when there is no report.

- A. **(Recommended)** Write no rows for that study and count it by reason (no path, file missing, unreadable). *Reason: C06 then only holds statements about reports that were read.*
- B. Write UNM rows for every valid pair.
- C. Stop the run at the first unreadable report.
- D. Skip studies without a path, but stop if a path is given and the file is missing.
- Other (please describe).

[Answer]: A. Also no rows for an empty file or no usable text after section extraction. Count by reason. If no report could be read, the run ends as failed.

### Q5. What if the shared location comes after the list?

**Gap:** D15 covers a finding that *follows* a located one. In "Atelectasis and effusion at the left base", the location comes last. Atelectasis has no location of its own and follows nothing, so it would be POS in all six of its zones, including the right lung.

- A. **(Recommended)** Use D15 in both directions: atelectasis takes the side only (LUZ, LMZ, LLZ) with `zone_inferred=True`. *Reason: the same caution as D15, and it keeps the finding out of the wrong lung.*
- B. Give the earlier finding the full location: atelectasis in LLZ with `zone_inferred=False`.
- C. Leave it unlocalised: all six zones, `zone_inferred=True`, counted.
- Other (please describe).

[Answer]: A. The backward direction is TO VALIDATE and counted separately.

### Q6. What if safe loading refuses the official CheXbert file?

**Fact:** with our installed torch 2.16, `weights_only=True` refuses files in the format used before PyTorch 1.6. I tested this with a tiny invented file. CheXbert was built with torch 1.4.0, so its file probably has that format. I cannot check without the file.

- A. **(Recommended)** If it is refused, convert it once on Kaggle: load it there, save only the weights in the new format, and record the SHA-256 of both files. Our loader then reads only the converted file, still with `weights_only=True`. *Reason: this runs the file's pickled code once, where there is no patient data, and the comparison with CheXbert's original code has to load that file there anyway.*
- B. Allow `weights_only=False` in our loader. The pickled code would then run on the machine that holds the real reports.
- C. Stop using `chexbert` if the file is refused, and choose `patterns` explicitly for the real run.
- Other (please describe).

[Answer]: A. Convert only on Kaggle. Record the SHA-256 of the original and the converted file.

## Part 3. Assumptions

They are listed once, in requirements.md, section 6.
