# T1.B2: the real run of the N1 validation

For KVS, on the approved machine. Nothing in this guide has been run on real data yet, so file names, column names and
times are NOT VERIFIED. The rules are in `DECISIONS.md`, D-T1B2-1 and D-T1B2-2.

`python` means the Python of the project environment. Run every command from the repository root.

## 1. Before you start

All of these must be true:

- [ ] D-T1B2-2 has the status APPROVED in `DECISIONS.md` on this machine (approved 2026-12-26: KVS, with Saad's permission,
      relayed by KVS).
- [ ] The branch with this script is merged or checked out, and `git status` is clean.
- [ ] `data/processed/manifest/studies.parquet` (C02, T1.A1) and `data/processed/split/split.parquet` (C05, T1.A2) are the
      real tables, and Saad has frozen the split hash.
- [ ] The MIMIC-CXR reports are in `data/raw/mimic-cxr-reports/`.
- [ ] The two gold sets are in the folders named in `configs/shared/n1_gold_map.yaml`, downloaded with your own access.
- [ ] `python -m pytest tests/unit/test_n1_gold.py tests/unit/test_n1_validation.py` passes on this machine.

Do not run `check` earlier with an older version of the script. If the code changes after a check, the next run stops
until `DECISIONS.md` has a note about it.

## 2. Settings that only you change

In `configs/shared/n1_validation.yaml`, on this machine only. Do not commit these changes.

| Key | Value | When |
|---|---|---|
| `include_test` | `true` | before the first `check` |
| `rules_signed` | `true` | before `score`; D-T1B2-2 is approved (section 1) |
| `mode` | `check`, later `score` | `score` only after section 4 |

The numbers under `rules` stay as they are. Changing one needs a new decision entry and a new round.

## 3. `check`: read the gold sets

`check` never runs N1 and opens no report. You may repeat it. The lock is opened for this one command only.

Linux:

```bash
CXR_UNLOCK_TEST=1 python scripts/t1b2_n1_validation.py --config configs/shared/n1_validation.yaml
```

Windows PowerShell:

```powershell
$env:CXR_UNLOCK_TEST="1"
python scripts/t1b2_n1_validation.py --config configs/shared/n1_validation.yaml
Remove-Item Env:CXR_UNLOCK_TEST
```

**The first run will stop**, because nobody has published the column names of the ImaGenome gold file. This is expected:

1. Open `data/interim/t1b2/round_1/mapping_misses.csv`. It lists the columns of the file.
2. Fill in `imagenome: columns` in `configs/shared/n1_gold_map.yaml`: patient, study, finding, state, place.
3. Section: if the file has a section column, name it. If not, write `sentences_file` and fill in `sentence` and the
   columns under `sentences`. Write `absent` only if the two files cannot be joined.
4. Run `check` again.

## 4. Before `score`: review what the mapping does not know

**This step decides whether the score is fair.** An entry with an unknown section or an unknown finding name is not used.
The study then reads as UNM for that finding, although the expert wrote something. If N1 finds it, N1 is counted as
wrong. So every name that is overlooked here lowers N1's score.

An overlooked word for "resolved" does the same. The gold calls a resolved finding positive and N1 calls it NEG. The case
is only set aside if the word is listed under `resolved`.

`mapping_misses.csv` has these kinds of rows. Do not go on before every kind with a **Yes** is reviewed.

| `kind` | What to do | Must be done before `score` |
|---|---|---|
| `section` | Put **every** name into `sections: use` (findings, impression) or `leave_out` (history, indication) | **Yes, all** |
| `finding` | Put **every** name into one of the 8 `findings`, or into `other_findings` | **Yes, all** |
| `place` | Put it under its zone, side or `unknown`. If you leave it out, its zones are not scored; the study level is not affected | Useful |
| `change` | Lunguage: read **every** row. Put a phrase into `resolved` only if it says that the finding is completely gone, not for "decreased" or "partially resolved". Only whole phrases count | **Yes, all** |
| `other finding` | Not a miss. It shows how often each other name occurs at each place. Look at **`normal`** in ImaGenome: if it stands at the cardiac silhouette, it probably marks a normal heart. Then talk to Saad before `score`, because N1 reads a normal heart as NEG | **Yes, `normal`** |

- [ ] No row of kind `section` is left.
- [ ] No row of kind `finding` is left.
- [ ] Every row of kind `change` is reviewed, and the phrases that say "completely gone" are in `resolved`. The other rows
      stay in the file after the review. That is correct.
- [ ] The rows for `normal` are reviewed.
- [ ] You have confirmed the "not validated" findings: those with `enough gold` NO in **both** gold sets in the last `check`.
      They stay in F, marked "not validated" (D-T1B2-2). Look at findings just above the minimum too: `score` leaves out
      reports that cannot be read, so it may count a few studies fewer.
- [ ] `check` shows the documented numbers (500 and 1,473 studies), or you know why not.
- [ ] "report file missing" and "not in C02" are close to 0, or you know why not.
- [ ] `status` in `n1_gold_map.yaml` says that you checked it, with the date.
- [ ] `check` has run once more **after the last change** of the mapping. `score` accepts only the mapping that was checked last.

Decide from the gold side alone. Do not look at what N1 says about these reports.

## 5. `score`: once per round

Set `mode: score` and use the same command as in section 3. All checks come first; the scores appear only at the end.

- If the run stops before it shows a score, you may repeat it.
- After a score the round is closed. Another run needs a new entry in `DECISIONS.md` and `round: 2` with `round_entry`.

| File | Content | May be committed? |
|---|---|---|
| `reports/tables/n1_validation.csv` | all scores with intervals | only after you approve it; git ignores it until then |
| `reports/tables/n1_validation_info.json` | hashes, backend, counts, proposal | only after you approve it; git ignores it until then |
| `data/interim/t1b2/round_1/decision_entry.md` | draft for `DECISIONS.md` | the text, after you and Saad agree |
| `data/interim/t1b2/round_1/disagreements.csv` | at most 50 cases, **with patient and study ids** | **never** |
| `data/interim/t1b2/round_1/mapping_misses.csv` | names from the gold files | **never** |
| `data/interim/t1b2/runs/` | run records of this task | **never** |
| `runs/test_unlock_log.txt` | every time the lock was opened | **never**; G-P4 and T4.B3 look at it on this machine |

## 6. What may leave the machine

- **Never**, also not to an AI service: reports, rows of the gold files, `disagreements.csv`, `mapping_misses.csv`, ids,
  screenshots of any of these.
- **Scores and counts on the screen** hold no ids and no text. Whether small counts may be shared is TO VALIDATE against
  the data use agreements. If in doubt, ask the mentor first.
- **The script's own error messages** hold no ids and no text. You recognise them by the last line, which names one of
  these: `GoldError`, `RoundError`, `LeakageError`, `TestLockError`, `NothingReadError`. Copy only that last line, nothing
  above it.
- **Every other Python error is unexpected** (for example `KeyError`, `ValueError`, `ParserError`). It may show ids or
  words from a report. **Never** copy it, send it or paste it into an AI service, not even in part.
- Run the commands in a plain terminal, not in one that an AI assistant can read.

## 7. Afterwards

1. Check that the lock is closed. `echo $CXR_UNLOCK_TEST` (PowerShell: `echo $env:CXR_UNLOCK_TEST`) must show nothing.
2. Undo the changes in `configs/shared/n1_validation.yaml`. Keep the changes in `n1_gold_map.yaml`. It should hold only
   names of columns, findings and places; read the difference before you commit it.
3. Read the reports behind `disagreements.csv`, at most 50 (D-T1B2-1), and fill in the form below.
4. Do not change N1 because of what you read there without a new decision entry.
5. Decide with Saad: keep or remove each finding, then sign the entry in `DECISIONS.md`. The script changes nothing itself.

## 8. If the run stops

| Message | Meaning | What to do |
|---|---|---|
| `refusing to read test data` or `needs include_test: true` | the lock is on | sections 2 and 3 |
| `columns are not filled in the mapping` or `are not in the file` | column names | section 3 |
| `do not match exactly one sentence` | the two ImaGenome files do not fit with this sentence id | try the other id column; `absent` only as a last step |
| `state or certainty that the mapping does not know` | a new value in a state column | look at `mapping_misses.csv`, add it under `states` or `certainty` |
| `benchmark patients not in test/flagged` or `missing from the split` | a gold patient is not in the test split | stop, tell Saad (T1.A2) |
| `score needs a finished check` | the mapping or the code changed after the last check | run `check` again |
| `the code changed since the last run` | a file of the code is different | a bug fix that changes no rule: a dated note in `DECISIONS.md` with the commit, and `code_fix_commit`. Anything else: new entry and new round |
| `changed since the first run of round` | a rule, the seed, the backend or the split hash changed | undo it, or new entry and new round |
| `round 1 has a score` | the round is closed | new entry and new round |
| any error that section 6 does not list as the script's own | unexpected; it may show ids or report words | keep it on this machine (section 6) |

## 9. Form for the error notes

One line per disagreement that you read. No ids, no dates, no words from the report. Gold set and rank are enough to find
the case again in `disagreements.csv` on the approved machine.

| Gold set | Rank | Finding | Gold | N1 | Who is right (gold, N1, unclear) | Cause | Note in your own words |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

Causes: negation, uncertainty wording, side or zone, finding word unknown to N1, wrong section, comparison or resolved
finding, mapping of the gold name, error in the gold, other.
