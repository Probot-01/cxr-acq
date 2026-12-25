# T1.B1: notes for Saad

The report reader N1 (`src/cxr/shared/reports_n1.py`) and the script that writes C06 (`scripts/t1b1_labels.py`) are ready for your review. They are tested on invented reports only. None of your files were changed.

## To use N1 in N2

Set `settings.reader: n1` in `configs/paper2/n2.yaml` once T1.B1 is merged. Your `make_reader` works with it as it is, and a test checks that its sentence ids equal the ones in C06. Before that, call `reports_n1.configure(<run config>)`. Without it N1 uses the real config and needs the CheXbert weights.

N2 asks for one clause at a time. With CheXbert this gains nothing from batches and may be slow.

## Pending: CheXbert

- **The check has not run.** Clause 5 of CheXbert's licence forbids moving the software to another location without Stanford's written permission, so it cannot run on Kaggle or Colab. It may run later on the approved machine, or on Kaggle after written permission. Until then the `chexbert` backend is NOT VERIFIED. Steps: `docs/t1b1_kaggle_checks.md`.
- **We have to decide together before the real run:** wait for this check, or use `patterns`, the fallback named in main3.pdf. The script never switches by itself.
- **Question for the mentor:** clause 6 says that programs based on CheXbert belong to Stanford. Does this concern our own loader, which was written from the public description?

## Please decide or confirm

1. **D-T1B1-1, addition:** a clause without its own finding word gets the word of the clause before it, in memory only: "none on the left" becomes "no effusion on the left".
2. **D-T1B1-3, other direction:** in "Atelectasis and effusion at the left base", the atelectasis takes the left side.
3. **Finding list:** N1 counts "infiltrate", "infiltrates" and "infiltration" as `lung_opacity`. `finding_terms` in `n2.yaml` does not have them.
4. **Airspace disease** is consolidation in both our lists. CheXpert's list puts it under lung opacity.
5. **Registry:** `runs/registry.csv` now has five rows from the synthetic run, one of them a failed run.

## Differences that can affect N2 and N5

- **Fewer details reach N2.** N2 splits clauses itself. The added finding words, the side of a RIGHT LUNG or LEFT LUNG heading, and `zone_inferred` do not reach it.
- **More sections are recognised.** N1 also reads CONCLUSION, misspelt headers and exam titles such as "CHEST, TWO VIEWS". It does not read WET READ, ADDENDUM or RECOMMENDATION.
- **Negation window.** N2 looks three words back for a negation. N1 has no such limit, so they can disagree on long sentences.
- **Retrocardiac.** N1 uses the left lower zone (right if stated). N5 uses both lower zones.
- **Lingula.** N1 uses the left middle zone. N5 does not have the word.

## Still missing on your side

`configs/reproduce/paper2.yaml` lists the step `t1b1_n1_labels` as pending, without a config. It is `configs/shared/n1.yaml`.
