# T1.B2 Requirement Verification Questions

Validation of N1 and confirmation of the finding list. The T1.B1 version of this file is kept as `t1-b1-requirement-verification-questions.md`.

Status: all six questions were answered by KVS on 25 Dec 2026, and Part 2 is agreed.

**Words used here**

- **Bar:** the test from the task card. A finding stays in the finding list F if its macro-F1 on POS, NEG and UNM is at least 0.80.
- **Set aside:** a study and finding is left out of the bar and counted in the results. It is never turned into UNM, and its score is still shown separately.

**Sources** (documentation only, no data): the PhysioNet pages of Lunguage 1.0.0 and Chest ImaGenome 1.0.0, and the Chest ImaGenome paper (arXiv 2108.00316). They describe the gold sets. The files themselves stay NOT VERIFIED until you have them.

## Part 1. Questions

### Q1. What is the "overall macro-F1" of gate G-P1?

**Gap:** main3.pdf blocks the gate if "N1 macro-F1 below 0.70 overall", without saying how it is computed. Every finding in the proposed F already has at least 0.80, so an average over F alone could never fall below 0.70.

- A. **(Recommended)** For each gold set, average the macro-F1 of all findings (up to 8) that have enough gold examples. The gate looks at the lower of the two gold sets. The result says how many findings are in the average, and the average over F is shown beside it. *Reason: the gate can then really fail, and the two gold sets are not pooled (your answer A3).*
- B. Average over the proposed F only.
- C. As A, but the gate looks at the mean of the two gold sets.
- D. For each gold set, add up the tables of all findings and compute one macro-F1. Common findings then count more than rare ones.
- Other (please describe).

[Answer]: A.

### Q2. How many gold examples does a state need, and what happens below that?

**Gap:** your answer A4 leaves the number open. An example is one study with that gold state for the finding. As a rough guide, a measured recall of 0.80 is uncertain by about ±0.18 with 20 examples, ±0.14 with 30 and ±0.11 with 50.

- A. **(Recommended)** 30 studies. If POS, NEG or UNM has fewer, the finding gets "not enough gold" in that gold set and no macro-F1. The F1 of each state is still shown. *Reason: an average over two states is not the same measure as the bar, and with 50 the rare findings would probably never be decided.*
- B. As A, with 20 studies.
- C. As A, with 50 studies.
- D. 30 studies, but average the remaining states and mark the result "partial". KVS and Saad still decide.
- Other (please describe).

In every option the number is in the config, marked TO VALIDATE, and the number of patients is shown beside the number of studies.

[Answer]: A.

### Q3. ImaGenome has no "uncertain". How should N1's UNC be scored there?

**Conflict with your answer A2:** the ImaGenome paper says "Probable relation is still defined to be true" and that uncertain relations were not annotated. So "possible small effusion" is present in the gold set and UNC in N1. Under A2 this counts as wrong, although N1 read the report correctly.

- A. **(Recommended)** For ImaGenome only, count N1's UNC as POS for the bar, and show the strict A2 score beside it. Lunguage keeps A2, because it marks tentative findings. *Reason: this is the gold set's own rule, no row is dropped, and a UNC where the gold says NEG or UNM is still wrong.*
- B. Keep A2 for both gold sets. Findings that are often written with "likely" or "possible" may then leave F for this reason alone.
- C. Leave out the ImaGenome rows where N1 says UNC. Not advised: a reader could then avoid errors by saying UNC.
- D. Judge POS on Lunguage only, and use ImaGenome for NEG and UNM.
- Other (please describe).

[Answer]: A.

### Q4. Lunguage calls a resolved finding positive. N1 calls it NEG. What counts?

**Conflict:** the Lunguage page says that "resolved effusion" is annotated as Positive, with the change noted in its column for improved findings. N1 gives NEG (T1.B1, decision D4), because the finding is no longer there.

- A. **(Recommended)** Set these cases aside: the gold is positive, the change column has a word from a short list in the config ("resolved"), and the study has no other positive entry for that finding. *Reason: this is a difference in definition, not a reading error. Setting it aside favours neither side, and the choice depends only on the gold, never on N1's answer.*
- B. Use the gold as it is. N1 is wrong in each of these cases.
- C. Turn these gold entries into NEG, as in N1. This changes the gold in favour of our reader.
- D. First only count these cases, without any score, and decide then. This needs one more unlocked run.
- Other (please describe).

[Answer]: A.

### Q5. ImaGenome may add "lung opacity" to other findings. How should lung opacity be scored?

**Possible conflict:** the paper says that a region with consolidation "also has lung opacity" in its graphs, even if the report does not use the word. N1 gives `lung_opacity` only when the report names it, otherwise UNM. The documentation does not say whether the gold file also has these added entries.

- A. **(Recommended)** Set `lung_opacity` aside in ImaGenome studies where the gold says lung opacity is present together with consolidation, atelectasis or oedema. The list is in the config, TO VALIDATE. *Reason: in these studies we cannot tell whether the report names an opacity. The choice depends only on the gold.*
- B. Use the gold as it is. If the entries were added, `lung_opacity` would probably fail the bar because of the definition.
- C. Turn these gold entries into UNM. This would also delete opacities that the report really names.
- D. First only count these cases, without any score, and decide then. This needs one more unlocked run.
- Other (please describe).

[Answer]: A. Note beside the lung_opacity score that this rule can only lower its POS precision on ImaGenome, because true positives are set aside and false positives stay.

### Q6. One list of 50 disagreements, or 50 for each gold set?

**Gap:** the card asks for "the 50 largest disagreements" and does not mention two gold sets. Lunguage has about three times as many reports (1,473 against 500), so it could fill a common list.

- A. **(Recommended)** One list of 50: 25 from each gold set, in your order A6. If one set has fewer than 25, the other fills the rest. *Reason: it stays with the card's 50, so you read as few reports of test patients as possible, and you still see both gold sets.*
- B. 50 for each gold set, so up to 100.
- C. One list of 50 in your order A6, whatever the gold set.
- D. 50 from Lunguage only, because only Lunguage marks uncertainty.
- Other (please describe).

[Answer]: A.

## Part 2. Settled without a question

Tell me if you disagree with any line.

| Topic | How it is handled | Settled by |
|---|---|---|
| Lunguage entries marked past history, other source or assessment limitation | Keep them with their state, count them, and show a second score without them. The second score does not decide the bar | Lunguage defines its status as "present or absent in the current study", so these marks do not change it |
| Committing real results | Real tables, lists and registry rows stay out of commits until you approve them | Your message of 25 Dec 2026 |
| Backend | `patterns`, unless CheXbert has passed its check on the approved machine first. The results name it | Your message of 25 Dec 2026 |
| Opening gold patients' reports | D-T1B2-1 | Your message of 25 Dec 2026 |
| Which studies count as annotated | Every study id in the gold file, read before anything is filtered. The number is compared with the documented one (ImaGenome 500, Lunguage 1,473) and a difference is reported | Task card; the numbers come from the documentation |

## Part 3. Not documented

These points can only be checked when you have the files. The mapping config marks them NOT VERIFIED, and an unknown column or value is never dropped silently.

1. The column names and the separator of the ImaGenome gold attributes file.
2. The full list of section names in Lunguage, and whether its history rows are in the file.
3. How each gold set marks a normal heart (N1: NEG) and "the lungs are clear" (N1: UNM). They are scored as the gold stands. A difference would show up as confusion between NEG and UNM.
4. Whether ImaGenome repeats a finding for the larger region, for example for the right lower zone and the right lung. This matters only at zone level, which you approve with the execution plan.
