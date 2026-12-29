# T2.B2: RAD-DINO was pretrained on MIMIC images

DRAFT by KVS, for Saad and the mentor, 2026-12-29. Not sent. This note blocks nothing. The open point is in `KNOWN_ISSUES.md`, section T2.B2.

**The point.** Risk V9 in main2.pdf says that the encoder's pretraining overlaps the *external* test images. It also overlaps our own MIMIC test patients, and
V9 does not say so. main3.pdf, card T2.B2, names MIMIC as pretraining data, but not that our test patients are among it. By the estimate below, at least about 83% of our frontal MIMIC test films were seen in pretraining.

**The calculation.**

| Step | Number | Source |
|---|---|---|
| Images in MIMIC-CXR-JPG | 377,110 | main3.pdf, card T1.A1 |
| MIMIC images in the pretraining | 368,960 | model card of `microsoft/rad-dino` |
| MIMIC images not used, at most | 377,110 - 368,960 = 8,150 | |
| Our frontal films | about 240,000 | main3.pdf, section 3.1 |
| Frontal test films | about 20% of 240,000 = 48,000 | `configs/shared/split.yaml`: test has 20 of 100 parts of the patients |
| Of these seen in pretraining, at least | 48,000 - 8,150 = 39,850, or about 83% | |

The last step takes the most careful case: all 8,150 unused images are frontal films of our test patients. The true share is probably higher.

**These are estimates.** 48,000 and 83% can only be checked when the real split exists. The calculation also assumes that both totals count the same collection. The
model card says that the validation and test images of another model (MAIRA) were left out. We have not checked which ones. The authors publish a list of the
pretraining images. It contains MIMIC image ids, so we do not download it to Kaggle or to a private PC.

**What this does and does not mean.**

- The pretraining used images only, no reports and no labels. So no MIMIC test label has leaked into the features.
- The published checkpoint was chosen by linear probing, so with labels, on validation sets of the paper's evaluation datasets (model card). The paper (arXiv 2401.10815, section 2.1.1) names VinDr-CXR,
  CANDID-PTX and RSNA-Pneumonia. VinDr-CXR is our external test. Which of its images were used is NOT VERIFIED.
- The features may still fit these films better than films from a new hospital. Results on MIMIC could therefore look somewhat too good.
- All methods that we compare on MIMIC use the same features. Differences between them are less affected than absolute numbers.
- VinDr-CXR is not among the five datasets on the model card.

**Question to you.** Should V9 and the limitations section of both papers name MIMIC as well? Proposed sentence:

> RAD-DINO was pretrained, without labels, on images from MIMIC-CXR, CheXpert, NIH ChestX-ray14, PadChest and BRAX. By the published image counts, this includes
> most of our MIMIC-CXR test images.

Source of the model card: https://huggingface.co/microsoft/rad-dino, revision `110cbc18d5133582e320b43d53bf5c44e410c936`, read on 2026-12-29.
