"""Invented reports for the T1.B1 report reader. Every sentence is made up; no real record was used.

``LAYOUT_REPORTS`` copies the *layout* that the public MIMIC-CXR section parser expects (upper-case
headers after one leading space, blank lines that hold one space, "FINAL REPORT", "___" for removed
names and dates). Each entry says which findings the reader must label; all others are UNM.
"""

from __future__ import annotations

import random
import re
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from cxr.shared.io import write_table

TITLE = " " * 33 + "FINAL REPORT"


@dataclass(frozen=True)
class LayoutReport:
    name: str
    raw: str
    expect: dict[str, str]                       # finding -> state; findings left out must be UNM
    features: frozenset[str] = field(default_factory=frozenset)


def layout(*blocks: str, title: bool = True, width: int = 62) -> str:
    """Join blocks as MIMIC-style text: one leading space, wrapped lines, blank lines holding a space.
    Lines inside a block that are separated by a newline stay separate lines."""
    out = [TITLE] if title else []
    for block in blocks:
        for line in block.split("\n"):
            out += [" " + w for w in (textwrap.wrap(line, width) or [""])]
        out.append(" ")
    return "\n".join(out) + "\n"


def _r(name: str, expect: dict[str, str], features: str, *blocks: str, **kw) -> LayoutReport:
    return LayoutReport(name, layout(*blocks, **kw), expect, frozenset(features.split()))


EFF, CON, ATE, OPA, OED, PTX, NOD, HEART = (
    "pleural_effusion", "consolidation", "atelectasis", "lung_opacity", "pulmonary_oedema", "pneumothorax",
    "nodule_mass", "enlarged_cardiac_silhouette")

LAYOUT_REPORTS: list[LayoutReport] = [
    _r("plain", {EFF: "POS", ATE: "POS", PTX: "NEG", HEART: "NEG"}, "findings impression history wrapped",
       "EXAMINATION:  CHEST (PA AND LAT)", "INDICATION:  ___-year-old with cough, rule out pulmonary edema.",
       "COMPARISON:  ___.",
       "FINDINGS:  There is a small right pleural effusion with adjacent atelectasis at the right base. "
       "No pneumothorax is seen. The heart is normal in size.",
       "IMPRESSION:  Small right pleural effusion."),
    _r("history_not_read", {CON: "NEG"}, "findings history bare_header",
       "HISTORY:", "Known pneumothorax and lung mass.", "FINDINGS:  No focal consolidation."),
    _r("conclusion", {OPA: "POS"}, "conclusion", "TECHNIQUE:  Single portable view.",
       "CONCLUSION:  Patchy left lower lobe opacity."),
    _r("combined", {EFF: "NEG", PTX: "NEG", NOD: "POS"}, "combined",
       "REASON FOR EXAM:  Follow-up of consolidation.",
       "FINDINGS AND IMPRESSION:  Nodule in the left upper lobe. No effusion or pneumothorax."),
    _r("combined_slash", {OED: "POS", HEART: "POS"}, "combined",
       "FINDINGS/IMPRESSION:  Moderate cardiomegaly with mild pulmonary edema."),
    _r("misspelt", {ATE: "POS", EFF: "NEG"}, "misspelt", "INDICATION:  Fever, assess for consolidation.",
       "FINIDNGS:  Linear left basilar atelectasis.", "IMPRESSOIN:  No pleural effusion."),
    _r("exam_title", {EFF: "POS", HEART: "POS"}, "exam_title", "CLINICAL INFORMATION:  Pneumothorax after biopsy.",
       "CHEST, TWO VIEWS:  The cardiac silhouette is enlarged. Small bilateral pleural effusions."),
    _r("exam_title_portable", {PTX: "POS"}, "exam_title", "PORTABLE CHEST:  Small left apical pneumothorax."),
    _r("empty_exam_title", {CON: "POS"}, "empty_exam_title findings",
       "PA AND LATERAL CHEST:\nCOMPARISON:  ___.", "FINDINGS:  Right middle lobe consolidation."),
    _r("empty_exam_title_only", {OPA: "POS"}, "empty_exam_title no_main",
       "PA AND LATERAL CHEST:\nCOMPARISON:  None.", "Hazy opacity in the right lower lobe."),
    _r("wet_read", {EFF: "NEG"}, "not_read",
       "WET READ: ___ ___ 10:42 PM\nPossible left pneumothorax.", "FINDINGS:  No pleural effusion."),
    _r("addendum", {ATE: "POS"}, "not_read", "FINDINGS:  Right basilar atelectasis.",
       "ADDENDUM:  Consolidation was discussed with the team."),
    _r("notification", {EFF: "POS"}, "not_read", "IMPRESSION:  Large left pleural effusion.",
       "NOTIFICATION:  The pneumothorax was discussed with Dr. ___ by telephone at ___."),
    _r("recommendations", {NOD: "POS"}, "not_read", "IMPRESSION:  Right upper lobe nodule.",
       "RECOMMENDATION(S):  CT to look for consolidation."),
    _r("comment", {PTX: "NEG"}, "not_read", "FINDINGS:  No pneumothorax.",
       "COMMENT:  Pulmonary edema is hard to judge."),
    _r("no_main_section", {EFF: "NEG", OPA: "POS"}, "no_main",
       "HISTORY:  Shortness of breath and edema.\nCOMPARISON:  None.",
       "There is an opacity at the left base. No pleural effusion."),
    _r("no_main_bare_header", {CON: "NEG"}, "no_main bare_header", "HISTORY:", "Pneumothorax.",
       "The lungs show no consolidation."),
    _r("no_headers", {HEART: "NEG", EFF: "NEG"}, "no_main",
       "Comparison is made with the study of ___.", "The heart size is normal. There is no pleural effusion."),
    _r("sub_headings", {EFF: "POS", HEART: "NEG", PTX: "NEG"}, "sub_heading findings",
       "FINDINGS:\nLUNGS:  Clear.\nPLEURA:  Small left effusion. No pneumothorax.\nHEART:  Normal.\nBONES:  Intact.",
       "IMPRESSION:  Small left effusion."),
    _r("sub_headings_blank_lines", {OPA: "POS", HEART: "POS"}, "sub_heading findings", "FINDINGS:",
       "LUNGS:  Opacity in the right upper lobe.", "CARDIOMEDIASTINAL SILHOUETTE:  Mildly enlarged.",
       "LINES AND TUBES:  Right PICC with its tip in the lower SVC."),
    _r("sub_headings_normal", {HEART: "NEG"}, "sub_heading findings",
       "FINDINGS:\nLUNGS AND PLEURA:  Normal.\nHEART AND MEDIASTINUM:  Normal.\nUPPER ABDOMEN:  Unremarkable."),
    _r("unlisted_header", {EFF: "POS"}, "unlisted findings", "FINDINGS:  Trace right effusion.",
       "BILATERAL KNEES:  Joint effusion and soft tissue mass."),
    _r("numbered", {CON: "POS", EFF: "POS", PTX: "NEG"}, "numbered impression",
       "IMPRESSION:\n1.  Left lower lobe consolidation.\n2.  Small left pleural effusion\n3.  No pneumothorax."),
    _r("two_findings_sections", {ATE: "POS", EFF: "NEG"}, "findings exam_title",
       "CHEST, PA AND LATERAL:  Left lower lobe atelectasis.", "FINDINGS:  No effusion."),
    _r("removed_text", {EFF: "POS", OPA: "POS"}, "removed findings",
       "HISTORY:  ___ year old man with ___.",
       "FINDINGS:  In comparison with the study of ___, the small left effusion is unchanged. Dr. ___ was told "
       "about the 1.5 cm opacity in the right upper lobe at ___ p.m. on ___."),
    _r("not_final_title", {EFF: "NEG"}, "findings", "FINDINGS:  There is no effusion.", title=False),
]


# --- sentence pool for the general safety tests (mirror test, added-text test) ---------------------------------

SENTENCES: list[str] = [
    "There are small bilateral pleural effusions with associated bibasilar atelectasis.",
    "Small left apical pneumothorax is unchanged since the prior exam.",
    "Interval removal of the right chest tube without evidence of pneumothorax.",
    "Low lung volumes with bibasilar atelectasis, but no focal consolidation.",
    "No acute cardiopulmonary process.",
    "Cardiac size is top normal.",
    "There is mild interstitial edema, slightly improved compared to prior.",
    "Previously noted left basilar opacity has nearly completely resolved.",
    "Left lower lobe collapse and moderate left effusion are stable.",
    "Heterogeneous opacification in the right mid lung could be pneumonia or aspiration.",
    "Subtle opacity at the right base may reflect atelectasis, although early consolidation is not excluded.",
    "No pleural effusion or pneumothorax is present on the left.",
    "The right lung is clear; the left base shows consolidation.",
    "Bilateral layering effusions, greater on the left.",
    "A 6 mm nodule is seen in the left mid lung.",
    "There is persistent elevation of the right hemidiaphragm with overlying atelectasis.",
    "The patient is status post left upper lobectomy with a small left effusion.",
    "Endotracheal tube ends 3 cm above the carina, and there is no pneumothorax.",
    "Heart size is mildly enlarged but stable.",
    "Moderate cardiomegaly is again noted without edema.",
    "Compared to the prior study, the right pneumothorax is smaller.",
    "Interval development of a large left effusion.",
    "The previously described right upper lobe mass is not appreciated on today's study.",
    "Effusion on the right has increased while the left effusion is unchanged.",
    "Opacities in the right upper, right middle and left lower lobes are concerning for multifocal consolidation.",
    "No definite pneumothorax.",
    "Lungs are hyperinflated without focal opacity, effusion, or edema.",
    "Unchanged appearance of the enlarged cardiac silhouette.",
    "Mild prominence of the pulmonary vasculature without frank edema.",
    "The left costophrenic angle is blunted, which may represent a small effusion.",
    "No large effusion.",
    "Trace right effusion cannot be entirely excluded.",
    "Neither the right nor the left lung shows consolidation.",
    "Resolved left lower lobe consolidation.",
    "Improving right basilar consolidation.",
    "Atelectasis is seen at both lung bases.",
    "Dense retrocardiac consolidation with a small left effusion.",
    "Right infrahilar opacity, more likely atelectasis than consolidation.",
    "There has been no significant interval change in the moderate right pneumothorax.",
    "There is no relevant change in the bilateral opacities.",
    "Stable small right apical pneumothorax with no new consolidation.",
    "Followup is needed to ensure resolution of the left lower lobe opacity.",
    "The cardiomediastinal silhouette is stable.",
    "Cardiomediastinal and hilar contours are normal.",
    "Heart is normal size.",
    "The heart is top-normal in size.",
    "Heart size cannot be assessed.",
    "Small right pleural effusion is new; left pleural effusion has resolved.",
    "Increased opacity over the left hemithorax compatible with effusion and collapse.",
    "The cardiac, mediastinal and hilar contours are normal.",
    "Cardiomediastinal and hilar contours are unremarkable.",
    "No evidence of pulmonary edema, pneumothorax, or sizable effusion.",
    "There is no focal consolidation, effusion, pneumothorax.",
    "No focal opacity, small right effusion, stable cardiomegaly.",
    "Mild edema with small bilateral effusions and no pneumothorax.",
    "Right upper lobe opacity has resolved, but new left lower lobe opacity is seen.",
    "Right effusion has resolved, left effusion persists.",
    "The left effusion has resolved and there is no pneumothorax or consolidation.",
    "A previously seen left pneumothorax is not identified, however a small right effusion is new.",
    "Effusion, if any, is small.",
    "There is no longer a right effusion.",
    "Pneumothorax has not recurred.",
    "No residual pneumothorax.",
    "Resolving right lower lobe consolidation.",
    "Opacity in the left lower lobe has decreased but not resolved.",
    "Left lower lobe opacity is unchanged, while the right effusion is smaller.",
    "Possible trace left effusion, no pneumothorax.",
    "Possible right effusion and left basilar atelectasis.",
    "Suspected right upper lobe nodule, unchanged effusion.",
    "Bilateral upper lobe nodules and a mass in the right lower lobe.",
    "Mass in the right upper lobe with collapse of the right upper lobe.",
    "Nodule in the right middle lobe, opacity in the lingula, and effusion on the left.",
    "Effusions are present bilaterally, left greater than right, with basilar atelectasis.",
    "Left pleural effusion with atelectasis and possible consolidation.",
    "Right pleural effusion with overlying atelectasis, and mild cardiomegaly.",
    "Opacities at the bases are likely atelectasis.",
    "Pleural effusion on the right greater than the left.",
    "R > L pleural effusions.",
    "Consolidation in both lower lobes and the right middle lobe.",
    "Right lower and left upper lobe consolidations.",
    "Opacity in the right lung base and left apex.",
    "The right lung base opacity and effusion have improved.",
    "Left IJ catheter tip in the upper SVC, small right effusion.",
    "Right subclavian port catheter ends in the right atrium. No pneumothorax.",
    "Left chest wall pacemaker with leads in the right atrium and right ventricle; mild cardiomegaly.",
    "Old left rib fractures. Left basilar opacity.",
    "Pneumothorax: none. Effusion: small, left.",
    "Lungs: no consolidation. Heart: mildly enlarged.",
    "The heart is not significantly enlarged.",
    "No change in the size of the heart.",
    "The heart is moderately enlarged and there is mild vascular congestion.",
    "Heart size is within normal limits, and the lungs are clear without consolidation or effusion.",
    "Enlarged cardiac silhouette may be due to portable technique.",
    "There may be a small left pneumothorax.",
    "Bilateral hilar prominence may indicate edema.",
    "Atelectasis/consolidation at the left base.",
    "No pneumothorax status post removal of the left chest tube.",
    "Consider chest CT for further evaluation of a possible right hilar mass.",
    "Repeat PA and lateral views would help to exclude effusion.",
    "Left basilar opacity which has increased and is concerning for consolidation.",
    "There is no consolidation in the right lung, but there is consolidation in the left lower lobe.",
    "Clear lungs. Clear lung apices. No nodules.",
    "Large right-sided pneumothorax with collapse of the right lung.",
    "The previously noted effusion is less apparent.",
    "Effusions are small if present.",
    "Consolidation is absent.",
    "A right basilar opacity is not significantly changed, and no new opacity is seen.",
    "No worsening of the bibasilar atelectasis.",
    "No new or enlarging effusion.",
    "No enlarging effusion.",
    "Edema and left effusion.",
    "Right upper lobe consolidation and edema.",
    "Right apical and left basilar pneumothoraces.",
    "HEART: Unchanged.",
    "HEART: No cardiomegaly.",
    "Right mastectomy with left basilar atelectasis.",
    "Surgical clips in the left axilla. Right lower lobe nodule.",
    "Right retrocardiac atelectasis and effusion.",
    "Retrocardiac atelectasis and effusion.",
    "Retrocardiac and right basilar opacities.",
    "Left retrocardiac opacity.",
    "Opacity in the retrocardiac region on the right.",
    "Left upper lobe consolidation and right effusion and pneumothorax.",
    "Effusion and pneumothorax on the right.",
    "Consolidation, atelectasis and effusion in the left lower lobe.",
    "Small effusions and atelectasis at the bases.",
    "Bilateral effusions and pneumothorax.",
    "Left lower lobe consolidation with left effusion and atelectasis.",
    "No left effusion or pneumothorax.",
    "No pneumothorax or left effusion.",
    "No consolidation, right effusion or pneumothorax.",
    "Right effusion without pneumothorax or consolidation.",
    "Right pneumothorax, no effusion, left basilar opacity.",
    "Without pneumothorax.",
    "The effusion cannot be excluded on the right.",
    "Effusion or atelectasis at the right base.",
    "Right base atelectasis and/or effusion.",
    "A nodule or mass is present in the left upper lobe.",
    "Findings suggest mild edema and small effusions.",
    "Effusion is unlikely.",
    "Edema is questioned.",
    "Is there a pneumothorax?",
    "? left effusion",
    "r/o pneumothorax",
    "Rule out right lower lobe consolidation.",
    "CT to evaluate for left upper lobe nodule.",
    "Pneumothorax ruled out.",
    "Pneumothorax has been excluded.",
    "Cannot rule out effusion.",
    "Difficult to exclude small left effusion.",
    "Mass effect on the trachea from a right upper lobe mass.",
    "L1 vertebral body collapse and left lower lobe collapse.",
    "The collapse of the T8 vertebral body is stable.",
    "Lingular and right middle lobe atelectasis.",
    "Hydropneumothorax on the left.",
    "Loculated left hydropneumothorax has resolved.",
    "Right greater than left basilar atelectasis.",
    "Bilateral perihilar opacities, worse in the right upper lobe.",
    "Bilateral opacities, predominantly in the lower lobes.",
    "Left lung opacity and right upper lobe nodule are unchanged.",
    "Effusion at both bases and right apical pneumothorax.",
    "Upper lobe opacities bilaterally with lower lobe atelectasis on the left.",
    "Mid and lower left lung consolidation.",
    "Opacities in the right upper and lower lobes and left base.",
    "Right-sided effusion; atelectasis at the left base; heart enlarged.",
    "Moderate-to-large right effusion.",
    "The right costophrenic angle is clear; left costophrenic angle effusion.",
    "Normal heart size, mediastinal and hilar contours.",
    "No pneumothorax, normal heart size.",
    "Enlarged heart with no edema.",
    "Heart size and mediastinum are stable, no effusion.",
    "There is no evidence for enlargement of the cardiac silhouette.",
    "The heart size has increased.",
    "Heart size: normal.",
    "The lungs are clear of consolidation.",
    "Opacities at the right base and left apex.",
    "Opacity in the right upper lobe and left lower lobe nodule.",
    "Consolidation at the left base and in the right upper lobe.",
    "Atelectasis in the right middle lobe and lingula and small effusions.",
    "Small bilateral pleural effusions, right larger than left, and associated compressive atelectasis.",
    "Interstitial edema has improved, bibasilar atelectasis persists.",
    "Patchy opacities in both lungs, most confluent at the right base, are concerning for consolidation.",
    "Patchy right basilar opacity, which could represent atelectasis, aspiration, or consolidation.",
    "In comparison with the study of ___, there is little change in the substantial left effusion.",
    "As compared to the previous radiograph, there is no relevant change.",
    "As compared to the previous radiograph, the left pleural effusion has minimally increased, with "
     "subsequent atelectasis at the left lung bases.",
    "No larger pleural effusions. No pneumothorax.",
    "Borderline size of the cardiac silhouette without pulmonary edema.",
    "Unchanged size of the cardiac silhouette.",
    "Moderate enlargement of the cardiac silhouette with signs of mild fluid overload.",
    "The extent of the pre-existing left pleural effusion is constant.",
    "No evidence of complications, notably no pneumothorax.",
    "Lung volumes remain low.",
    "Known right upper lobe mass.",
    "The patient has a history of pneumothorax.",
    "Multiple bilateral nodules are compatible with metastases.",
    "No overt pulmonary edema or larger effusion.",
    "Blunting of the costophrenic sinuses bilaterally suggests small effusions.",
    "No pleural effusion on the left, but on the right.",
    "The lungs are well expanded and clear without focal consolidation, effusion, or pneumothorax.",
    "Hazy opacification of the left hemithorax with a preserved left heart border.",
    "There is a moderate right and a small left pleural effusion.",
    "Moderate right and small left pleural effusions.",
    "There is right middle and right lower lobe consolidation with no left-sided abnormality.",
    "Right-sided pleural effusion has slightly decreased, left-sided effusion has completely resolved.",
    "Small amount of pleural fluid on the right.",
    "Right apex nodule. Left apex clear.",
    "A calcified nodule in the left lung, at the level of the 5th rib.",
    "Lower lobe predominant opacities.",
    "Bibasilar atelectasis, left more than right, with trace effusions.",
    "Cardiomegaly without effusion or edema.",
    "Cardiomegaly has resolved.",
    "Heart enlargement is mild.",
    "The previously enlarged heart is now normal in size.",
    "The heart was enlarged on the prior study and is now normal.",
    "Consolidation is seen in the right lung, not in the left.",
    "Large right upper lobe and small left lower lobe opacities.",
    "Clear right lung and small left effusion.",
    "Opacities in the right lung and small left effusion.",
    "Right lower lobe atelectasis and small left effusion.",
    "Consolidation in the right lower lobe but not the left lower lobe.",
    "Effusion on the right but not on the left.",
    "No pneumothorax, large right effusion.",
    "No larger pleural effusions.",
    "The effusion is no larger.",
    "The heart is now enlarged.",
    "The heart is currently mildly enlarged, previously normal.",
    "Heart is slightly larger than before.",
    "The heart is enlarged but stable.",
    "Cardiac size cannot be evaluated because of the effusion.",
    "Heart size is difficult to assess given the left effusion.",
    "Previously seen right effusion is no longer visualized.",
    "The right lower lobe opacity noted previously is not seen today.",
    "There has been interval resolution of the left pneumothorax with a persistent small right effusion.",
    "Interval removal of the right chest tube with no recurrent pneumothorax.",
    "Interval development of a left lower lobe consolidation.",
    "There is no convincing evidence of consolidation; however, atelectasis at the right base is seen.",
    "No consolidation is identified, though a subtle opacity in the lingula cannot be excluded.",
    "Neither effusion nor pneumothorax is seen.",
    "There is neither consolidation nor edema.",
    "No acute osseous abnormality.",
    "Small left apical pneumothorax is stable; right lung is clear.",
    "Pneumothorax on the left is no longer seen, and the right effusion is tiny.",
    "Fluid in the right major fissure.",
    "Bibasilar opacities, likely a combination of atelectasis and effusion.",
    "Increased opacity at the left base may be due to effusion, atelectasis or both.",
    "Lungs are clear. Heart size normal. No effusion or pneumothorax.",
    "Persistent but improved edema.",
    "Less edema than before.",
    "Edema has worsened, now moderate.",
    "Minimal if any effusion.",
    "Unchanged right-sided nodules measuring up to 5 mm.",
    "Nodular density in the right upper zone.",
    "Airspace disease in the left lower lobe.",
    "Infiltrate in the right mid lung.",
    "Bilateral pneumothoraces, right greater than left.",
    "The left hemidiaphragm is obscured, consistent with left lower lobe atelectasis and effusion.",
    "No cardiomegaly or enlarged heart.",
    "Heart is larger.",
    "Cardiac enlargement is stable.",
    "There is stable enlargement of the heart.",
    "Heart size and pulmonary vascularity are normal.",
    "The heart and mediastinum are normal.",
    "Mild cardiomegaly with tiny bilateral effusions.",
    "The lungs are clear and the heart is not enlarged.",
    "HEART: Mildly enlarged, unchanged.",
    "LUNGS AND PLEURA: Small left effusion. No pneumothorax.",
    "CARDIOMEDIASTINAL SILHOUETTE: Stable.",
    "PLEURA: Normal.",
    "BONES: No fracture.",
    "SUPPORT DEVICES: Right IJ line, no pneumothorax.",
    "Small right apical pneumothorax persists after chest tube removal; left lung is clear.",
    "Consolidation in the left upper lobe has cleared, with residual atelectasis at the left base.",
    "There are low lung volumes with bibasilar atelectasis but no effusion or pneumothorax.",
    "Left basilar opacity, probably atelectasis, with a small left effusion.",
    "No new consolidation; stable right middle lobe nodule.",
    "Interval increase in the size of the right effusion.",
    "Cardiac silhouette is top-normal in size.",
    "Cardiac silhouette size is mildly to moderately enlarged.",
    "Retrocardiac opacity with silhouetting of the left hemidiaphragm.",
    "No focal consolidation, pleural effusion, or pneumothorax is present in either lung.",
    "Mild interstitial pulmonary edema, slightly improved, with no focal consolidation.",
    "Right lower lobe consolidation is improving but not completely cleared.",
    "There is no pleural effusion on the right and a small effusion on the left.",
    "Left upper lobe mass with adjacent atelectasis.",
    "Moderate left pleural effusion with left basilar consolidation versus atelectasis.",
    "Pulmonary edema cannot be excluded.",
    "Small nodule projecting over the right upper lung, possibly a nipple shadow.",
    "Increased density in the lingula suggests consolidation.",
    "Bilateral pleural effusions have resolved, but bibasilar atelectasis remains.",
    "Effusion, right greater than left, is unchanged.",
    "No definite left effusion, but the left angle is excluded from view.",
    "Heart is mildly enlarged with pulmonary edema and right effusion.",
    "Subsegmental atelectasis in the right mid and left lower lung.",
    "The right apex shows no pneumothorax.",
    "No evidence of left-sided pneumothorax or right-sided effusion.",
    "Consolidation, right lower lobe.",
    "Atelectasis: bibasilar, mild.",
    "The right effusion has decreased while the left has increased.",
    "No right effusion or pneumothorax.",
    "Blunting of the left costophrenic angle.",
    "History of pneumothorax.",
    "Right lung opacity, mostly in the right lower lobe.",
]

_FINDINGS = ["pleural effusion", "consolidation", "atelectasis", "opacity", "pulmonary edema", "pneumothorax", "nodule",
             "infiltrate"]
_TEMPLATES = [
    "Small right {a}.",
    "No right {a}.",
    "Possible left {a}.",
    "{A} at the right base.",
    "No {a} or {b}.",
    "No {a}, but small left {b}.",
    "Right {a} without {b}.",
    "Right {a} and left {b}.",
    "Right {a} and {b}.",
    "Right {a}, none on the left.",
    "No {a} on the left, small on the right.",
    "The right {a} has decreased while the left has increased.",
    "Right {a} has resolved, left {b} persists.",
    "Left lower lobe {a}, {b} versus scarring.",
    "{A} in the right upper lobe and left lower lobe.",
    "Bilateral {a}, right greater than left.",
    "Left {a} cannot be excluded.",
    "Left {a} is likely, with no {b}.",
    "Interval clearing of the right {a}.",
    "{A} and {b} in the left lower lobe.",
    "Moderate right and small left {a}.",
    "{A} on the right is unchanged and {b} is not seen.",
    "The {a} is unchanged.",
    "Evaluate for left {a}.",
    "Left {a}, none on the right, {b} at the left apex.",
    "{A} at the left base, new on the right.",
    "No {a} on the right, but possible {b} on the left.",
    "Right {a} is larger, left {b} is smaller.",
    "Neither right {a} nor left {b} is seen.",
    "{A} or {b} in the right lower lobe.",
    "Left {a} with clear right lung.",
    "Left lung {a}; the right lung is well aerated.",
    "{A}: small right, none left.",
    "Previously seen left {a} has cleared, no new {b}.",
    "{A} in both lower lobes, larger on the right, with {b} at the left apex.",
]


def generated() -> list[str]:
    """Every template with every pair of different findings (or every finding, if it needs only one)."""
    out = []
    for t in _TEMPLATES:
        for i, a in enumerate(_FINDINGS):
            for b in (_FINDINGS[i + 1:] + _FINDINGS[:i] if "{b}" in t else [""]):
                out.append(t.format(a=a, A=a.capitalize(), b=b))
    return out


# --- second review of the reader (G1, G2, G6): sentences with the expected result -----------------------------------
# (finding, state, zones); a star means zone_inferred=True

R3, L3, ER, EL = "RUZ* RMZ* RLZ*", "LUZ* LMZ* LLZ*", "RLZ* RCP*", "LLZ* LCP*"
JOINED = {
    "in the right mid and lower lung": "RMZ RLZ", "in the right middle and lower lobes": "RMZ RLZ",
    "at the right and left lung bases": "RLZ LLZ", "in the right upper lobe and left mid lung": "RUZ LMZ",
    "in the right upper, mid and lower lung zones": "RUZ RMZ RLZ", "in the left upper and lower lobes": "LUZ LLZ",
    "in the right upper and left lower lobes": "RUZ LLZ", "in the left mid lung and the right lung base": "LMZ RLZ",
    "in the right and left upper lobes": "RUZ LUZ", "in the upper and lower lungs bilaterally": "RUZ RLZ LUZ LLZ",
    "in the right lower lobe, left lower lobe and left upper lobe": "RLZ LLZ LUZ",
    "in the left upper lung as well as the left lung base": "LUZ LLZ"}
JOINED_ENDINGS = ["are unchanged", "is stable", "has improved", "has progressed", "are concerning for pneumonia",
                  "are noted", "have increased since the prior study", "are similar to prior",
                  "are present, right lung otherwise clear", "are present, left lung otherwise clear"]


def joined_locations() -> list[tuple[str, str, str]]:
    """The G1 grid as (sentence, finding, zones): 4 findings x joined locations x endings, all POS."""
    names = {"Opacities": OPA, "Consolidation": CON, "Atelectasis": ATE, "Nodules": NOD}
    return [(f"{name} {place} {end}.", f, zones)
            for name, f in names.items() for place, zones in JOINED.items() for end in JOINED_ENDINGS]


REVIEW_G1 = [
    ("Opacities in the right mid and lower lung are unchanged.", [(OPA, "POS", "RMZ RLZ")]),
    ("Opacities in the right middle and lower lobes are unchanged.", [(OPA, "POS", "RMZ RLZ")]),
    ("Opacities at the right and left lung bases are unchanged.", [(OPA, "POS", "RLZ LLZ")]),
    ("Consolidation in the right upper lobe and left mid lung has progressed.", [(CON, "POS", "RUZ LMZ")]),
    ("Opacities in the right upper, mid and lower lung zones are similar to prior.", [(OPA, "POS", "RUZ RMZ RLZ")]),
    ("Heterogeneous opacities in the right mid and lower lung are concerning for pneumonia.",
     [(OPA, "POS", "RMZ RLZ")]),
    # the same joined places in other sentence forms
    ("There are opacities in the right mid and lower lung, unchanged.", [(OPA, "POS", "RMZ RLZ")]),
    ("There are opacities at the right and left lung bases that have increased.", [(OPA, "POS", "RLZ LLZ")]),
    ("Opacities that were present in the right mid and lower lung are unchanged.", [(OPA, "POS", "RMZ RLZ")]),
    ("There are opacities in the right mid and lower lung which may represent atelectasis.",
     [(OPA, "POS", "RMZ RLZ"), (ATE, "UNC", R3)]),
    ("There are opacities in the right mid and lower lung, and effusions have increased.",
     [(OPA, "POS", "RMZ RLZ"), (EFF, "POS", f"{ER} {EL}")]),
    ("There are opacities in the right mid and lower lung, effusions have increased.",
     [(OPA, "POS", "RMZ RLZ"), (EFF, "POS", f"{ER} {EL}")]),
    ("Opacities are seen in the right upper and left lower lobes and have increased.", [(OPA, "POS", "RUZ LLZ")]),
    ("Opacities in the right mid and lower lung with a small left effusion.",
     [(OPA, "POS", "RMZ RLZ"), (EFF, "POS", EL)]),
    ("Opacities in the right lung and left lung base are unchanged.", [(OPA, "POS", f"{R3} LLZ")]),
    ("Opacities in the right lower lobe, the left lower lobe and the lingula are noted.",
     [(OPA, "POS", "RLZ LLZ LMZ")]),
    ("Opacities in the right mid and lower lung are unchanged, none on the left.",
     [(OPA, "POS", "RMZ RLZ"), (OPA, "NEG", L3)]),
    ("Right mid and lower lung opacities are unchanged, left lung clear.", [(OPA, "POS", "RMZ RLZ")]),
    ("Left upper and lower lobe consolidation, right lung otherwise clear.", [(CON, "POS", "LUZ LLZ")]),
    ("No opacity is seen in the right upper and lower lobes.", [(OPA, "NEG", "RUZ RLZ")]),
    # a real new statement behind the "and" or the comma still counts
    ("Opacity in the right upper lobe and left lung is clear.", [(OPA, "POS", "RUZ")]),
    ("Opacities in the right upper and mid lung, left lung clear.", [(OPA, "POS", "RUZ RMZ")]),
    ("Effusion on the right, left lung clear.", [(EFF, "POS", ER)]),
    ("The effusion has decreased on the right and the left has increased.", [(EFF, "POS", f"{ER} {EL}")]),
    ("Opacity in the left lung and right lung hyperinflated.", [(OPA, "POS", L3)]),
    ("A moderate right and a small left effusion are unchanged.", [(EFF, "POS", f"{ER} {EL}")]),
    ("Effusion on the right, left unchanged.", [(EFF, "POS", f"{ER} {EL}")]),
    ("Effusion on the left and the right hemidiaphragm is elevated.", [(EFF, "POS", EL)]),
    ("There is an effusion on the right and left basilar atelectasis.", [(EFF, "POS", ER), (ATE, "POS", "LLZ")]),
    ("No effusion on the right and left basilar atelectasis.", [(EFF, "NEG", ER), (ATE, "POS", "LLZ")]),
    ("The right and left lung bases are clear.", []),
    ("Small right effusion, right upper and left lower lobes are clear.", [(EFF, "POS", ER)]),
    ("Consolidation, right lower lobe and left lung is clear.", [(CON, "POS", "RLZ")]),
    ("Right upper and left lower lobes are clear, small right effusion.", [(EFF, "POS", ER)]),
]

REVIEW_G2 = [
    ("Consider CT to further evaluate the left upper lobe nodule.", [(NOD, "POS", "LUZ")]),
    ("Radiographs are recommended to document resolution of the right lower lobe consolidation.",
     [(CON, "POS", "RLZ")]),
    ("CT is recommended for further characterization of the left upper lobe nodule.", [(NOD, "POS", "LUZ")]),
    ("Follow-up is suggested to ensure complete resolution of the left lower lobe opacity.", [(OPA, "POS", "LLZ")]),
    ("Consider follow-up of the left upper lobe nodule.", [(NOD, "POS", "LUZ")]),
    ("Recommend follow-up to resolution of the right lower lobe consolidation.", [(CON, "POS", "RLZ")]),
    ("Follow up radiographs to confirm resolution of right lower lobe consolidation.", [(CON, "POS", "RLZ")]),
    # still a question
    ("Recommend CT to exclude nodule.", [(NOD, "UNC", f"{R3} {L3}")]),
    ("Lateral view to assess for effusion.", [(EFF, "UNC", f"{ER} {EL}")]),
    ("Ultrasound to evaluate for left effusion.", [(EFF, "UNC", EL)]),
    ("CT to further evaluate for left upper lobe nodule.", [(NOD, "UNC", "LUZ")]),
    ("Consider CT for further evaluation of a possible left upper lobe nodule.", [(NOD, "UNC", "LUZ")]),
    ("Consider CT to further evaluate the left upper lobe nodule and to exclude effusion.",
     [(NOD, "POS", "LUZ"), (EFF, "UNC", EL)]),
    ("Interval resolution of the right effusion.", [(EFF, "NEG", ER)]),
]

REVIEW_G6 = [
    ("Pulmonary edema, worse on the right.", [(OED, "POS", f"{R3} {L3}")]),
    ("Moderate pulmonary edema, more severe on the right.", [(OED, "POS", f"{R3} {L3}")]),
    ("Diffuse opacities, worse at the bases.", [(OPA, "POS", f"{R3} {L3}")]),
    ("Multifocal opacities, most severe in the left lower lobe.", [(OPA, "POS", f"{R3} LUZ* LMZ* LLZ")]),
    ("Consolidation, mostly in the right lower lobe.", [(CON, "POS", "RLZ")]),
    ("Bilateral opacities, worse on the right.", [(OPA, "POS", f"{R3} {L3}")]),
    ("Pulmonary edema, greater on the left.", [(OED, "POS", f"{R3} {L3}")]),
    ("Pulmonary edema is more severe on the right.", [(OED, "POS", f"{R3} {L3}")]),
    ("Opacities, greatest at the right base and in the left upper lobe.",
     [(OPA, "POS", "RUZ* RMZ* RLZ LUZ LMZ* LLZ*")]),
    ("Effusions, larger on the right.", [(EFF, "POS", f"{ER} {EL}")]),
    ("Small left effusion and diffuse opacities, worse on the right.",
     [(EFF, "POS", EL), (OPA, "POS", f"{R3} {L3}")]),
    ("Edema has improved, more so on the left.", [(OED, "POS", f"{R3} {L3}")]),
    # a place of its own, or no comparison
    ("Right lung opacities, most severe in the right lower lobe.", [(OPA, "POS", "RLZ")]),
    ("Opacities in both lungs, worse on the right.", [(OPA, "POS", f"{R3} {L3}")]),
    ("Atelectasis, more than before at the left base.", [(ATE, "POS", "LLZ")]),
    ("Consolidation, most likely in the right lower lobe.", [(CON, "UNC", "RLZ")]),
    ("Consolidation, predominantly in the right lower lobe.", [(CON, "POS", "RLZ")]),
]


# --- third review of the reader (H1, H2, H3) ------------------------------------------------------------------------

REVIEW_H1 = [
    ("Opacity is worse in the left lower lobe.", [(OPA, "POS", "LLZ")]),
    ("Consolidation is worse in the right lower lobe.", [(CON, "POS", "RLZ")]),
    ("Consolidation has become more dense at the left base.", [(CON, "POS", "LLZ")]),
    ("The opacities are more confluent in the right lower lobe.", [(OPA, "POS", "RLZ")]),
    ("Atelectasis is less severe at the left base.", [(ATE, "POS", "LLZ")]),
    ("Pleural effusion is larger on the right.", [(EFF, "POS", ER)]),
    ("Pneumothorax is smaller at the right apex.", [(PTX, "POS", "RUZ")]),
    ("Pneumothorax, larger at the right apex.", [(PTX, "POS", "RUZ")]),
    ("The nodule is larger in the left upper lobe.", [(NOD, "POS", "LUZ")]),
    ("Nodules, larger in the left upper lobe.", [(NOD, "POS", "LUZ")]),
    # must not change
    ("Edema is worse on the right.", [(OED, "POS", f"{R3} {L3}")]),
    ("Diffuse opacities are worse at the bases.", [(OPA, "POS", f"{R3} {L3}")]),
    ("Widespread patchy opacities are worse on the left.", [(OPA, "POS", f"{R3} {L3}")]),
    ("Multifocal opacities are most severe in the left lower lobe.", [(OPA, "POS", f"{R3} LUZ* LMZ* LLZ")]),
    ("Bilateral effusions are larger on the right.", [(EFF, "POS", f"{ER} {EL}")]),
]

REVIEW_H2 = [
    ("Opacity at the right base likely representing atelectasis.", [(OPA, "POS", "RLZ"), (ATE, "UNC", R3)]),
    ("Hazy opacification of the right hemithorax suggesting layering effusion.", [(OPA, "POS", R3), (EFF, "UNC", ER)]),
    ("Effusion on the right, left base likely atelectasis.", [(EFF, "POS", ER), (ATE, "UNC", "LLZ")]),
    # must not change
    ("Opacity in the left lung, right base probably atelectasis.", [(OPA, "POS", L3), (ATE, "UNC", "RLZ")]),
    ("Small left effusion and right lower lobe likely atelectasis.", [(EFF, "POS", EL), (ATE, "UNC", "RLZ")]),
    ("Right effusion with left basilar probable atelectasis.", [(EFF, "POS", ER), (ATE, "UNC", "LLZ")]),
    ("Opacity at the left base and right lower lobe atelectasis.", [(OPA, "POS", "LLZ"), (ATE, "POS", "RLZ")]),
    ("Opacities in the right upper, right middle and left lower lobes are concerning for consolidation.",
     [(OPA, "POS", "RUZ RMZ LLZ"), (CON, "UNC", f"{R3} {L3}")]),
    ("Bibasilar opacities likely reflecting atelectasis.", [(OPA, "POS", "RLZ LLZ"), (ATE, "UNC", "RLZ LLZ")]),
]

REVIEW_H3 = [
    ("CT is recommended for evaluation of the left upper lobe nodule.", [(NOD, "POS", "LUZ")]),
    ("CT to evaluate the left upper lobe nodule.", [(NOD, "POS", "LUZ")]),
    ("CT for evaluation of the pulmonary nodules.", [(NOD, "POS", f"{R3} {L3}")]),
    ("CT for evaluation of this left upper lobe nodule.", [(NOD, "POS", "LUZ")]),
    ("CT to evaluate known left upper lobe nodule.", [(NOD, "POS", "LUZ")]),
    # still a question
    ("CT for evaluation of pneumothorax.", [(PTX, "UNC", f"{R3} RCP* {L3} LCP*")]),
    ("CT for evaluation of possible nodule.", [(NOD, "UNC", f"{R3} {L3}")]),
    ("CT for evaluation of the possible left upper lobe nodule.", [(NOD, "UNC", "LUZ")]),
    ("Recommend evaluation of the lungs for nodule.", [(NOD, "UNC", f"{R3} {L3}")]),
    ("CT to evaluate for left upper lobe nodule.", [(NOD, "UNC", "LUZ")]),
    # "the" stands in front of the lungs, not in front of the finding: as before
    ("CT to evaluate the lungs and nodule.", [(NOD, "UNC", f"{R3} {L3}")]),
    ("CT to evaluate the chest and effusion.", [(EFF, "UNC", f"{ER} {EL}")]),
    # "the" stands in front of a list of findings, or later in the request
    ("CT to evaluate the left upper lobe nodule and consolidation.", [(NOD, "POS", "LUZ"), (CON, "POS", L3)]),
    ("CT for evaluation of the previously seen nodule.", [(NOD, "POS", f"{R3} {L3}")]),
    ("CT to evaluate the previously noted left upper lobe nodule.", [(NOD, "POS", "LUZ")]),
    ("CT to evaluate the size of the nodule.", [(NOD, "POS", f"{R3} {L3}")]),
]

LINKS = ["likely representing", "representing", "likely reflecting", "reflecting", "likely represents", "represents",
         "suggesting", "suggestive of", "compatible with", "consistent with", "probably", "likely", "most likely",
         "likely due to", "due to", "may be", "could be", "favoring", "probable", "possibly", "presumably",
         "potentially", "indicating", "with", "and"]


def linked_findings() -> list[tuple[str, str, str, str]]:
    """The H2 grid as (sentence, finding 1, its zones, finding 2): finding 2 shares only the right or left side."""
    places = {"at the right base": "RLZ", "in the left upper lobe": "LUZ", "of the right hemithorax": R3,
              "in the right mid lung": "RMZ", "in the right mid and lower lung": "RMZ RLZ"}
    names = {OPA: "opacity", CON: "consolidation", ATE: "atelectasis"}
    return [(f"{names[a].capitalize()} {place} {link} {names[b]}.", a, zones, b)
            for a, b in ((OPA, ATE), (CON, ATE), (OPA, CON)) for link in LINKS for place, zones in places.items()]


def new_side_statements() -> list[tuple[str, str]]:
    """The third H2 sentence with every link: a new side behind a comma starts a statement of its own. "with" and "and"
    are left out: "right base, left base with atelectasis" can also be a list of two places."""
    links = [link for link in LINKS if link not in ("with", "and")]
    return [(f"Effusion on the right, left base {link} atelectasis.", link) for link in links]


def mirrored(text: str) -> str:
    """The same text with left and right swapped, also in the lobe abbreviations and in "R > L"."""
    swap = {"left": "right", "right": "left", "Left": "Right", "Right": "Left", "LEFT": "RIGHT", "RIGHT": "LEFT",
            "RUL": "LUL", "LUL": "RUL", "RLL": "LLL", "LLL": "RLL", "R": "L", "L": "R"}
    return re.sub(r"(?<![A-Za-z])(?:" + "|".join(swap) + r")(?![A-Za-z0-9])", lambda m: swap[m.group()], text)


# --- random reports and sentences with known labels -----------------------------------------------------------------
# The expected labels come from the parts that are drawn here, never from the reader. Wordings that the reader is known
# to get wrong (KNOWN_ISSUES.md, section T1.B1) are left out.

LUNG = ("RUZ", "RMZ", "RLZ", "LUZ", "LMZ", "LLZ")
ALLOWED = {EFF: ("RLZ", "RCP", "LLZ", "LCP"), CON: LUNG, ATE: LUNG, OPA: LUNG, OED: LUNG, NOD: LUNG,
           PTX: ("RUZ", "RMZ", "RLZ", "RCP", "LUZ", "LMZ", "LLZ", "LCP")}
NAMES = {                                        # (one, several); several is None for words without a plural
    EFF: [("pleural effusion", "pleural effusions"), ("effusion", "effusions")],
    CON: [("consolidation", "consolidations"), ("airspace disease", None)],
    ATE: [("atelectasis", None)],
    OPA: [("opacity", "opacities"), ("infiltrate", "infiltrates"), ("airspace opacity", "airspace opacities")],
    OED: [("pulmonary edema", None), ("edema", None), ("vascular congestion", None)],
    PTX: [("pneumothorax", "pneumothoraces")],
    NOD: [("nodule", "nodules"), ("mass", "masses")]}
SIZES = {EFF: ["small", "moderate", "large", "trace", "layering"], CON: ["focal", "dense", "patchy", "new"],
         ATE: ["mild", "linear", "subsegmental", "minimal"], OPA: ["patchy", "hazy", "ill-defined", "new", "vague"],
         OED: ["mild", "moderate", "new", "asymmetric"], PTX: ["small", "tiny", "moderate", "new"],
         NOD: ["5 mm", "calcified", "small", "spiculated", "1.2 cm"]}
HEART_SENTENCES = [
    ("NEG", "The heart size is normal."), ("NEG", "Heart is normal in size."),
    ("NEG", "The cardiac silhouette is within normal limits."),
    ("NEG", "Cardiomediastinal silhouette is unremarkable."),
    ("POS", "The heart is enlarged."), ("POS", "Mild cardiomegaly."),
    ("POS", "The cardiac silhouette is moderately enlarged."), ("UNC", "Heart size is borderline."),
    ("UNM", "The aorta is tortuous."), ("UNM", "")]
DEVICE_SENTENCES = [
    "Endotracheal tube tip is 4 cm above the carina.", "Right PICC terminates in the lower SVC.",
    "Left-sided pacemaker with leads in the right atrium and right ventricle.", "Median sternotomy wires are intact.",
    "Right internal jugular catheter tip is in the mid SVC.", "The enteric tube courses below the left hemidiaphragm.",
    "Surgical clips project over the right upper quadrant.", "Left chest tube has been removed."]
BONE_SENTENCES = [
    "No acute fracture.", "Old healed left rib fractures.", "Degenerative changes of the thoracic spine.",
    "No acute osseous abnormality.", "Old right clavicle fracture.", "Mild scoliosis of the thoracic spine."]
INDICATIONS = ["___-year-old with {a}, rule out {b}.", "Known left lower lobe {a}. Evaluate for right {b}.",
               "Follow-up of {a} and {b}.", "Large right {a}, no {b}. Fever and cough."]
LAYOUTS = ["findings", "findings_impression", "numbered", "impression"]
Labels = dict[tuple[str, str], tuple[str, bool]]         # (finding, zone) -> (state, zone_inferred), without UNM


@dataclass(frozen=True)
class Item:
    """One finding as drawn: its state, its wording and its zones (zone -> zone_inferred)."""

    finding: str
    state: str
    name: str                                    # "effusion"
    size: str                                    # "small"
    front: str                                   # place in front of the name: "right lower lobe"
    behind: str                                  # place behind the name: "in the right lower lobe"
    zones: dict[str, bool]
    several: bool                                # "opacities are", "opacity is"
    single: bool                                 # takes "a" or "an"

    @property
    def labels(self) -> Labels:
        return {(self.finding, z): (self.state, i) for z, i in self.zones.items()}

    @property
    def words(self) -> dict[str, str]:
        """The pieces for a template: F "small right effusion", B "small effusion on the right", with "a": aF, aB."""
        f = " ".join(x for x in (self.size, self.front, self.name) if x)
        b = " ".join(x for x in (self.size, self.name, self.behind) if x)
        art = {t: ("an " if t[0] in "aeiou" else "a ") + t if self.single else t for t in (f, b)}
        return {"F": f, "B": b, "aF": art[f], "aB": art[b], "n": self.name, "p": self.behind,
                "is": "are" if self.several else "is", "has": "have" if self.several else "has"}


def _whole(finding: str, sides: str = "RL") -> dict[str, bool]:
    return {z: True for z in ALLOWED[finding] if z[0] in sides}


def _places(finding: str, wide: bool) -> list[tuple[str, str, dict[str, bool], bool]]:
    """Every place for ``finding`` as (in front, behind, zones, both sides). ``wide`` adds places for one-statement
    sentences: both sides, two levels, and no place at all."""
    out = []
    for side, s in (("right", "R"), ("left", "L")):
        out.append((side, f"on the {side}", _whole(finding, s), False))
        out.append((f"{side}-sided", f"in the {side} hemithorax", _whole(finding, s), False))
        out.append((f"{side} basilar", f"at the {side} base", {s + "LZ": False}, False))
        if finding == EFF:
            out.append((side, f"at the {side} costophrenic angle", {s + "CP": False}, False))
        elif finding == PTX:
            out.append((f"{side} apical", f"at the {side} apex", {s + "UZ": False}, False))
        elif finding != OED:
            for level, z in (("upper", "UZ"), ("lower", "LZ")):
                out.append((f"{side} {level} lobe", f"in the {side} {level} lobe", {s + z: False}, False))
                short = f"{s}{level[0].upper()}L"
                out.append((short, f"in the {short}", {s + z: False}, False))
            out.append((f"{side} mid lung", f"in the {side} mid lung", {s + "MZ": False}, False))
            if wide:
                out.append((f"{side} mid and lower lung", f"in the {side} mid and lower lung",
                            {s + "MZ": False, s + "LZ": False}, False))
    if finding not in (EFF, PTX, OED):
        out.append(("lingular", "in the lingula", {"LMZ": False}, False))
    if wide:
        out.append(("bilateral", "bilaterally", _whole(finding), True))
        out.append(("bibasilar", "at both lung bases", {"RLZ": False, "LLZ": False}, True))
        out += [("", "", _whole(finding), False)] * 2
    return out


def draw_item(rng: random.Random, finding: str, state: str = "POS", wide: bool = False) -> Item:
    front, behind, zones, both = rng.choice(_places(finding, wide))
    one, several = rng.choice(NAMES[finding])
    if "costophrenic" in behind:
        front = f"{front} costophrenic angle"
    plural = both and several is not None
    return Item(finding, state, several if plural else one, rng.choice([*SIZES[finding], ""]), front, behind, zones,
                plural, several is not None and not plural)


SAY_POS = ["There {is} {aB}.", "There {is} {aF}.", "{B}.", "{F}.", "{F} {is} unchanged.", "{B} {has} increased.",
           "{F} {has} worsened since the prior study.", "Persistent {F}.", "{F} {is} again seen.",
           "Interval increase in {F}.", "{B}, similar to prior.", "Again noted {is} {aF}."]
SAY_UNC = ["Possible {F}.", "Probable {B}.", "There may be {aB}.", "{F} cannot be excluded.", "Questionable {F}.",
           "Findings are suspicious for {F}.", "{F} {is} possible.", "Findings could represent {F}.",
           "Cannot exclude {aF}.", "Likely {B}."]
SAY_NEG = ["No {list}.", "There is no {list}.", "No evidence of {list}.", "No {list} is seen.", "Without {list}.",
           "There is no evidence of {list}.", "The lungs are clear without {list}.", "No {list} is identified."]


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def say(rng: random.Random, item: Item) -> str:
    return _cap(rng.choice(SAY_POS if item.state == "POS" else SAY_UNC).format(**item.words))


def say_none(rng: random.Random, names: list[str]) -> str:
    words = names[0] if len(names) == 1 else f"{names[0]} or {names[1]}" if len(names) == 2 else \
        ", ".join(names[:-1]) + rng.choice([", or ", " or "]) + names[-1]
    return rng.choice(SAY_NEG).format(list=words)


@dataclass(frozen=True)
class RandomReport:
    """An invented report as its parts, so that a test can write it again in another order or form."""

    layout: str
    indication: str
    findings: tuple[str, ...]
    impression: tuple[str, ...]
    windows: bool
    capitals: bool
    width: int
    labels: Labels

    def raw(self) -> str:
        number = self.layout == "numbered"
        blocks = [f"INDICATION:  {self.indication}", "COMPARISON:  ___."]
        if self.findings:
            blocks.append("FINDINGS:  " + " ".join(self.findings))
        if self.impression:
            blocks.append("IMPRESSION:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(self.impression, 1)) if number
                          else "IMPRESSION:  " + " ".join(self.impression))
        text = layout(*blocks, width=self.width)
        text = text.upper() if self.capitals else text
        return text.replace("\n", "\r\n") if self.windows else text


def random_reports(seed: int, n: int) -> list[RandomReport]:
    """0 to 3 present or uncertain findings, a negated list, a heart, a device and a bone sentence. The INDICATION names
    findings that the report does not have, if there are any left."""
    rng, out = random.Random(f"reports {seed}"), []
    for _ in range(n):
        order = rng.sample(list(ALLOWED), len(ALLOWED))
        k, m = rng.randint(0, 3), rng.randint(0, 3)
        items = [draw_item(rng, f, rng.choice(["POS", "POS", "UNC"]), wide=True) for f in order[:k]]
        absent, free = order[k:k + m], order[k + m:]
        want: Labels = {}
        for item in items:
            want |= item.labels
        for f in absent:
            want |= {(f, z): ("NEG", True) for z in ALLOWED[f]}
        state, heart = rng.choice(HEART_SENTENCES)
        if state != "UNM":
            want[(HEART, "CS")] = (state, False)
        body = [say(rng, i) for i in items]
        no = [rng.choice(NAMES[f])[0] for f in absent]
        if no:
            body.append(say_none(rng, no))
        body += [heart] if heart else []
        body += [rng.choice(x) for x in (DEVICE_SENTENCES, BONE_SENTENCES) if rng.random() < 0.6]
        body = body or ["The lungs are well expanded."]
        rng.shuffle(body)
        kind = rng.choice(LAYOUTS)
        short: list[str] = []
        if kind in ("findings_impression", "numbered"):
            short = [say(rng, i) for i in items if rng.random() < 0.7]
            if no and rng.random() < 0.5:
                short.append(say_none(rng, no[:1]))
            short = short or ["No acute cardiopulmonary process."]
        a, b = (rng.choice(NAMES[f])[0] for f in (free * 2)[:2])
        why = rng.choice(INDICATIONS).format(a=a, b=b)
        out.append(RandomReport(kind, why, tuple(() if kind == "impression" else body),
                                tuple(body if kind == "impression" else short), rng.random() < 0.25, rng.random() < 0.2,
                                rng.randint(34, 78), want))
    return out


# (pattern, state of A, state of B). {A[F]} and {A[B]} hold a place; {A[n]} is the name alone, so all its zones count.
TWO_STATEMENTS = [
    ("{A[B]} and {B[B]}.", "POS", "POS"),
    ("{A[B]}, {B[B]}.", "POS", "POS"),
    ("{A[F]} and {B[F]}.", "POS", "POS"),
    ("{A[F]} with {B[F]}.", "POS", "POS"),
    ("No {B[n]}, but {A[B]}.", "POS", "NEG"),
    ("{A[F]}, but no {B[n]}.", "POS", "NEG"),
    ("There is {A[aB]}; no {B[n]}.", "POS", "NEG"),
    ("Although there is {A[aB]}, there is no {B[n]}.", "POS", "NEG"),
    ("There is no {A[n]}; however, there is {B[aB]}.", "NEG", "POS"),
    ("The {A[n]} has resolved, but {B[B]} persists.", "NEG", "POS"),
    ("{A[F]} has resolved, but {B[F]} persists.", "NEG", "POS"),
    ("{A[F]} has increased, while {B[F]} has decreased.", "POS", "POS"),
    ("{A[F]} is stable and {B[F]} is new.", "POS", "POS"),
    ("Possible {A[F]} and no {B[n]}.", "UNC", "NEG"),
    ("{A[B]}, and possible {B[F]}.", "POS", "UNC"),
    ("{A[F]} has improved; {B[F]} cannot be excluded.", "POS", "UNC"),
    ("{A[n]} on the {s}, none on the {o}.", "POS", "same"),
    ("{A[n]} has increased on the {s} and decreased on the {o}.", "POS", "both"),
]


def two_statements(seed: int, per_pattern: int) -> list[tuple[str, str, Labels]]:
    """(pattern, sentence, labels), each pattern ``per_pattern`` times with two different findings."""
    rng, out = random.Random(f"sentences {seed}"), []
    for pattern, sa, sb in TWO_STATEMENTS:
        for _ in range(per_pattern):
            f, g = rng.sample(list(ALLOWED), 2)
            a, b = draw_item(rng, f, sa), draw_item(rng, g, sb)
            s, o = rng.choice([("right", "left"), ("left", "right")])
            text = _cap(pattern.format(A=a.words, B=b.words, s=s, o=o))
            if sb in ("same", "both"):
                there, other = _whole(f, s[0].upper()), _whole(f, o[0].upper())
                want = {(f, z): ("POS", i) for z, i in there.items()}
                want |= {(f, z): ("NEG" if sb == "same" else "POS", i) for z, i in other.items()}
            else:
                want = {}
                for key, item in (("A", a), ("B", b)):
                    zones = _whole(item.finding) if f"{{{key}[n]}}" in pattern else item.zones
                    want |= {(item.finding, z): (item.state, i) for z, i in zones.items()}
            out.append((pattern, text, want))
    return out


# --- linked studies for scripts/t1b1_labels.py (Unit 2) ---------------------------------------------------------

DATASET = "invented reports (tests/synthetic_n1.py)"
NO_ROWS = {"syn:s900": "no_path", "syn:s901": "missing_file", "syn:s902": "unreadable", "syn:s903": "empty_file",
           "syn:s904": "no_usable_text"}
TEST_STUDY, UNKNOWN_STUDY = "syn:s910", "syn:s911"
REGIONS = [("right lower lung zone", EFF, "NEG"), ("left lower lung zone", EFF, "POS"), ("right lung", CON, "POS")]


@dataclass(frozen=True)
class World:
    """Paths of the linked tables, and the readable reports: study_id -> raw text."""

    studies: Path
    split: Path
    imagenome: Path
    reports: Path
    texts: dict[str, str]


def build_world(folder: str | Path, n_random: int = 60, seed: int = 0, edge_cases: bool = True) -> World:
    """Write invented reports with linked C02 and C05 tables and an ImaGenome table into ``folder``.

    The layout reports come first, then ``n_random`` reports drawn from the sentence pool. ``edge_cases`` adds one
    test patient, one patient who is not in the split, and one study for each reason to have no rows.
    """
    folder = Path(folder)
    rng = random.Random(seed)
    pool = [s if s[-1] in ".?" else s + "." for s in (*SENTENCES, *generated())]
    texts = {f"syn:s{i:03d}": r.raw for i, r in enumerate(LAYOUT_REPORTS)}
    for i in range(n_random):
        body = " ".join(rng.sample(pool, rng.randint(3, 9)))
        texts[f"syn:r{i:06d}"] = layout("INDICATION: ___-year-old with cough.", f"FINDINGS: {body}",
                                        f"IMPRESSION: {rng.choice(pool)}")
    rows, split = [], []
    names = ["fit", "fit", "fit", "val", "cal_p1", "cal_p2"]

    def add(study: str, part: str | None, path: str | None, text: bytes | None) -> None:
        subject = study.replace("syn:", "syn:p-")
        rows.append({"study_id": study, "subject_id": subject, "study_datetime": pd.NaT, "order_in_patient": 1,
                     "n_frontal": 1, "report_path": path})
        if part:
            split.append({"subject_id": subject, "split": part, "held_out_benchmark": False})
        if text is not None:
            (folder / "reports" / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / "reports" / path).write_bytes(text)

    for i, (study, raw) in enumerate(texts.items()):
        name = study.replace(":", "_")
        add(study, names[i % len(names)], f"files/{name[-2:]}/{name}.txt", raw.encode())
    if edge_cases:
        add("syn:s900", "fit", None, None)
        add("syn:s901", "fit", "files/syn_s901.txt", None)
        add("syn:s902", "fit", "files/syn_s902.txt", None)
        (folder / "reports/files/syn_s902.txt").mkdir(parents=True, exist_ok=True)      # a folder cannot be read
        add("syn:s903", "fit", "files/syn_s903.txt", b" \n")
        add("syn:s904", "fit", "files/syn_s904.txt", b"FINDINGS: ___.\n")
        add(TEST_STUDY, "test", "files/syn_s910.txt", b"FINDINGS: Test patient with a large mass.\n")
        add(UNKNOWN_STUDY, None, "files/syn_s911.txt", b"FINDINGS: Unknown patient with a large mass.\n")
    folder.mkdir(parents=True, exist_ok=True)
    out = World(folder / "C02_studies.parquet", folder / "C05_split.parquet", folder / "imagenome.csv",
                folder / "reports", texts)
    studies = pd.DataFrame(rows)
    studies["study_datetime"] = pd.to_datetime(studies["study_datetime"])
    write_table("studies", studies, out.studies)
    write_table("split", pd.DataFrame(split), out.split)
    pd.DataFrame([(s, *r) for s in ("syn:s000", TEST_STUDY) for r in REGIONS],
                 columns=["study_id", "region", "finding", "state"]).to_csv(out.imagenome, index=False)
    return out


if __name__ == "__main__":                       # python -m tests.synthetic_n1 data/interim/t1b1_synthetic
    build_world(sys.argv[1], n_random=int(sys.argv[2]) if len(sys.argv) > 2 else 60)
