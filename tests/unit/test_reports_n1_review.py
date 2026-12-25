"""Fixes after the review of Unit 1 (F1 to F8), on invented text.

``labels`` writes a result as in "pleural_effusion POS RLZ* RCP*": a star means zone_inferred=True.
"""

import re
from pathlib import Path

import pytest
import yaml

import cxr.shared.reports_n1 as n1
from tests.synthetic_n1 import (
    ATE,
    CON,
    EFF,
    HEART,
    NOD,
    OED,
    OPA,
    PTX,
    REVIEW_G1,
    REVIEW_G2,
    REVIEW_G6,
    SENTENCES,
    generated,
    joined_locations,
    layout,
    mirrored,
)

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "configs/shared/n1_synthetic.yaml"
ZONES = ROOT / "configs/shared/zones.yaml"
_SETTINGS = n1.configure(SYN)
ER, EL = "RLZ* RCP*", "LLZ* LCP*"
R3, L3 = "RUZ* RMZ* RLZ*", "LUZ* LMZ* LLZ*"
PR, PL = f"{R3} RCP*", f"{L3} LCP*"
MIRROR = {"R": "L", "L": "R", "C": "C"}


@pytest.fixture(autouse=True)
def _patterns():
    if n1._state is None or n1._state.settings != _SETTINGS:
        n1.configure(SYN)
    yield


def rows(raw):
    """{(finding, zone): (state, zone_inferred)} without UNM."""
    return {(r["finding"], r["zone"]): (r["state"], r["zone_inferred"])
            for r in n1.read_study("syn:s1", raw).rows if r["state"] != "UNM"}


def labels(text, header="FINDINGS: "):
    out = {}
    for (f, zone), (state, inferred) in rows(header + text).items():
        out.setdefault(f"{f} {state}", set()).add(zone + "*" * inferred)
    return out


def expected(*groups):
    return {f"{f} {state}": set(zones.split()) for f, state, zones in groups}


# --- F1: a part without its own finding word ------------------------------------------------------------------

BOTH_POS = [(EFF, "POS", f"{ER} {EL}")]
RIGHT_ONLY = [(EFF, "POS", ER), (EFF, "NEG", EL)]
F1 = [
    ("Small right pleural effusion, none on the left.", RIGHT_ONLY),
    ("Small right effusion with none on the left.", RIGHT_ONLY),
    ("Effusions: small right, none left.", RIGHT_ONLY),
    ("No effusion on the left, small on the right.", RIGHT_ONLY),
    ("No effusion on the left, but on the right.", RIGHT_ONLY),
    ("The right effusion has decreased while the left has increased.", BOTH_POS),
    ("Pneumothorax: none.", [(PTX, "NEG", f"{PR} {PL}")]),
    # the same rule in other words
    ("There is no effusion on the left and a small one on the right.", RIGHT_ONLY),
    ("Small right effusion; none is seen on the left.", RIGHT_ONLY),
    ("Right effusion is seen, but none on the left.", RIGHT_ONLY),
    ("Left effusion has resolved, right persists.", RIGHT_ONLY),
    ("The right effusion is small, the left is moderate.", BOTH_POS),
    ("Right effusion, possible on the left.", [(EFF, "POS", ER), (EFF, "UNC", EL)]),
    ("Right lower lobe opacity, none in the left lung.", [(OPA, "POS", "RLZ"), (OPA, "NEG", L3)]),
    ("Nodule in the right upper lobe, new in the left lower lobe.", [(NOD, "POS", "RUZ LLZ")]),
    ("Right pneumothorax or effusion, none on the left.",
     [(PTX, "UNC", PR), (EFF, "UNC", ER), (PTX, "NEG", PL), (EFF, "NEG", EL)]),
    ("Right effusion with atelectasis, none on the left.", [(EFF, "POS", ER), (EFF, "NEG", EL), (ATE, "POS", R3)]),
    ("The left lung shows a new consolidation, the right does not.", [(CON, "POS", L3), (CON, "NEG", R3)]),
    # what follows such a part is a statement of its own
    ("Nodules in the right lung, none on the left, and mild cardiomegaly.",
     [(NOD, "POS", R3), (NOD, "NEG", L3), (HEART, "POS", "CS")]),
    ("Right effusion with none on the left and right lung base atelectasis.", [*RIGHT_ONLY, (ATE, "POS", "RLZ")]),
    ("Right effusion is seen, but none on the left, and small left pneumothorax.", [*RIGHT_ONLY, (PTX, "POS", PL)]),
    # "none" never speaks about the part before it
    ("Small right effusion, none elsewhere.", [(EFF, "POS", ER)]),
    ("Multiple left nodules, none calcified.", [(NOD, "POS", L3)]),
    ("Effusion or pneumothorax: none.", [(EFF, "NEG", f"{ER} {EL}"), (PTX, "NEG", f"{PR} {PL}")]),
    # these only describe or place the finding before them
    ("Bilateral opacities, worse on the right.", [(OPA, "POS", f"{R3} {L3}")]),
    ("Consolidation, right lower lobe.", [(CON, "POS", "RLZ")]),
    ("Effusion, small on the right.", [(EFF, "POS", ER)]),
    ("Consolidation in the right upper lobe and in the left lower lobe.", [(CON, "POS", "RUZ LLZ")]),
    ("Right effusion, resolved on the left.", RIGHT_ONLY),
    ("Consolidation in the left lower lobe but absent on the right.", [(CON, "POS", "LLZ"), (CON, "NEG", R3)]),
    # another subject takes no finding
    ("Right effusion, left not assessed.", [(EFF, "POS", ER)]),
    ("Small right effusion, left lung unchanged.", [(EFF, "POS", ER)]),
    ("Small right effusion, left hemidiaphragm is elevated.", [(EFF, "POS", ER)]),
    ("Right rib fracture, none on the left.", []),
]


@pytest.mark.parametrize("text,want", F1)
def test_f1_part_without_a_finding_word(text, want):
    assert labels(text) == expected(*want)


def test_f1_works_with_every_backend(tmp_path):
    """The finding word is added to the clause that the backend reads, in memory only."""
    cfg = {"settings": {"backend": "double", "zones_file": str(ZONES), "cache_size": 0}}
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(cfg))
    n1.configure(tmp_path / "d.yaml")
    b = n1.backend()
    b.answers = {"Small right effusion": {EFF: "POS"}, "no effusion on the left.": {EFF: "NEG"}}
    assert labels("Small right effusion, none on the left.") == expected(*RIGHT_ONLY)
    assert b.calls == ["Small right effusion", "no effusion on the left."]
    b.calls.clear()
    n1.label_sentence("The right effusion has decreased while the left has increased.")
    assert b.calls == ["The right effusion has decreased", "the left effusion has increased."]


# --- F2: the judgement must belong to the heart -----------------------------------------------------------------

@pytest.mark.parametrize("text,heart", [
    ("Heart size is unchanged, with a large right effusion.", "UNC"),
    ("Heart size is difficult to assess given the large left effusion.", "UNC"),
    ("Cardiac silhouette is obscured by large left effusion.", "UNC"),
    ("Cardiac silhouette is stable, enlarged pulmonary arteries.", "UNC"),
    ("Heart is obscured by a large left effusion.", "UNM"),
    ("Large left effusion obscures the heart.", "UNM"),
    ("Large left effusion obscures the cardiac silhouette.", "UNC"),
    ("Dilated aorta, heart size stable.", "UNC"),
    ("Heart size is stable with normal mediastinal contours.", "UNC"),
    ("Heart is mildly enlarged, with a small effusion.", "POS"),
    ("Cardiac silhouette is stable, enlarged.", "POS"),
    ("Heart is enlarged compared to the prior study.", "POS"),
    ("There is mild enlargement of the heart.", "POS"),
    ("Heart is normal size.", "NEG"),
    ("Heart size is at the upper limits of normal.", "NEG"),
    ("Heart size is within normal limits.", "NEG"),
    ("Heart size and pulmonary vasculature are normal.", "NEG"),
])
def test_f2_judgement_belongs_to_the_heart(text, heart):
    assert n1.label_sentence(text)[HEART] == heart


# --- F3: a normal statement about one lung ----------------------------------------------------------------------

@pytest.mark.parametrize("text,want", [
    ("Small left pneumothorax, right lung clear.", [(PTX, "POS", PL)]),
    ("Small left effusion with clear right lung.", [(EFF, "POS", EL)]),
    ("Left effusion and clear right lung.", [(EFF, "POS", EL)]),
    ("Moderate right effusion, left lung is well aerated.", [(EFF, "POS", ER)]),
    ("Left basilar opacity, right lung clear.", [(OPA, "POS", "LLZ")]),
    ("Right lower lobe consolidation, left lung clear.", [(CON, "POS", "RLZ")]),
    ("Right lung clear, small left effusion.", [(EFF, "POS", EL)]),
    ("Small effusion, right lung clear.", [(EFF, "POS", f"{ER} {EL}")]),
    ("Lungs are clear on the right with a small left effusion.", [(EFF, "POS", EL)]),
    ("Left pneumothorax, right lung hyperinflated.", [(PTX, "POS", PL)]),
    ("The right lung is clear of consolidation.", [(CON, "NEG", R3)]),
    ("The left costophrenic angle is blunted, which may represent a small effusion.", [(EFF, "UNC", "LCP")]),
    ("There is a clear right lower lobe opacity.", [(OPA, "POS", "RLZ")]),
])
def test_f3_normal_lung_gives_no_side(text, want):
    assert labels(text) == expected(*want)


# --- F4, F7 and the answers: single words -----------------------------------------------------------------------

@pytest.mark.parametrize("text,want", [
    ("Left lower lobe opacity, atelectasis versus pneumonia.", {OPA: "POS", ATE: "UNC"}),
    ("Right base atelectasis vs infection.", {ATE: "UNC"}),
    ("Right base atelectasis vs. infection.", {ATE: "UNC"}),
    ("Pneumonia versus atelectasis at the right base.", {ATE: "UNC"}),
    ("Small effusion versus pleural thickening.", {EFF: "UNC"}),
    ("Right effusion has increased versus prior.", {EFF: "POS"}),
    ("Interval clearing of the consolidation.", {CON: "UNC"}),
    ("Clearing of the left basilar opacity.", {OPA: "UNC"}),
    ("Partial clearing of the consolidation.", {CON: "POS"}),
    ("The consolidation is clearing.", {CON: "POS"}),
    ("No clearing of the consolidation.", {CON: "POS"}),
    ("Right lower lobe infiltrate.", {OPA: "POS"}),
    ("No infiltrates or effusion.", {OPA: "NEG", EFF: "NEG"}),
    ("Patchy infiltration in the left lung.", {OPA: "POS"}),
    ("Effusion, if any, is small.", {EFF: "UNC"}),
    ("Minimal if any effusion.", {EFF: "UNC"}),
    ("Effusions are small if present.", {EFF: "UNC"}),
    ("Airspace disease in the left lower lobe.", {CON: "POS"}),
])
def test_f4_f7_wording(text, want):
    assert {f: s for f, s in n1.label_sentence(text).items() if s != "UNM"} == want


# --- F5: headings ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("block,want", [
    ("PNEUMOTHORAX: None.", [(PTX, "NEG", f"{PR} {PL}")]),
    ("PNEUMOTHORAX: No pneumothorax.", [(PTX, "NEG", f"{PR} {PL}")]),
    ("PNEUMOTHORAX: None seen.", [(PTX, "NEG", f"{PR} {PL}")]),
    ("PLEURAL EFFUSION: Small, left.", [(EFF, "POS", EL)]),
    ("EFFUSION: Small right, none left.", RIGHT_ONLY),
    ("CONSOLIDATION: Right lower lobe.", [(CON, "POS", "RLZ")]),
    ("CONSOLIDATION: No.", [(CON, "NEG", f"{R3} {L3}")]),
    ("NODULES: None suspicious.", [(NOD, "UNC", f"{R3} {L3}")]),
    ("EFFUSION: No significant effusion.", [(EFF, "NEG", f"{ER} {EL}")]),
    ("PULMONARY EDEMA: Mild.", [(OED, "POS", f"{R3} {L3}")]),
    # a heading alone is not a finding
    ("PNEUMOTHORAX: The lungs are clear.", []),
    ("CONSOLIDATION: Small left effusion.", [(EFF, "POS", EL)]),
    ("PLEURA: Normal.", []),
    # RIGHT LUNG and LEFT LUNG give the side, to every sentence under them
    ("RIGHT LUNG: Basilar opacity. Small effusion.", [(OPA, "POS", "RLZ"), (EFF, "POS", ER)]),
    ("LEFT LUNG: No consolidation.", [(CON, "NEG", L3)]),
    ("LEFT LUNG: Mild edema.", [(OED, "POS", L3)]),
    ("RIGHT LUNG: Clear.\nLEFT LUNG: Nodule in the upper lobe.", [(NOD, "POS", "LUZ")]),
    ("RIGHT LUNG: Clear. Left basilar opacity.", [(OPA, "POS", "LLZ")]),
    ("RIGHT LUNG: Clear.\nPLEURA: Small effusion.", [(EFF, "POS", f"{ER} {EL}")]),
])
def test_f5_headings_inside_findings(block, want):
    assert labels(layout("FINDINGS:\n" + block), header="") == expected(*want)


def test_f5_all_headings_of_one_report_are_read():
    raw = layout("FINDINGS:", "LUNGS: Right lower lobe consolidation.", "PNEUMOTHORAX: None.",
                 "PLEURA: Small left effusion.", "HEART: Mildly enlarged.")
    assert labels(raw, header="") == expected((CON, "POS", "RLZ"), (PTX, "NEG", f"{PR} {PL}"), (EFF, "POS", EL),
                                              (HEART, "POS", "CS"))


def test_f5_a_sub_heading_after_an_unlisted_heading_continues_the_section():
    raw = layout("FINDINGS: Small nodule.", "LEFT WRIST: Mass.", "OTHER: Edema.", "PLEURA: Small left effusion.")
    p = n1.parse_sections(raw)
    assert labels(raw, header="") == expected((NOD, "POS", f"{R3} {L3}"), (EFF, "POS", EL)) and p.unlisted == 2
    closed = n1.sections(layout("FINDINGS: Small nodule.", "WET READ: Mass.", "PLEURA: Small left effusion."))
    assert "effusion" not in closed


# --- F6: a main header without text counts as absent -----------------------------------------------------------------

def test_f6_empty_main_headers():
    kind = lambda *b: n1.parse_sections(layout(*b))  # noqa: E731
    p = kind("HISTORY: Mass.", "Small left effusion.", "FINDINGS:", "IMPRESSION:")
    assert p.section_type == "whole report" and "effusion" in p.text and "Mass" not in p.text
    p = kind("FINDINGS:", "IMPRESSION: Small effusion.")
    assert p.section_type == "impression" and p.text == "Small effusion."
    p = kind("FINDINGS: ___.", "LEFT WRIST: Nodule.")
    assert p.section_type == "whole report" and "Nodule" in p.text


# --- F8: general safety tests over a large set of sentences ----------------------------------------------------

POOL = list(dict.fromkeys([*SENTENCES, *generated(), *(t for t, _ in F1), *(t for t, *_ in joined_locations()),
                           *(t for t, _ in REVIEW_G1 + REVIEW_G2 + REVIEW_G6)]))        # G1 asked for these
NO_MIRROR = ("lingula", "rml", "middle lobe")                    # these have no counterpart on the other side
# retrocardiac without a side of its own means the left lower zone (D7), so it has no mirror image
SIDED_RETRO = re.compile(r"(?:left|right) retrocardiac|retrocardiac region on the (?:left|right)")
CLEAR, FRACTURE, HEARTS = "Right lung clear", "No fracture", ["Heart size is normal", "Heart is enlarged"]


def test_pool_is_large():
    assert len(POOL) > 1000


def test_f8_mirror():
    """Swapping left and right in the text swaps the zones in the result."""
    bad = []
    for text in POOL:
        low = text.lower()
        if any(w in low for w in NO_MIRROR) or "retrocardiac" in low and not SIDED_RETRO.search(low):
            continue
        a = {(f, MIRROR[zone[0]] + zone[1:]): v for (f, zone), v in rows(f"FINDINGS: {text}").items()}
        if a != rows(f"FINDINGS: {mirrored(text)}"):
            bad.append(text)
    assert not bad, f"{len(bad)} of {len(POOL)}: {bad[:40]}"


@pytest.mark.parametrize("extra", [CLEAR, FRACTURE, *HEARTS])
@pytest.mark.parametrize("form", ["sentence", "comma"])
def test_f8_added_text_changes_nothing_else(extra, form):
    bad = []
    for text in POOL:
        if form == "sentence":
            more = f"{text}{'' if text[-1] in '.?' else '.'} {extra}."
        elif text[-1] == ".":
            more = f"{text[:-1]}, {extra[0].lower()}{extra[1:]}."
        else:
            continue
        a, b = (({k: v for k, v in rows(f"FINDINGS: {t}").items() if k[0] != HEART}) for t in (text, more))
        if a != b:
            bad.append(text)
    assert not bad, f"{len(bad)} of {len(POOL)}: {bad[:40]}"
