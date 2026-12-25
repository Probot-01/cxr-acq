"""T1.B1 report reader N1 on invented text: settings, layout, wording, zones, aggregation (R1 to R26).

Zones are written as in "RLZ LUZ*": a star means zone_inferred=True.
"""

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import cxr.shared.reports_n1 as n1
from cxr.shared.contracts import get_contract
from tests.synthetic_n1 import (
    ATE,
    CON,
    EFF,
    HEART,
    LAYOUT_REPORTS,
    NOD,
    OED,
    OPA,
    PTX,
    layout,
)

ROOT = Path(__file__).resolve().parents[2]
SYN = ROOT / "configs/shared/n1_synthetic.yaml"
REAL = ROOT / "configs/shared/n1.yaml"
ZONES = ROOT / "configs/shared/zones.yaml"
LUNG6 = "RUZ RMZ RLZ LUZ LMZ LLZ"
R3, L3 = "RUZ* RMZ* RLZ*", "LUZ* LMZ* LLZ*"
SIX, EFF4 = f"{R3} {L3}", "RLZ* RCP* LLZ* LCP*"
PTX8 = "RUZ* RMZ* RLZ* RCP* LUZ* LMZ* LLZ* LCP*"
_SETTINGS = n1.configure(SYN)


@pytest.fixture(autouse=True)
def _patterns():
    if n1._state is None or n1._state.settings != _SETTINGS:      # loading takes 0.1 s: only when a test changed it
        n1.configure(SYN)
    n1.clear_cache()
    yield


def states(sentence):
    return {f: s for f, s in n1.label_sentence(sentence).items() if s != "UNM"}


def study(text, regions=(), header="FINDINGS: "):
    return n1.read_study("syn:s1", header + text, regions)


def where(text, finding, state="POS"):
    """Zones of one finding in one state, e.g. {"RLZ", "LLZ*"}."""
    return {r["zone"] + "*" * r["zone_inferred"] for r in study(text).rows
            if r["finding"] == finding and r["state"] == state}


def z(text):
    return set(text.split())


# --- R2, guardrail "Config" ------------------------------------------------------------------

def test_valid_pairs_equal_n2_and_the_contract():
    pairs = yaml.safe_load(ZONES.read_text(encoding="ascii"))["valid_pairs"]
    n2 = yaml.safe_load((ROOT / "configs/paper2/n2.yaml").read_text(encoding="utf-8"))
    assert pairs == n2["settings"]["c1_valid_zones"]
    assert sum(len(v) for v in pairs.values()) == 43
    allowed = {c.name: c.allowed for c in get_contract("labels_n1").columns}
    assert set(pairs) == set(allowed["finding"]) and {x for v in pairs.values() for x in v} == set(allowed["zone"])


@pytest.mark.parametrize("path", [ZONES, SYN, REAL])
def test_config_files_are_ascii(path):
    path.read_bytes().decode("ascii")


def test_every_mapping_line_has_a_comment():
    lines = ZONES.read_text(encoding="ascii").splitlines()
    blocks = ("valid_pairs", "level_zones", "level_words", "side_words", "side_level_words", "finding_terms",
              "imagenome_regions", "chexbert_conditions")
    block, checked = None, 0
    for line in lines:
        if re.match(r"\S", line):
            block = line.split(":")[0]
        elif block in blocks and re.match(r"  \S[^#]*:", line):
            assert "#" in line, line
            checked += 1
    assert checked > 60


def test_unknown_keys_are_errors(tmp_path):
    cfg = yaml.safe_load(SYN.read_text())
    cfg["settings"]["typo"] = 1
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValidationError):
        n1.configure(tmp_path / "c.yaml")
    lex = yaml.safe_load(ZONES.read_text())
    lex["typo"] = 1
    (tmp_path / "z.yaml").write_text(yaml.safe_dump(lex))
    cfg["settings"].pop("typo")
    cfg["settings"]["zones_file"] = str(tmp_path / "z.yaml")
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValidationError):
        n1.configure(tmp_path / "c.yaml")


def test_default_config_is_the_real_one_from_any_folder(tmp_path):
    """A1: without configure() the real config is used, so missing weights raise instead of using patterns."""
    code = ("import cxr.shared.reports_n1 as n1\n"
            "try:\n    n1.label_sentence('No effusion.')\n"
            "except FileNotFoundError as e:\n    print('RAISED', 'CheXbert' in str(e))\n")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, env=env)
    assert r.stdout.strip() == "RAISED True", r.stderr[-800:]


# --- R1, R10, R16, R22, R23, A11, A14, A15: reading and sections -------------------------------

def test_read_report_replaces_bad_bytes(tmp_path):
    p = tmp_path / "r.txt"
    p.write_bytes(b"FINDINGS: No effusion.\xff\n")
    raw = n1.read_report(p)
    assert raw.startswith("FINDINGS: No effusion.") and "\ufffd" in raw
    assert states(n1.sentences(n1.sections(raw))[0]) == {EFF: "NEG"}


def test_layout_reports_cover_the_required_features():
    assert len(LAYOUT_REPORTS) >= 20
    have = set().union(*(r.features for r in LAYOUT_REPORTS))
    assert have >= {"findings", "impression", "conclusion", "combined", "misspelt", "exam_title", "empty_exam_title",
                    "not_read", "no_main", "bare_header", "sub_heading", "unlisted", "numbered", "removed", "wrapped"}
    for r in LAYOUT_REPORTS:
        body = r.raw.split("\n")[1:-1]
        assert all(line.startswith(" ") for line in body) and " " in body
    assert sum("FINAL REPORT" in r.raw for r in LAYOUT_REPORTS) >= 20 and any("___" in r.raw for r in LAYOUT_REPORTS)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("rep", LAYOUT_REPORTS, ids=lambda r: r.name)
def test_layout_report(rep, newline):
    res = n1.read_study("syn:s1", rep.raw.replace("\n", newline))
    got = {f: s for f in n1.findings() if (s := max((r["state"] for r in res.rows if r["finding"] == f),
                                                    key=n1.STATE_ORDER.index)) != "UNM"}
    assert got == rep.expect


LEX = yaml.safe_load(ZONES.read_text(encoding="ascii"))
HEADS = LEX["headers"]


@pytest.mark.parametrize("name", HEADS["findings"] + HEADS["impression"])
def test_main_headers_are_read(name):
    assert "Nodule" in n1.sections(layout("HISTORY: Mass.", f"{name.upper()}: Nodule."))


@pytest.mark.parametrize("name", HEADS["excluded"] + HEADS["not_read"])
def test_other_headers_are_not_read(name):
    text = n1.sections(layout(f"{name.upper()}: Nodule.", "FINDINGS: No effusion."))
    assert "Nodule" not in text and "No effusion" in text


@pytest.mark.parametrize("name", HEADS["excluded"])
def test_excluded_headers_without_main_section(name):
    text = n1.sections(layout(f"{name.upper()}: Nodule.", "No effusion."))
    assert "Nodule" not in text and "No effusion" in text


@pytest.mark.parametrize("name", HEADS["sub_headings"])
def test_sub_headings_keep_the_section_open(name):
    p = n1.parse_sections(layout(f"FINDINGS: Clear.\n{name.upper()}: Small nodule."))
    assert f"{name.upper()}: Small nodule." in p.text and p.unlisted == 0


def test_not_read_sections_and_unlisted_headers_are_counted():
    p = n1.parse_sections(layout("FINDINGS: Clear.", "LEFT WRIST: Mass.", "WET READ: Nodule.", "COMMENT: None."))
    assert p.unlisted == 1 and set(p.not_read) == {"wet read", "comment"} and "Mass" not in p.text


def test_unlisted_header_is_read_without_main_sections():
    p = n1.parse_sections(layout("HISTORY: Mass.", "LEFT WRIST: Nodule."))
    assert "Nodule" in p.text and "Mass" not in p.text and p.section_type == "whole report"


def test_header_order_of_checks():
    assert "Nodule" not in n1.sections(layout("INDICATION FOR CHEST RADIOGRAPH: Nodule.", "FINDINGS: Clear."))
    assert "Nodule" not in n1.sections(layout("NDICATION: Nodule.", "IMPRESSION: Clear."))
    assert "Nodule" in n1.sections(layout("IMPRESSION AND RECOMMENDATION: Nodule."))


def test_section_types():
    kind = lambda *b: n1.parse_sections(layout(*b)).section_type  # noqa: E731
    assert kind("FINDINGS: A b.", "IMPRESSION: C d.") == "findings and impression"
    assert kind("IMPRESSION: C d.") == "impression"
    assert kind("PORTABLE CHEST: C d.") == "findings"
    assert kind("C d.") == "whole report"


@pytest.mark.parametrize("raw", ["", " \n \n", "FINDINGS:\n \n", "FINDINGS: ___.\n", "HISTORY: Cough.\n"])
def test_no_usable_text_gives_no_rows(raw):
    res = n1.read_study("syn:s1", raw)
    assert res.rows == [] and res.reason == "no usable text"


# --- R1, R10: sentences ------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("No effusion. Heart is normal.", ["No effusion.", "Heart is normal."]),
    ("A 1.5 cm nodule. No mass.", ["A 1.5 cm nodule.", "No mass."]),
    ("Dr. ___ was called. No effusion.", ["Dr. ___ was called.", "No effusion."]),
    ("Atelectasis vs. consolidation. Clear apices.", ["Atelectasis vs. consolidation.", "Clear apices."]),
    ("Seen at 5 p.m. on ___. No change.", ["Seen at 5 p.m. on ___.", "No change."]),
    ("Nodule measures 3 cm. No effusion.", ["Nodule measures 3 cm.", "No effusion."]),
    ("Compared to ___. No effusion.", ["Compared to ___.", "No effusion."]),
    ("no effusion. no pneumothorax.", ["no effusion.", "no pneumothorax."]),
    ("", []),
])
def test_sentences(text, expected):
    assert n1.sentences(text) == expected


def test_numbered_items_and_wrapped_lines():
    text = n1.sections("IMPRESSION:\n 1. Small right\n effusion.\n 2. Nodule in the left\n upper lobe\n 3. No edema.\n")
    s = n1.sentences(text)
    assert len(s) == 3 and "Small right effusion" in s[0] and "left upper lobe" in s[1] and "No edema" in s[2]


# --- R4, R5, R13, R19, R25: wording --------------------------------------------------------------

QUOTED = [  # every sentence quoted in requirements.md and the card's four cases
    ("No pleural effusion.", {EFF: "NEG"}),
    ("Effusions have resolved.", {EFF: "NEG"}),
    ("Possible small left effusion.", {EFF: "UNC"}),
    ("The lungs are clear.", {}),
    ("Heart size is normal.", {HEART: "NEG"}),
    ("The cardiac silhouette is unchanged.", {HEART: "UNC"}),
    ("No focal consolidation, pleural effusion, or pneumothorax.", {CON: "NEG", EFF: "NEG", PTX: "NEG"}),
    ("No pneumothorax, but small left effusion.", {PTX: "NEG", EFF: "POS"}),
    ("No interval change in small right effusion.", {EFF: "POS"}),
    ("No increase in the right effusion.", {EFF: "POS"}),
    ("No new consolidation.", {CON: "NEG"}),
    ("No new or worsening consolidation.", {CON: "NEG"}),
    ("Pneumothorax is not seen.", {PTX: "NEG"}),
    ("Effusion is no longer present.", {EFF: "NEG"}),
    ("A small effusion cannot be excluded.", {EFF: "UNC"}),
    ("Pneumothorax is not excluded.", {PTX: "UNC"}),
    ("No mass effect.", {}),
    ("Vertebral collapse is noted.", {}),
    ("Small right hydropneumothorax.", {EFF: "POS", PTX: "POS"}),
    ("Recommend CT to exclude nodule.", {NOD: "UNC"}),
    ("Repeat film to assess for effusion.", {EFF: "UNC"}),
    ("Previously seen right effusion has resolved.", {EFF: "NEG"}),
    ("Right PICC tip in the lower SVC without pneumothorax.", {PTX: "NEG"}),
    ("PLEURA: Normal.", {}),
    ("HEART: Normal.", {HEART: "NEG"}),
    ("Small right effusion, no left effusion.", {EFF: "POS"}),
]

OTHER = [  # my own sentences: the rules must hold beyond the quoted wording
    ("There is no evidence of pneumothorax or pleural effusion.", {PTX: "NEG", EFF: "NEG"}),
    ("Lungs are clear without effusion or edema.", {EFF: "NEG", OED: "NEG"}),
    ("Neither consolidation nor effusion is identified.", {CON: "NEG", EFF: "NEG"}),
    ("No consolidation, effusion, or pneumothorax is seen.", {CON: "NEG", EFF: "NEG", PTX: "NEG"}),
    ("No pneumothorax and no pleural effusion.", {PTX: "NEG", EFF: "NEG"}),
    ("Consolidation and effusion are not seen.", {CON: "NEG", EFF: "NEG"}),
    ("The right pneumothorax has resolved and the left effusion has decreased.", {PTX: "NEG", EFF: "POS"}),
    ("Interval resolution of the left pneumothorax.", {PTX: "NEG"}),
    ("Pneumothorax was present on the prior study but is no longer seen.", {PTX: "NEG"}),
    ("The effusion has not resolved.", {EFF: "POS"}),
    ("Near complete resolution of the right effusion.", {EFF: "POS"}),
    ("The right effusion has partially resolved.", {EFF: "POS"}),
    ("Unchanged small left pneumothorax.", {PTX: "POS"}),
    ("Without significant change in bibasilar atelectasis.", {ATE: "POS"}),
    ("The left effusion has not significantly changed.", {EFF: "POS"}),
    ("No evidence of interval increase in the size of the left effusion.", {EFF: "POS"}),
    ("No significant change in bilateral effusions, bibasilar atelectasis, and cardiomegaly.",
     {EFF: "POS", ATE: "POS", HEART: "POS"}),
    ("A new small effusion, not previously seen.", {EFF: "POS"}),
    ("No pneumothorax, small left effusion.", {PTX: "NEG", EFF: "POS"}),
    ("No pneumothorax with moderate right effusion.", {PTX: "NEG", EFF: "POS"}),
    ("No pneumothorax; there is mild edema.", {PTX: "NEG", OED: "POS"}),
    ("There is no pneumothorax, the heart is enlarged.", {PTX: "NEG", HEART: "POS"}),
    ("No abnormality other than a small right effusion.", {EFF: "POS"}),
    ("Although the effusion has decreased, atelectasis persists.", {EFF: "POS", ATE: "POS"}),
    ("Right lower lobe opacity may represent atelectasis.", {OPA: "POS", ATE: "UNC"}),
    ("Left basilar opacity, likely atelectasis.", {OPA: "POS", ATE: "UNC"}),
    ("Opacity is likely due to atelectasis.", {OPA: "POS", ATE: "UNC"}),
    ("Findings are suspicious for a small pneumothorax.", {PTX: "UNC"}),
    ("A trace effusion is possible.", {EFF: "UNC"}),
    ("Small effusions are not entirely excluded.", {EFF: "UNC"}),
    ("Cannot exclude a small apical pneumothorax.", {PTX: "UNC"}),
    ("No large pneumothorax, but a small one cannot be excluded.", {PTX: "UNC"}),
    ("Probably no effusion.", {EFF: "UNC"}),
    ("Atelectasis versus consolidation at the left base.", {ATE: "UNC", CON: "UNC"}),
    ("Left base atelectasis or consolidation.", {ATE: "UNC", CON: "UNC"}),
    ("The effusion may have increased slightly.", {EFF: "POS"}),
    ("The left effusion is likely unchanged.", {EFF: "POS"}),
    ("CT is recommended for evaluation of the left upper lobe nodule.", {NOD: "POS"}),
    ("Pneumothorax: None.", {PTX: "NEG"}),
    ("The heart is mildly enlarged.", {HEART: "POS"}),
    ("The heart is not enlarged.", {HEART: "NEG"}),
    ("Normal heart size.", {HEART: "NEG"}),
    ("No cardiomegaly.", {HEART: "NEG"}),
    ("Stable cardiomegaly.", {HEART: "POS"}),
    ("Borderline heart size.", {HEART: "UNC"}),
    ("Heart size is at the upper limits of normal.", {HEART: "NEG"}),
    ("The cardiac silhouette is within normal limits.", {HEART: "NEG"}),
    ("Mild enlargement of the cardiac silhouette is unchanged.", {HEART: "POS"}),
    ("The heart and mediastinum are unremarkable.", {HEART: "NEG"}),
    ("Heart size is normal with an enlarged aorta.", {HEART: "NEG"}),
    ("The heart size is stable.", {HEART: "UNC"}),
    ("No evidence of heart failure.", {}),
    ("The mediastinal contours are normal.", {}),
    ("HEART: Mildly enlarged.", {HEART: "POS"}),
    ("HEART: Pacemaker leads in place.", {}),
    ("CARDIOMEDIASTINAL SILHOUETTE: Within normal limits.", {HEART: "NEG"}),
    ("PLEURAL SPACES: No effusion or pneumothorax.", {EFF: "NEG", PTX: "NEG"}),
    ("LUNGS: Clear.", {}),
    ("Small pericardial effusion.", {}),
    ("Collapse of the T12 vertebral body.", {}),
    ("Right lower lobe collapse.", {ATE: "POS"}),
    ("Pulmonary vascular congestion without overt edema.", {OED: "POS"}),
    ("Mild cardiomegaly, no edema.", {HEART: "POS", OED: "NEG"}),
    ("Bibasilar opacities, no effusion or pneumothorax.", {OPA: "POS", EFF: "NEG", PTX: "NEG"}),
    ("The chest is free of consolidation.", {CON: "NEG"}),
    ("The study does not show an effusion.", {EFF: "NEG"}),
    ("Heart size is normal and the lungs show no opacity.", {HEART: "NEG", OPA: "NEG"}),
    ("There is a nodular opacity in the right upper lobe.", {NOD: "POS", OPA: "POS"}),
    ("Pneumonia is suspected.", {}),
    ("Pneumothorax has not recurred.", {PTX: "NEG"}),
    ("Pneumothorax ruled out.", {PTX: "NEG"}),
    ("Pneumothorax cannot be ruled out.", {PTX: "UNC"}),
    ("Is there a pneumothorax?", {PTX: "UNC"}),
    ("The cardiac, mediastinal and hilar contours are normal.", {HEART: "NEG"}),
    ("No focal opacity, small right effusion, stable cardiomegaly.", {OPA: "NEG", EFF: "POS", HEART: "POS"}),
    ("Subtle opacity may reflect atelectasis, although early consolidation is not excluded.",
     {OPA: "POS", ATE: "UNC", CON: "UNC"}),
    ("Possible trace left effusion, no pneumothorax.", {EFF: "UNC", PTX: "NEG"}),
    ("Heart size is within normal limits, and the lungs are clear without consolidation or effusion.",
     {HEART: "NEG", CON: "NEG", EFF: "NEG"}),
    ("There is no evidence for enlargement of the cardiac silhouette.", {HEART: "NEG"}),
    ("HEART: Unchanged.", {HEART: "UNC"}),
    ("The previously enlarged heart is now normal in size.", {HEART: "NEG"}),
    ("The heart was enlarged on the prior study and is now normal.", {HEART: "NEG"}),
    ("No larger pleural effusions.", {EFF: "NEG"}),
    ("The effusion is no larger.", {EFF: "POS"}),
    ("The heart is slightly larger than before.", {HEART: "UNC"}),
    ("No pneumothorax, large right effusion.", {PTX: "NEG", EFF: "POS"}),
]


@pytest.mark.parametrize("sentence,expected", QUOTED + OTHER)
def test_wording(sentence, expected):
    assert states(sentence) == expected


@pytest.mark.parametrize("sentence,expected", QUOTED[:12] + OTHER[:12])
def test_wording_does_not_depend_on_case(sentence, expected):
    assert states(sentence.upper()) == expected and states(sentence.lower()) == expected


# --- R1, R11, R26: label_sentence, backends, cache -------------------------------------------------

def _use_double(tmp_path, **settings):
    cfg = {"settings": {"backend": "double", "zones_file": str(ZONES), "cache_size": 100, **settings}}
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(cfg))
    n1.configure(tmp_path / "d.yaml")
    return n1.backend()


def test_label_sentence_returns_all_findings():
    out = n1.label_sentence("Small left effusion.")
    assert list(out) == list(LEX["valid_pairs"]) and out[EFF] == "POS" and set(out.values()) == {"POS", "UNM"}


@pytest.mark.parametrize("sentence", ["  Small RIGHT effusion with atelectasis.  ", "HEART: Normal.", "Abc, def."])
def test_one_clause_reaches_the_backend_unchanged_and_once(tmp_path, sentence):
    b = _use_double(tmp_path)
    n1.label_sentence(sentence)
    assert b.calls == [sentence]


def test_clauses_are_merged_by_state_order(tmp_path):
    b = _use_double(tmp_path)
    b.answers = {"small right effusion": {EFF: "NEG"}, "large left effusion.": {EFF: "POS"}}
    assert n1.label_sentence("small right effusion; large left effusion.")[EFF] == "POS"
    b.answers = {"small right effusion": {PTX: "UNC"}, "large left effusion.": {PTX: "NEG"}}
    n1.clear_cache()
    assert n1.label_sentence("small right effusion; large left effusion.")[PTX] == "UNC"


def test_cache_gives_the_same_results_and_stays_small(tmp_path):
    texts = [s for s, _ in QUOTED + OTHER]
    with_cache = [n1.label_sentence(t) for t in texts + texts]
    cfg = yaml.safe_load(SYN.read_text())
    cfg["settings"]["cache_size"] = 0
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    n1.configure(tmp_path / "c.yaml")
    assert [n1.label_sentence(t) for t in texts + texts] == with_cache
    b = _use_double(tmp_path, cache_size=3)
    for t in ["a.", "b.", "a.", "c.", "d.", "a."]:
        n1.label_sentence(t)
    assert b.calls.count("b.") == 1 and n1.cache_len() == 3


def test_repeated_clauses_are_labelled_once(tmp_path):
    b = _use_double(tmp_path, cache_size=0)
    n1.label_clauses(["No effusion.", "Clear.", "No effusion."])
    assert sorted(b.calls) == ["Clear.", "No effusion."]


# --- R6, R7, R14, R15, R19, R24: zones ---------------------------------------------------------------

ZONE_CASES = [
    # quoted in requirements.md
    ("Small right effusion and left lower lobe atelectasis.", EFF, "RLZ* RCP*"),
    ("Small right effusion and left lower lobe atelectasis.", ATE, "LLZ"),
    ("Retrocardiac opacity.", OPA, "LLZ*"),
    ("Right retrocardiac opacity.", OPA, "RLZ*"),
    ("Retrocardiac opacity and small right effusion.", OPA, "LLZ*"),
    ("Right lower lobe and left upper lobe opacities.", OPA, "RLZ LUZ"),
    ("Right middle and lower lobe opacity.", OPA, "RMZ RLZ"),
    ("Bibasilar opacities, right greater than left.", OPA, "RLZ LLZ"),
    ("Left lower lobe atelectasis and effusion.", EFF, "LLZ* LCP*"),
    ("Left lower lobe atelectasis and edema.", OED, SIX),
    ("Left lower lobe atelectasis and cardiomegaly.", HEART, "CS"),
    ("Atelectasis and effusion at the left base.", ATE, L3),
    ("Atelectasis and effusion at the left base.", EFF, "LLZ"),
    ("Lingular opacity.", OPA, "LMZ"),
    ("Opacity in the lingula.", OPA, "LMZ"),
    # side and level combinations
    ("Pleural effusion is present.", EFF, EFF4),
    ("Right effusion.", EFF, "RLZ* RCP*"),
    ("Bilateral effusions.", EFF, EFF4),
    ("Basilar atelectasis.", ATE, "RLZ* LLZ*"),
    ("Left apical pneumothorax.", PTX, "LUZ"),
    ("Bilateral lower lobe consolidation.", CON, "RLZ LLZ"),
    ("Cardiomegaly.", HEART, "CS"),
    # my own
    ("Right-sided pleural effusion.", EFF, "RLZ* RCP*"),
    ("There is an opacity in the right upper lobe.", OPA, "RUZ"),
    ("In the right upper lobe, there is a nodule.", NOD, "RUZ"),
    ("Consolidation of the right mid and lower lung zones.", CON, "RMZ RLZ"),
    ("Right and left lower lobe opacities.", OPA, "RLZ LLZ"),
    ("Opacities in the lower lobes bilaterally.", OPA, "RLZ LLZ"),
    ("Nodule at the apex of the left lung.", NOD, "LUZ"),
    ("Left pneumothorax at the apex.", PTX, "LUZ"),
    ("Opacities in the right upper lobe and in the left lower lobe.", OPA, "RUZ LLZ"),
    ("Opacity in the right lung, mostly in the right lower lobe.", OPA, "RLZ"),
    ("Effusions, right greater than left.", EFF, EFF4),
    ("Small effusion at the left costophrenic angle.", EFF, "LCP"),
    ("RLL consolidation.", CON, "RLZ"),
    ("Right upper lobe nodular opacity.", OPA, "RUZ"),
    ("Right upper lobe nodular opacity.", NOD, "RUZ"),
    ("Moderate right effusion with adjacent atelectasis.", ATE, R3),
    ("Atelectasis and small left effusion.", ATE, SIX),
    ("Right effusion, left basilar atelectasis and mild edema.", ATE, "LLZ"),
    ("Right effusion, left basilar atelectasis and mild edema.", OED, SIX),
    ("Right perihilar edema.", OED, "RMZ"),
    ("Left lung is clear with right effusion.", EFF, "RLZ* RCP*"),
    ("Right chest tube in place with left effusion.", EFF, "LLZ* LCP*"),
    ("LUNGS: Right lower lobe consolidation.", CON, "RLZ"),
    ("UPPER ABDOMEN: Pneumothorax.", PTX, PTX8),
    ("Effusion at both bases and right apical pneumothorax.", EFF, "RLZ LLZ"),
    ("Effusion at both bases and right apical pneumothorax.", PTX, "RUZ"),
    ("Opacity in the right upper lobe and left lower lobe nodule.", NOD, "LLZ"),
    ("A nodule or mass is present in the left upper lobe.", NOD, "LUZ"),
    ("Upper lobe opacities bilaterally with lower lobe atelectasis on the left.", OPA, "RUZ LUZ"),
    ("Upper lobe opacities bilaterally with lower lobe atelectasis on the left.", ATE, "LLZ"),
    ("Mid and lower left lung consolidation.", CON, "LMZ LLZ"),
    ("Right lower and left upper lobe consolidations.", CON, "RLZ LUZ"),
    ("Consolidation in both lower lobes and the right middle lobe.", CON, "RLZ LLZ RMZ"),
    ("Right pneumothorax, no effusion, left basilar opacity.", OPA, "LLZ"),
    ("Retrocardiac and right basilar opacities.", OPA, "LLZ* RLZ"),
    ("Retrocardiac atelectasis and effusion.", EFF, EFF4),
    ("Right greater than left basilar atelectasis.", ATE, "RLZ LLZ"),
    ("Left IJ catheter tip in the upper SVC, small right effusion.", EFF, "RLZ* RCP*"),
    ("There is a moderate right and a small left pleural effusion.", EFF, EFF4),
    ("Large right upper lobe and small left lower lobe opacities.", OPA, "RUZ LLZ"),
    ("Consolidation is seen in the right lung, not in the left.", CON, R3),
    ("Consolidation in the right lower lobe but not in the left lower lobe.", CON, "RLZ"),
    ("Clear right lung and small left effusion.", EFF, "LLZ* LCP*"),
    ("Opacity at the left base may be due to effusion, atelectasis or both.", OPA, "LLZ"),
]


@pytest.mark.parametrize("text,finding,expected", ZONE_CASES)
def test_zones(text, finding, expected):
    assert where(text, finding) == z(expected)


@pytest.mark.parametrize("text,finding,expected", [
    ("Right PICC tip in the lower SVC without pneumothorax.", PTX, PTX8),
    ("Previously seen right effusion has resolved.", EFF, "RLZ* RCP*"),
    ("Right lower lobe opacity without effusion.", EFF, EFF4),
    ("Small right effusion, no left effusion.", EFF, "LLZ* LCP*"),
    ("No right effusion.", EFF, "RLZ* RCP*"),
    ("Neither the right nor the left lung shows consolidation.", CON, SIX),
    ("At the right base, no effusion.", EFF, "RLZ"),
    ("There is no consolidation in the right lung, but there is consolidation in the left lower lobe.", CON, R3),
])
def test_zones_of_negated_findings(text, finding, expected):
    assert where(text, finding, "NEG") == z(expected)


@pytest.mark.parametrize("phrase", LEX["no_zone_phrases"])
def test_words_that_set_no_zone(phrase):
    text = f"{phrase.capitalize()} is noted, with an opacity."
    assert where(text, OPA) == z(SIX), text
    assert where(f"Opacity, {phrase}.", OPA) == z(SIX)


@pytest.mark.parametrize("text", ["Left subclavian line. Opacity.", "Left lower rib fracture with opacity.",
                                  "Status post left upper lobe resection with opacity.",
                                  "Right-sided chest tube, opacity."])
def test_devices_and_bones_set_no_zone(text):
    assert where(text, OPA) == z(SIX)


def test_shared_sides_are_counted_by_direction():
    c = study("Left lower lobe atelectasis and effusion. Atelectasis and opacity at the right base.").counts
    assert c["shared_forward"] == 1 and c["shared_backward"] == 1
    assert study("Left lower lobe atelectasis and edema.").counts["shared_forward"] == 0


def test_finding_without_a_word_of_ours(tmp_path):
    """A17: CheXbert may report a finding that the word list does not see."""
    one = n1.assign_zone("Blunting of the left costophrenic angle", [EFF])[EFF]
    assert one.zones == {"LCP": False} and one.rule == "no_word"
    two = n1.assign_zone("Blunting at the left base, clear right apex", [EFF])[EFF]
    assert set(two.zones) == {"RLZ", "RCP", "LLZ", "LCP"} and all(two.zones.values())


# --- R3, R8: rows and aggregation ----------------------------------------------------------------------

def test_every_read_study_has_43_rows_in_contract_form():
    res = study("The lungs are clear.")
    assert len(res.rows) == 43 and {(r["finding"], r["zone"]) for r in res.rows} == {
        (f, zone) for f, zs in LEX["valid_pairs"].items() for zone in zs}
    unm = {"state": "UNM", "zone_inferred": False, "source": "text", "sentence_ids": []}
    assert all(r == {**r, **unm} for r in res.rows)
    assert set(res.rows[0]) == {c.name for c in get_contract("labels_n1").columns}


def test_invalid_zone_is_counted_and_not_moved():
    res = study("Right apical effusion.")
    assert res.counts["invalid_zone"] == 1 and {r["state"] for r in res.rows} == {"UNM"}


@pytest.mark.parametrize("first,second,winner,ids", [
    ("Small right effusion.", "No right effusion.", "POS", [0]),
    ("No right effusion.", "Small right effusion.", "POS", [1]),
    ("Possible right effusion.", "No right effusion.", "UNC", [0]),
    ("Possible right effusion.", "Small right effusion.", "POS", [1]),
    ("Small right effusion.", "Moderate right effusion.", "POS", [0, 1]),
    ("No right effusion.", "The lungs are clear.", "NEG", [0]),
])
def test_aggregation_order_and_sentence_ids(first, second, winner, ids):
    rows = {(r["finding"], r["zone"]): r for r in study(f"{first} {second}").rows}
    assert rows[(EFF, "RLZ")]["state"] == winner and rows[(EFF, "RLZ")]["sentence_ids"] == ids
    assert rows[(EFF, "LLZ")]["state"] == "UNM"


def test_flag_is_false_when_one_supporting_sentence_names_the_zone():
    assert where("Right effusion. Right basilar effusion.", EFF) == z("RLZ RCP*")
    assert where("Right effusion. No right basilar effusion.", EFF) == z("RLZ* RCP*")


def test_counters_for_t1b2():
    c = study("Opacity in the right upper lobe. The opacity is unchanged.").counts
    assert c["added_pos_zones"] == 5 and c["unlocalised"] == 1
    assert study("The opacity is unchanged.").counts["added_pos_zones"] == 0
    assert study("Heart size is normal. The cardiac silhouette is unchanged.").counts["heart_neg_lost"] == 1
    assert study("Heart size is normal. No effusion.").counts["heart_neg_lost"] == 0


# --- R9, R20: ImaGenome ----------------------------------------------------------------------------------

def test_imagenome_overrides_only_text_pos_and_neg():
    text = "Right basilar effusion. No left effusion. Possible right upper lobe consolidation."
    regions = [("right lower lung zone", EFF, "NEG"), ("left lower lung zone", EFF, "POS"),
               ("right upper lung zone", CON, "POS"), ("left mid lung zone", OPA, "POS")]
    res = study(text, regions)
    rows = {(r["finding"], r["zone"]): r for r in res.rows}
    assert (rows[(EFF, "RLZ")]["state"], rows[(EFF, "RLZ")]["source"]) == ("NEG", "imagenome")
    assert rows[(EFF, "RLZ")]["sentence_ids"] == [0]
    left = rows[(EFF, "LLZ")]
    assert (left["state"], left["source"]) == ("POS", "imagenome")
    assert (left["zone_inferred"], left["sentence_ids"]) == (False, [1])
    assert rows[(EFF, "LCP")]["source"] == "text" and rows[(EFF, "LCP")]["zone_inferred"]
    assert (rows[(CON, "RUZ")]["state"], rows[(CON, "RUZ")]["source"]) == ("UNC", "text")
    assert (rows[(OPA, "LMZ")]["state"], rows[(OPA, "LMZ")]["source"]) == ("UNM", "text")
    assert res.counts["imagenome_used"] == 2 and res.counts["imagenome_text_kept"] == 2


def test_imagenome_regions_that_share_a_zone_and_unmapped_regions():
    regions = [("right upper lung zone", CON, "NEG"), ("right apical zone", CON, "POS"), ("right lung", CON, "POS"),
               ("right apical zone", EFF, "POS")]
    res = study("Right upper lobe consolidation.", regions)
    row = next(r for r in res.rows if (r["finding"], r["zone"]) == (CON, "RUZ"))
    assert row["state"] == "POS" and row["source"] == "imagenome"
    assert res.counts["imagenome_unmapped"] == 1 and res.counts["imagenome_invalid"] == 1
    with pytest.raises(ValueError):
        study("Clear.", [("right upper lung zone", CON, "UNC")])


# --- guardrails: UNM is never NEG; no text in errors ---------------------------------------------------------

def test_unm_check_catches_an_injected_bug(monkeypatch):
    real = n1._row
    monkeypatch.setattr(n1, "_row", lambda *a, **k: {**real(*a, **k), "state": "NEG"})
    with pytest.raises(n1.UnmentionedError) as e:
        study("Secret sentence about the lungs.")
    assert "Secret" not in str(e.value) and "syn:s1" in str(e.value)


@pytest.mark.parametrize("bad", [{"state": "NEG"}, {"sentence_ids": [0]}, {"zone_inferred": True},
                                 {"source": "imagenome"}])
def test_unm_check_on_single_rows(bad):
    rows = study("Clear.").rows
    n1.check_unm(rows, "syn:s1")
    with pytest.raises(n1.UnmentionedError):
        n1.check_unm([{**rows[0], **bad}], "syn:s1")


def test_no_networking_or_heavy_imports():
    """Reading with patterns loads neither torch, transformers nor any networking module of ours."""
    code = (f"import sys\nimport cxr.shared.reports_n1 as n1\nn1.configure(r'{SYN}')\n"
            "n1.read_study('syn:s1', 'FINDINGS: Small effusion.')\n"
            "print([m for m in ('torch', 'transformers', 'requests', 'urllib3') if m in sys.modules])")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.stdout.strip() == "[]", r.stderr[-800:]
    src = (ROOT / "src/cxr/shared/reports_n1.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from) (socket|http|urllib|requests)", src, re.M)


# --- the 100 T0.B1 reports --------------------------------------------------------------------------------------

NAMES = {"pleural effusion": EFF, "consolidation": CON, "pneumothorax": PTX, "opacity": OPA,
         "cardiac silhouette": HEART}
SIDES = {"right": {"R"}, "left": {"L"}, "bilateral": {"R", "L"}, "none": {"R", "L"}}
REPORTS = ROOT / "tests/fixtures/reports"


@pytest.mark.parametrize("row", list(csv.DictReader((REPORTS / "categories.csv").open(encoding="utf-8"))),
                         ids=lambda r: r["report_id"])
def test_t0b1_report(row):
    finding = NAMES[row["finding"]]
    path = next(REPORTS.rglob(Path(row["file"]).name))
    rows = [r for r in n1.read_study(row["report_id"], n1.read_report(path)).rows if r["finding"] == finding]
    hit = [r for r in rows if r["state"] != "UNM"]
    if row["state"] == "UNM":
        assert not hit
    else:
        assert {r["state"] for r in hit} == {row["state"]}
        assert {r["zone"][0] for r in hit} == SIDES[row["laterality"]]
