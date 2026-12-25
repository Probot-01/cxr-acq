"""Fixes after the second review of the reader (G1, G2, G6, G7), on invented text. The device tests (G3) are in
test_reports_n1_chexbert.py and the resume test (G4) is in tests/integration/test_t1b1_labels.py."""

import pytest

import cxr.shared.reports_n1 as n1
from tests.synthetic_n1 import (
    CON,
    EFF,
    ER,
    HEART,
    L3,
    OED,
    OPA,
    PTX,
    R3,
    REVIEW_G1,
    REVIEW_G2,
    REVIEW_G6,
    joined_locations,
    layout,
)
from tests.unit.test_reports_n1_review import EL, PL, PR, SYN, expected, labels


@pytest.fixture(autouse=True)
def _patterns():
    n1.configure(SYN)


# --- G1: a joined location is one unit ----------------------------------------------------------------------------

def test_g1_grid():
    grid = joined_locations()
    assert len(grid) >= 4 * 8 * 8
    bad = [(t, labels(t)) for t, f, zones in grid if labels(t) != expected((f, "POS", zones))]
    assert not bad, f"{len(bad)} of {len(grid)}: {bad[:20]}"


@pytest.mark.parametrize("text,want", REVIEW_G1)
def test_g1_joined_location(text, want):
    assert labels(text) == expected(*want)


# --- G2: follow-up of a known finding -----------------------------------------------------------------------------

@pytest.mark.parametrize("text,want", REVIEW_G2)
def test_g2_follow_up_of_a_known_finding(text, want):
    assert labels(text) == expected(*want)


# --- G6: a comparison does not limit an unlocated finding ---------------------------------------------------------

@pytest.mark.parametrize("text,want", REVIEW_G6)
def test_g6_comparison(text, want):
    assert labels(text) == expected(*want)


def test_g6_under_a_side_heading():
    """The heading still limits the finding to its side; the comparison names the exact zone."""
    raw = layout("FINDINGS:\nRIGHT LUNG: Opacities, worse at the base.")
    assert labels(raw, header="") == expected((OPA, "POS", "RUZ* RMZ* RLZ"))


def test_g6_finding_that_only_the_backend_sees():
    hit = n1.assign_zone("Vascular engorgement, worse on the right.", [OED])[OED]
    assert hit.zones == {z.strip("*"): True for z in f"{R3} {L3}".split()} and hit.rule == "no_word"


# --- G7: a finding heading with only a "no change" word -----------------------------------------------------------

@pytest.mark.parametrize("block,want", [
    ("PNEUMOTHORAX: No change.", [(PTX, "UNC", f"{PR} {PL}")]),
    ("PNEUMOTHORAX: Stable.", [(PTX, "UNC", f"{PR} {PL}")]),
    ("PLEURAL EFFUSION: Unchanged.", [(EFF, "UNC", f"{ER} {EL}")]),
    ("PNEUMOTHORAX: No significant interval change.", [(PTX, "UNC", f"{PR} {PL}")]),
    ("CONSOLIDATION: Unchanged from the prior study.", [(CON, "UNC", f"{R3} {L3}")]),
    ("PLEURAL EFFUSION: Small, unchanged.", [(EFF, "POS", f"{ER} {EL}")]),
    ("PLEURAL EFFUSION: Unchanged small effusion.", [(EFF, "POS", f"{ER} {EL}")]),
    ("PLEURAL EFFUSION: Unchanged on the right.", [(EFF, "POS", ER)]),
    ("PNEUMOTHORAX: None.", [(PTX, "NEG", f"{PR} {PL}")]),
    ("LUNGS: Unchanged.", []),
    ("HEART: Unchanged.", [(HEART, "UNC", "CS")]),
    ("The effusion is unchanged.", [(EFF, "POS", f"{ER} {EL}")]),
    ("Stable right effusion.", [(EFF, "POS", ER)]),
])
def test_g7_heading_with_only_no_change(block, want):
    assert labels(layout("FINDINGS:\n" + block), header="") == expected(*want)
