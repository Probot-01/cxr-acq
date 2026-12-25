"""Corrections after the third review of the reader (H1, H2, H3), on invented text."""

import pytest

import cxr.shared.reports_n1 as n1
from tests.synthetic_n1 import (
    ATE,
    CON,
    EFF,
    ER,
    L3,
    LINKS,
    R3,
    REVIEW_H1,
    REVIEW_H2,
    REVIEW_H3,
    linked_findings,
    mirrored,
    new_side_statements,
)
from tests.unit.test_reports_n1_review import (
    CLEAR,
    FRACTURE,
    HEART,
    HEARTS,
    MIRROR,
    SYN,
    expected,
    labels,
    rows,
)

NEW = [t for t, _ in REVIEW_H1 + REVIEW_H2 + REVIEW_H3] + [t for t, *_ in linked_findings()] \
    + [t for t, _ in new_side_statements()]


@pytest.fixture(autouse=True)
def _patterns():
    n1.configure(SYN)


@pytest.mark.parametrize("text,want", REVIEW_H1)
def test_h1_comparison_with_a_verb(text, want):
    assert labels(text) == expected(*want)


def test_h1_the_words_come_from_the_config():
    lex = n1._get().lex.wording
    assert set(lex.widespread) == {"diffuse", "widespread", "multifocal"}
    assert lex.compared_always == ["pulmonary_oedema"] and lex.compared_never == ["pneumothorax", "nodule_mass"]


@pytest.mark.parametrize("text,want", REVIEW_H2)
def test_h2_location_directly_behind_a_finding(text, want):
    assert labels(text) == expected(*want)


def test_h2_grid():
    """Finding 1 has exactly its own zones and is POS; finding 2 has the side of finding 1 and is inferred."""
    grid = linked_findings()
    assert len(grid) == 3 * 25 * 5 and len(LINKS) == 25
    first, second = [], []
    for text, one, zones, two in grid:
        got = labels(text)
        if {k: v for k, v in got.items() if k.startswith(one)} != expected((one, "POS", zones)):
            first.append((text, got))
        side = set((R3 if zones[0] == "R" else L3).split())
        if [v for k, v in got.items() if k.startswith(two)] != [side]:
            second.append((text, got))
    assert not first, f"finding 1: {len(first)} of {len(grid)}: {first[:20]}"
    assert not second, f"finding 2: {len(second)} of {len(grid)}: {second[:20]}"


def test_h2_new_side_behind_a_comma():
    bad = []
    for text, _ in new_side_statements():
        got = labels(text)
        if got.get(f"{EFF} POS") != set(ER.split()) or [v for k, v in got.items() if k.startswith(ATE)] != [{"LLZ"}]:
            bad.append((text, got))
    assert not bad, f"{len(bad)} of {len(LINKS) - 2}: {bad}"


@pytest.mark.parametrize("text,want", REVIEW_H3)
def test_h3_evaluation_of_a_known_finding(text, want):
    assert labels(text) == expected(*want)


def test_h2_location_in_front_of_the_second_finding_stays_there():
    """Nothing stands between the place and finding 2: the place describes finding 2, as before."""
    assert labels("Opacity with right lower lobe consolidation.")[f"{CON} POS"] == {"RLZ"}


def test_new_sentences_mirror():
    """Swapping left and right in the text swaps the zones in the result (F8 on the sentences of this review)."""
    bad = [t for t in NEW if rows(f"FINDINGS: {mirrored(t)}") != {
        (f, MIRROR[zone[0]] + zone[1:]): v for (f, zone), v in rows(f"FINDINGS: {t}").items()}]
    assert not bad, f"{len(bad)} of {len(NEW)}: {bad[:20]}"


@pytest.mark.parametrize("extra", [CLEAR, FRACTURE, *HEARTS])
def test_new_sentences_with_added_text(extra):
    """An unrelated sentence behind it, or the same words behind a comma, changes nothing else (F8)."""
    bad = []
    for t in NEW:
        want = {k: v for k, v in rows(f"FINDINGS: {t}").items() if k[0] != HEART}
        for more in (f"{t} {extra}.", f"{t[:-1]}, {extra[0].lower()}{extra[1:]}."):
            if {k: v for k, v in rows(f"FINDINGS: {more}").items() if k[0] != HEART} != want:
                bad.append(more)
    assert not bad, f"{len(bad)} of {2 * len(NEW)}: {bad[:20]}"
