"""Random invented reports and sentences with known labels. The expected labels come from the parts that the generator
in tests/synthetic_n1.py drew, never from the reader.

Fixed seeds keep the suite stable. Try new variations with, for example:
  PowerShell: $env:N1_TEST_SEEDS = "7 8 9"; python -m pytest tests/unit/test_reports_n1_generated.py
"""

import os
import random
from dataclasses import replace

import pytest
import yaml

import cxr.shared.reports_n1 as n1
from tests.synthetic_n1 import LAYOUTS, TWO_STATEMENTS, layout, mirrored, random_reports, two_statements
from tests.unit.test_reports_n1_review import _SETTINGS, MIRROR, SYN, ZONES, rows

FIXED = [2101, 2102, 2103]
EXTRA = [int(s) for s in os.environ.get("N1_TEST_SEEDS", "").replace(",", " ").split()]
SEEDS = list(dict.fromkeys(FIXED + EXTRA))
N_REPORTS, N_PER_PATTERN = 150, 10


@pytest.fixture(autouse=True)
def _patterns():
    if n1._state is None or n1._state.settings != _SETTINGS:      # setting it up takes longer than most tests here
        n1.configure(SYN)
    yield


def show(labels):
    return " ".join(f"{f}/{z}={state}{'*' * inferred}" for (f, z), (state, inferred) in sorted(labels.items()))


def check(seed, cases):
    """``cases``: (text to show, raw report, expected labels). Fails with the seed and every wrong text."""
    bad = []
    for text, raw, want in cases:
        got = rows(raw)
        if got != want:
            wrong = {k: v for k, v in got.items() if want.get(k) != v}
            missed = {k: v for k, v in want.items() if got.get(k) != v}
            false_neg = [k for k, v in wrong.items() if v[0] == "NEG" and want.get(k, ("UNM",))[0] != "NEG"]
            alarm = "  STOP, a finding became NEG" if false_neg else ""
            bad.append(f"seed {seed}: {text!r}{alarm}\n    reader:   {show(wrong)}\n    expected: {show(missed)}")
    assert not bad, f"seed {seed}: {len(bad)} of {len(cases)} wrong\n" + "\n".join(bad[:10])


def swapped(labels):
    return {(f, MIRROR[z[0]] + z[1:]): v for (f, z), v in labels.items()}


def one_side_only(text):
    return "lingul" in text.lower()


def as_report(sentence):
    return f"FINDINGS: {sentence}"


@pytest.fixture(params=SEEDS, ids=lambda s: f"seed{s}")
def seed(request):
    return request.param


# --- random reports ---------------------------------------------------------------------------------------------

def test_reports(seed):
    check(seed, [(r.raw(), r.raw(), r.labels) for r in random_reports(seed, N_REPORTS)])


def test_reports_mirrored(seed):
    texts = [(mirrored(r.raw()), r.labels) for r in random_reports(seed, N_REPORTS) if not one_side_only(r.raw())]
    assert len(texts) > N_REPORTS / 2
    check(seed, [(t, t, swapped(want)) for t, want in texts])


def _shuffled(rng, r):
    return replace(r, findings=tuple(rng.sample(r.findings, len(r.findings))),
                   impression=tuple(rng.sample(r.impression, len(r.impression))))


CHANGES = {
    "order": _shuffled,
    "repetition": lambda rng, r: replace(r, findings=r.findings * 2, impression=r.impression * 2),
    "capitals": lambda rng, r: replace(r, capitals=not r.capitals),
    "line_wraps": lambda rng, r: replace(r, width=rng.randint(25, 100)),
    "line_ends": lambda rng, r: replace(r, windows=not r.windows),
}


@pytest.mark.parametrize("change", CHANGES)
def test_reports_written_differently(seed, change):
    rng = random.Random(f"{change} {seed}")
    changed = [CHANGES[change](rng, r) for r in random_reports(seed, N_REPORTS)]
    check(seed, [(r.raw(), r.raw(), r.labels) for r in changed])


# --- sentences with two statements ------------------------------------------------------------------------------

def test_two_statements(seed):
    check(seed, [(t, as_report(t), want) for _, t, want in two_statements(seed, N_PER_PATTERN)])


def test_two_statements_mirrored(seed):
    cases = [(mirrored(t), want) for _, t, want in two_statements(seed, N_PER_PATTERN) if not one_side_only(t)]
    check(seed, [(t, as_report(t), swapped(want)) for t, want in cases])


@pytest.mark.parametrize("form", ["repetition", "capitals", "line_wraps", "neighbours"])
def test_two_statements_written_differently(seed, form):
    rng = random.Random(f"{form} {seed}")
    write = {"repetition": lambda t: as_report(f"{t} {t}"),
             "capitals": lambda t: as_report(t).upper(),
             "line_wraps": lambda t: layout(as_report(t), width=rng.randint(20, 45)),
             "neighbours": lambda t: as_report(f"No acute fracture. {t} The lungs are well expanded.")}[form]
    check(seed, [(t, write(t), want) for _, t, want in two_statements(seed, N_PER_PATTERN)])


# --- the generator itself ---------------------------------------------------------------------------------------

def test_generator_covers_what_it_should(seed):
    reports = random_reports(seed, N_REPORTS)
    assert reports == random_reports(seed, N_REPORTS) != random_reports(seed + 1, N_REPORTS)
    assert {r.layout for r in reports} == set(LAYOUTS)
    assert {r.windows for r in reports} == {r.capitals for r in reports} == {True, False}
    present = {len({f for (f, _), (state, _) in r.labels.items() if state != "NEG" and f in n1.findings()[:7]})
               for r in reports}
    assert present == {0, 1, 2, 3}
    assert {state for r in reports for state, _ in r.labels.values()} == {"POS", "NEG", "UNC"}
    sentences = two_statements(seed, N_PER_PATTERN)
    assert len({p for p, *_ in sentences}) == len(TWO_STATEMENTS) >= 10
    assert len({t for _, t, _ in sentences}) > 0.9 * len(sentences)


def test_indication_is_what_would_be_wrong_if_it_counted():
    """The INDICATION names findings that the report leaves out. Read as FINDINGS, it gives labels."""
    reports = random_reports(FIXED[0], N_REPORTS)
    assert all(rows(f"FINDINGS: {r.indication}") for r in reports)
    assert sum(not rows(f"FINDINGS: {r.indication}").keys() <= r.labels.keys() for r in reports) == len(reports)


def test_a_missing_word_is_found(tmp_path):
    """Proof that these tests can fail: without "infiltrate" in a copy of the word list, the same check fails."""
    words = yaml.safe_load(ZONES.read_text(encoding="utf-8"))
    words["finding_terms"]["lung_opacity"].remove("infiltrate")
    (tmp_path / "zones.yaml").write_text(yaml.safe_dump(words), encoding="utf-8")
    run = yaml.safe_load(SYN.read_text(encoding="utf-8"))
    run["settings"]["zones_file"] = str(tmp_path / "zones.yaml")
    (tmp_path / "n1.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")
    n1.configure(tmp_path / "n1.yaml")
    for test in (test_reports, test_two_statements):
        with pytest.raises(AssertionError, match=rf"seed {FIXED[0]}: \d+ of \d+ wrong") as e:
            test(FIXED[0])
        assert "infiltrate" in str(e.value).lower()
