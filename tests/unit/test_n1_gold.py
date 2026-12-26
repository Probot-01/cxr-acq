"""Reading the gold sets for T1.B2: mapping, ids, gold states per study and per zone. Invented rows only."""

import os
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

import cxr.shared.n1_gold as g
import cxr.shared.reports_n1 as n1
from cxr.shared.contracts import get_contract
from cxr.shared.io import read_table
from tests.synthetic_n1 import ALLOWED, ATE, CON, EFF, HEART, NOD, OED, OPA, PTX
from tests.synthetic_n1_gold import (
    REAL_CONFIG,
    REAL_MAP,
    SYNTHETIC_CONFIG,
    build_gold_world,
    imagenome_row,
    invented_map,
    lunguage_row,
    write_map,
    write_rows,
)

ROOT = Path(__file__).resolve().parents[2]
ZONES = yaml.safe_load((ROOT / "configs/shared/zones.yaml").read_text(encoding="ascii"))
PAIRS = ZONES["valid_pairs"]
FINDINGS = list(PAIRS)
FIXED = [3101, 3102, 3103]
SEEDS = list(dict.fromkeys(FIXED + [int(s) for s in os.environ.get("N1_TEST_SEEDS", "").replace(",", " ").split()]))
TEXT = "INVENTED"


@pytest.fixture
def lunguage(tmp_path):
    """lunguage(rows, change=...) reads invented rows; ``change`` may edit the mapping."""
    def _read(*rows, change=None):
        m = invented_map(tmp_path)
        if change:
            change(m["lunguage"])
        write_rows(tmp_path / "Lunguage.csv", rows)
        return g.read_gold("lunguage", g.load_map(write_map(m, tmp_path / "map.yaml")), "syn")
    return _read


@pytest.fixture
def imagenome(tmp_path):
    def _read(*rows, sentences=None, section_from="column", change=None):
        m = invented_map(tmp_path, section_from)
        if change:
            change(m["imagenome"])
        write_rows(tmp_path / "attributes.txt", rows, sep="\t", drop=() if section_from == "column" else ["section"])
        if sentences is not None:
            write_rows(tmp_path / "sentences.txt", sentences, sep="\t")
        return g.read_gold("imagenome", g.load_map(write_map(m, tmp_path / "map.yaml")), "syn")
    return _read


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """world(seed) builds each invented world once. Tests must not change its files."""
    made = {}

    def _world(seed, section_from="sentences_file"):
        key = (seed, section_from)
        if key not in made:
            made[key] = build_gold_world(tmp_path_factory.mktemp("world"), seed, section_from=section_from)
        return made[key]
    return _world


def states(gold, together=()):
    """{(study, finding): state} without UNM."""
    t = g.study_states(gold, FINDINGS, together)
    return {(s[-1], f): x for s, f, x in zip(t["study_id"], t["finding"], t["state"], strict=True) if x != "UNM"}


# --- 1.1 mapping and run configs ---------------------------------------------------------------------------------

def test_every_entry_of_the_mapping_has_a_comment():
    checked = 0
    for line in REAL_MAP.read_text(encoding="ascii").splitlines():
        if re.match(r"\s*[\w\"/ ]+:(\s|$)", line) and not re.match(r"\s*[\w\"]+:\s*$", line):
            assert "#" in line, line
            checked += 1
    assert checked > 60


def test_the_real_mapping_is_marked_and_loads():
    m = g.load_map(REAL_MAP)
    assert m.status == "NOT VERIFIED"
    assert m.imagenome.file.endswith("gold_attributes_relations_500pts_500studies1st.txt")
    assert (m.imagenome.documented.studies, m.lunguage.documented.studies) == (500, 1473)
    assert m.imagenome.columns.finding is None                # not documented, so not guessed
    assert m.lunguage.columns.state == "dx_status"


def test_mapping_names_only_findings_and_zones_of_c06():
    cols = {c.name: c.allowed for c in get_contract("labels_n1").columns}
    m = g.load_map(REAL_MAP)
    for spec in (m.imagenome, m.lunguage):
        assert set(spec.findings) == set(cols["finding"])
        assert set(spec.places) - {"right", "left", "both", "unknown"} == set(cols["zone"])
        assert all(spec.findings.values())


def test_exact_zones_of_imagenome_equal_zones_yaml():
    spec = g.load_map(REAL_MAP).imagenome
    exact = {name: z for z, names in spec.places.items() if len(z) in (2, 3) for name in names}
    assert exact == ZONES["imagenome_regions"]


def test_state_order_equals_n1():
    assert g.STATE_ORDER == n1.STATE_ORDER


@pytest.mark.parametrize("change", [
    lambda m: m.update(extra=1),
    lambda m: m["lunguage"]["columns"].update(extra="x"),
    lambda m: m["lunguage"]["findings"].update(rib_fracture=["fracture"]),
    lambda m: m["lunguage"]["places"].update(XYZ=["somewhere"]),
    lambda m: m["lunguage"]["other_findings"].append("Pneumothorax"),       # both a finding and not one
    lambda m: m["lunguage"]["places"]["unknown"].append("right upper lobe"),  # both a zone and unknown
    lambda m: m["lunguage"]["places"]["right"].append("left"),
    lambda m: m["lunguage"]["states"]["NEG"].append("positive"),
    lambda m: m["lunguage"]["sections"]["use"].append("history"),
])
def test_a_contradicting_mapping_is_refused(tmp_path, change):
    m = invented_map(tmp_path)
    change(m)
    with pytest.raises(ValidationError):
        g.load_map(write_map(m, tmp_path / "map.yaml"))


@pytest.mark.parametrize("gold,role,column", [("lunguage", "finding", "sent"), ("lunguage", "place", "Report"),
                                              ("lunguage", "change", "section_report"),
                                              ("imagenome", "finding", "sentence")])
def test_report_text_columns_are_refused(tmp_path, gold, role, column):
    m = invented_map(tmp_path)
    m[gold]["columns"][role] = column
    with pytest.raises(ValidationError, match="report text"):
        g.load_map(write_map(m, tmp_path / "map.yaml"))


def test_text_columns_cannot_be_taken_off_the_list(tmp_path):
    m = invented_map(tmp_path)
    m["text_columns"].remove("sent")
    with pytest.raises(ValidationError, match="text_columns"):
        g.load_map(write_map(m, tmp_path / "map.yaml"))


def test_run_configs_hold_the_rules_of_the_decision():
    real, syn = (yaml.safe_load(p.read_text(encoding="ascii")) for p in (REAL_CONFIG, SYNTHETIC_CONFIG))
    assert real["rules"] == syn["rules"] == {
        "bar": 0.80, "gate": 0.70, "min_gold": 30, "n_boot": 2000, "ci": 0.95, "list_size": 50, "list_per_set": 25,
        "imagenome_unc_is_pos": True, "opacity_with": [CON, ATE, OED]}
    assert (real["mode"], real["include_test"], real["rules_signed"], real["round"]) == ("check", False, False, 1)
    assert real["settings"]["backend"] == syn["settings"]["backend"] == "patterns"
    assert (real["run_type"], syn["run_type"]) == ("real", "synthetic")


# --- 1.2 ids -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw,kind,want", [
    ("00000012", "subject", "mimic:00000012"), ("p00000012", "subject", "mimic:00000012"),
    (" P00000012 ", "subject", "mimic:00000012"), ("00000012.0", "subject", "mimic:00000012"),
    ("s00000034", "study", "mimic:00000034"), ("00000034", "study", "mimic:00000034"),
    ("S00000034.0", "study", "mimic:00000034")])
def test_repo_id(raw, kind, want):
    assert g.repo_id(raw, kind, "mimic") == want


@pytest.mark.parametrize("raw,kind", [("0000001", "study"), ("000000123", "study"), ("0000a012", "subject"),
                                      ("", "subject"), ("mimic:00000012", "subject"), ("s00000012", "subject"),
                                      ("p00000012", "study"), ("ps00000012", "study"), ("sp00000012", "study")])
def test_wrong_ids_raise_without_showing_the_id(raw, kind):
    with pytest.raises(ValueError) as e:
        g.repo_id(raw, kind, "mimic")
    assert not raw or raw not in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__


def test_repo_id_knows_two_kinds():
    with pytest.raises(ValueError):
        g.repo_id("00000012", "image", "mimic")


# --- 1.3 invented gold data --------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_world_is_linked(world, seed):
    w = world(seed)
    split, studies = read_table("split", w.split), read_table("studies", w.studies, split_df=None)
    lung = pd.read_csv(w.folder / "Lunguage.csv", dtype=str, keep_default_na=False)
    ima = pd.read_csv(w.folder / "attributes.txt", sep="\t", dtype=str)
    sent = pd.read_csv(w.folder / "sentences.txt", sep="\t", dtype=str)
    gold = {"syn:" + s.lstrip("p") for s in (*lung["subject_id"], *ima["patient_id"])}
    flagged = split[(split["split"] == "test") & split["held_out_benchmark"]]
    assert gold == set(flagged["subject_id"])
    assert lung.groupby("subject_id")["study_id"].nunique().agg(["min", "max"]).tolist() == [1, 5]
    only_there = {"syn:" + s for s in set(sent["study_id"]) - set(ima["study_id"])}
    assert only_there == set(w.second_studies) and len(only_there) == 40
    assert set(w.out_of_reach.values()) == {"not in C02", "no report path", "report file missing"}
    assert len(set(w.texts) - set(studies["study_id"])) == 1
    states_seen = {(k[0], v[0]) for k, v in w.truth.items()}
    assert states_seen == {("lunguage", s) for s in g.STATE_ORDER} | {("imagenome", s) for s in ("UNM", "NEG", "POS")}
    assert {v[1] for v in w.truth.values()} == {"", "resolved", "opacity"}


def test_same_seed_same_files(tmp_path):
    a, b = (build_gold_world(tmp_path / x, 5) for x in "ab")
    for name in ("Lunguage.csv", "attributes.txt", "sentences.txt"):
        assert (a.folder / name).read_bytes() == (b.folder / name).read_bytes()
    assert a.truth == b.truth


@pytest.mark.parametrize("section_from", ["column", "sentences_file"])
@pytest.mark.parametrize("seed", SEEDS)
def test_gold_states_equal_the_chosen_parts(world, seed, section_from):
    w = world(seed, section_from)
    m = g.load_map(w.map)
    for name in ("lunguage", "imagenome"):
        t = g.study_states(g.read_gold(name, m, "syn"), FINDINGS, [CON, ATE, OED])
        got = {(name, r.study_id, r.finding): (r.state, r.aside, r.marked) for r in t.itertuples()}
        assert got == {k: v for k, v in w.truth.items() if k[0] == name}


def test_one_wrong_entry_in_the_mapping_is_found(tmp_path, world):
    """One name moved to another finding changes the states, so the comparison above would fail."""
    w = world(FIXED[0])
    m = yaml.safe_load(w.map.read_text(encoding="ascii"))
    m["lunguage"]["findings"][NOD].remove("nodule")
    m["lunguage"]["findings"][CON].append("nodule")
    t = g.study_states(g.read_gold("lunguage", g.load_map(write_map(m, tmp_path / "wrong.yaml")), "syn"), FINDINGS)
    got = {("lunguage", r.study_id, r.finding): r.state for r in t.itertuples()}
    assert got != {k: v[0] for k, v in w.truth.items() if k[0] == "lunguage"}


# --- 1.4 reading a gold file -------------------------------------------------------------------------------------

def test_other_column_names_need_only_the_mapping(tmp_path):
    m = invented_map(tmp_path)
    m["lunguage"]["columns"]["finding"] = "another_name"
    row = lunguage_row("00000011")
    row["another_name"] = row.pop("normed_ent")
    write_rows(tmp_path / "Lunguage.csv", [row])
    gold = g.read_gold("lunguage", g.load_map(write_map(m, tmp_path / "map.yaml")), "syn")
    assert states(gold) == {("1", EFF): "POS"}


def test_a_missing_column_stops_and_names_the_role(tmp_path):
    m = invented_map(tmp_path)
    write_rows(tmp_path / "Lunguage.csv", [lunguage_row("00000011")], drop=["normed_ent", "dx_status"])
    with pytest.raises(g.GoldError, match="finding, state") as e:
        g.read_gold("lunguage", g.load_map(write_map(m, tmp_path / "map.yaml")), "syn")
    assert "subject_id" not in str(e.value)                    # the names found go to the local file, not the message
    assert set(e.value.details["kind"]) == {"column in the file"} and "subject_id" in set(e.value.details["name"])


def test_an_empty_column_name_stops(imagenome):
    with pytest.raises(g.GoldError, match="not filled in.*finding") as e:
        imagenome(imagenome_row("00000011"), change=lambda s: s["columns"].update(finding=None))
    assert "label_name" in set(e.value.details["name"])


def test_the_real_mapping_stops_until_the_columns_are_filled_in(tmp_path):
    m = yaml.safe_load(REAL_MAP.read_text(encoding="ascii"))
    m["imagenome"]["file"] = str(write_rows(tmp_path / "a.txt", [imagenome_row("00000011")], sep="\t"))
    with pytest.raises(g.GoldError, match="not filled in"):
        g.read_gold("imagenome", g.load_map(write_map(m, tmp_path / "map.yaml")), "syn")


def test_absent_is_only_for_sections(tmp_path):
    m = invented_map(tmp_path)
    m["imagenome"]["columns"]["place"] = "absent"
    with pytest.raises(ValidationError, match="absent"):
        g.load_map(write_map(m, tmp_path / "map.yaml"))


@pytest.mark.parametrize("values", [{"dx_status": "maybe"}, {"dx_certainty": "perhaps"}, {"dx_status": ""}])
def test_an_unknown_state_stops_without_showing_it(lunguage, values):
    with pytest.raises(g.GoldError, match="1 entr") as e:
        lunguage(lunguage_row("00000011", **values), lunguage_row("00000012"))
    assert "maybe" not in str(e.value) and "perhaps" not in str(e.value)
    assert set(e.value.details["name"]) == {next(iter(values.values()))}


def test_an_unknown_state_of_another_finding_is_no_error(lunguage):
    gold = lunguage(lunguage_row("00000011", normed_ent="invented tube", dx_status="", dx_certainty=""))
    assert states(gold) == {} and len(gold.studies) == 1


def test_unknown_names_are_counted_and_listed(lunguage):
    gold = lunguage(lunguage_row("00000011", normed_ent="invented thing"),
                    lunguage_row("00000011", section="invented part"),
                    lunguage_row("00000012", location="invented place"), lunguage_row("00000012"),
                    lunguage_row("00000013", normed_ent="invented thing", location="not counted"))
    missed = {(r.kind, r.name): r.n for r in gold.missed.itertuples()}
    assert missed == {("finding", "invented thing"): 2, ("section", "invented part"): 1, ("place", "invented place"): 1}
    c = gold.counts
    assert (c["rows"], c["entries in an unknown section"], c["entries with an unknown finding name"],
            c["entries with an unknown place"], c["entries of the 8 findings"]) == (5, 1, 2, 1, 2)


def test_known_other_findings_are_counted_but_not_missed(imagenome):
    gold = imagenome(imagenome_row("00000011", label_name="pneumonia"), imagenome_row("00000011"))
    assert gold.counts["entries of other findings"] == 1 and gold.missed.empty


def test_every_row_is_accounted_for(world):
    w = world(FIXED[1])
    for name in ("lunguage", "imagenome"):
        c = g.read_gold(name, g.load_map(w.map), "syn").counts
        assert c["rows"] == sum(c[k] for k in ("entries left out by section", "entries in an unknown section",
                                               "entries with an unknown finding name", "entries of other findings",
                                               "rows of the 8 findings"))


def test_only_the_columns_of_the_mapping_are_loaded(world, monkeypatch):
    w = world(FIXED[0])
    loaded, real = [], pd.read_csv

    def spy(*a, **k):
        t = real(*a, **k)
        loaded.append(t)
        return t

    monkeypatch.setattr(g.pd, "read_csv", spy)
    for name in ("lunguage", "imagenome"):
        gold = g.read_gold(name, g.load_map(w.map), "syn")
        assert not gold.entries.astype(str).apply(lambda c: c.str.contains(TEXT)).any().any()
    with_rows = [t for t in loaded if len(t)]
    assert len(with_rows) == 3                                  # Lunguage, the attributes file, the sentences file
    for t in with_rows:
        assert not {"sent", "report", "section_report", "sentence"} & set(t.columns)
    assert {"study_id", "row_id", "section"} in [set(t.columns) for t in with_rows]


def test_a_header_only_look_shows_no_row(tmp_path):
    """A file without a header: the first data row must not reach the error text."""
    m = invented_map(tmp_path)
    (tmp_path / "Lunguage.csv").write_text("p00000001,s00000011,INVENTED SENTENCE TEXT\n")
    with pytest.raises(g.GoldError) as e:
        g.read_gold("lunguage", g.load_map(write_map(m, tmp_path / "map.yaml")), "syn")
    assert TEXT not in str(e.value) and "00000011" not in str(e.value)


def test_wrong_ids_stop_with_a_count(lunguage):
    with pytest.raises(g.GoldError, match="1 different study id") as e:
        lunguage(lunguage_row("123"), lunguage_row("123"), lunguage_row("00000011"))
    assert "123" not in str(e.value)


def test_a_study_with_two_patients_stops(lunguage):
    with pytest.raises(g.GoldError, match="1 stud") as e:
        lunguage(lunguage_row("00000011", "00000001"), lunguage_row("00000011", "00000002"))
    assert "00000011" not in str(e.value)


# --- sections (R4) and annotated studies (R5) ----------------------------------------------------------------------

def test_history_rows_do_not_count(lunguage):
    gold = lunguage(lunguage_row("00000011", section="history"), lunguage_row("00000011", section="Impression",
                                                                              normed_ent="Pneumothorax"))
    assert states(gold) == {("1", PTX): "POS"} and gold.counts["entries left out by section"] == 1


def test_a_study_with_only_history_rows_is_annotated(lunguage):
    gold = lunguage(lunguage_row("00000011", section="history"))
    assert len(gold.studies) == 1 and states(gold) == {}


def _sentences(*keys):
    return [{"study_id": s, "row_id": r, "section": sec, "sentence": "INVENTED SENTENCE TEXT"} for s, r, sec in keys]


def test_sections_from_the_sentences_file(imagenome):
    gold = imagenome(imagenome_row("00000011", row_id="1"),
                     imagenome_row("00000011", row_id="2.0", label_name="pneumothorax"),
                     section_from="sentences_file",
                     sentences=_sentences(("00000011", "1", "history"), ("00000011", "2", "finalreport"),
                                          ("00000099", "1", "finalreport")))
    assert states(gold) == {("1", PTX): "POS"}
    assert list(gold.studies["study_id"]) == ["syn:00000011"]  # 99 is a second study: never added


@pytest.mark.parametrize("keys", [
    [("00000011", "1", "finalreport")],                                                          # row 2 has no sentence
    [("00000011", "1", "finalreport"), ("00000011", "2", "history"), ("00000011", "2", "finalreport")],     # two
    [("00000011", "1", "finalreport"), ("00000099", "2", "finalreport")]])                       # of another study
def test_an_entry_must_match_exactly_one_sentence(imagenome, keys):
    with pytest.raises(g.GoldError, match="1 of 2 entries"):
        imagenome(imagenome_row("00000011", row_id="1"), imagenome_row("00000011", row_id="2"),
                  section_from="sentences_file", sentences=_sentences(*keys))


def test_the_sentences_file_is_not_opened_without_need(imagenome, tmp_path):
    assert states(imagenome(imagenome_row("00000011"))) == {("1", EFF): "POS"}
    assert not (tmp_path / "sentences.txt").exists()


def test_absent_sections_use_every_entry_and_say_so(imagenome):
    gold = imagenome(imagenome_row("00000011"), section_from="absent")
    assert states(gold) == {("1", EFF): "POS"} and gold.sections_known is False
    assert imagenome(imagenome_row("00000011")).sections_known is True


# --- 1.5 states at study level -----------------------------------------------------------------------------------

@pytest.mark.parametrize("status,certainty,want", [("positive", "definitive", "POS"), ("Negative", "Definitive", "NEG"),
                                                   ("positive", "tentative", "UNC"), ("negative", "tentative", "UNC")])
def test_lunguage_states(lunguage, status, certainty, want):
    assert states(lunguage(lunguage_row("00000011", dx_status=status, dx_certainty=certainty))) == {("1", EFF): want}


def test_imagenome_states(imagenome):
    gold = imagenome(imagenome_row("00000011"), imagenome_row("00000012", context="no"))
    assert states(gold) == {("1", EFF): "POS", ("2", EFF): "NEG"}


def test_one_name_can_mean_two_findings(imagenome):
    assert states(imagenome(imagenome_row("00000011", label_name="hydropneumothorax"))) == {
        ("1", EFF): "POS", ("1", PTX): "POS"}


@pytest.mark.parametrize("rows,want", [
    ([("negative", "definitive"), ("positive", "tentative")], "UNC"),
    ([("positive", "tentative"), ("positive", "definitive"), ("negative", "definitive")], "POS"),
    ([("negative", "definitive"), ("negative", "definitive")], "NEG")])
def test_the_strongest_entry_counts(lunguage, rows, want):
    gold = lunguage(*(lunguage_row("00000011", dx_status=s, dx_certainty=c) for s, c in rows))
    assert states(gold) == {("1", EFF): want}


def test_unmentioned_findings_are_unm_never_neg(lunguage):
    gold = lunguage(lunguage_row("00000011", normed_ent="invented tube", dx_status=""))
    t = g.study_states(gold, FINDINGS)
    assert len(t) == 8 and set(t["state"]) == {"UNM"} and set(t["aside"]) == {""} and not t["marked"].any()


def aside(gold, together=()):
    t = g.study_states(gold, FINDINGS, together)
    return {(s[-1], f): a for s, f, a in zip(t["study_id"], t["finding"], t["aside"], strict=True) if a}


def test_resolved_is_set_aside_only_without_another_positive_entry(lunguage):
    gone = {"improved": "Resolved"}
    gold = lunguage(lunguage_row("00000011", **gone),
                    lunguage_row("00000012", **gone), lunguage_row("00000012"),
                    lunguage_row("00000013", **gone), lunguage_row("00000013", dx_status="negative"),
                    lunguage_row("00000014", improved="decreased"),
                    lunguage_row("00000015", improved="partially resolved"),
                    lunguage_row("00000016", dx_status="negative", **gone))
    assert aside(gold) == {("1", EFF): "resolved", ("3", EFF): "resolved"}
    assert states(gold)[("1", EFF)] == "POS"                   # the state itself is never changed
    assert {(r.kind, r.name): r.n for r in gold.missed.itertuples()} == {("change", "decreased"): 1,
                                                                         ("change", "partially resolved"): 1}


@pytest.mark.parametrize("other", [CON, ATE, OED])
def test_lung_opacity_is_set_aside_with_a_listed_finding(imagenome, other):
    label = {CON: "consolidation", ATE: "atelectasis", OED: "pulmonary edema/hazy opacity"}[other]
    gold = imagenome(imagenome_row("00000011", label_name="lung opacity"), imagenome_row("00000011", label_name=label),
                     imagenome_row("00000012", label_name="lung opacity"),
                     imagenome_row("00000013", label_name="lung opacity"),
                     imagenome_row("00000013", label_name=label, context="no"),
                     imagenome_row("00000014", label_name="lung opacity", context="no"),
                     imagenome_row("00000014", label_name=label),
                     imagenome_row("00000015", label_name="lung opacity"), imagenome_row("00000015"))
    assert aside(gold, [CON, ATE, OED]) == {("1", OPA): "opacity"}
    assert aside(gold) == {}


def test_marked_entries_keep_their_state(lunguage):
    gold = lunguage(lunguage_row("00000011", past_hx="invented"), lunguage_row("00000012", other_source="null"),
                    lunguage_row("00000013", assessment_limitations="invented", dx_status="negative"))
    t = g.study_states(gold, FINDINGS).query("finding == @EFF")
    assert t["marked"].tolist() == [True, False, True] and t["state"].tolist() == ["POS", "POS", "NEG"]
    assert (gold.counts["entries marked past_hx"], gold.counts["entries marked other_source"]) == (1, 0)


# --- 1.6 states at zone level ------------------------------------------------------------------------------------

def zones(gold, finding=EFF):
    """"RLZ POS, RCP -" with "-" for a zone that is not scored."""
    t = g.zone_states(gold, PAIRS).query("finding == @finding")
    assert (t["state"].isna() == ~t["scored"]).all()
    return " ".join(f"{z}:{s if ok else '-'}" for z, s, ok in zip(t["zone"], t["state"], t["scored"], strict=True))


def rows(*entries, **more):
    """("yes", "right lung") -> rows of one study."""
    return [imagenome_row("00000011", context=c, bbox=p, **more) for c, p in entries]


@pytest.mark.parametrize("entries,want", [
    ([("yes", "right costophrenic angle")], "RLZ:UNM RCP:POS LLZ:UNM LCP:UNM"),
    ([("yes", "right lung")], "RLZ:- RCP:- LLZ:UNM LCP:UNM"),
    ([("yes", "right lung"), ("no", "left lung")], "RLZ:- RCP:- LLZ:NEG LCP:NEG"),
    ([("yes", "right lung"), ("no", "")], "RLZ:- RCP:- LLZ:NEG LCP:NEG"),
    ([("no", "")], "RLZ:NEG RCP:NEG LLZ:NEG LCP:NEG"),
    ([("no", "invented place")], "RLZ:- RCP:- LLZ:- LCP:-"),
    ([("yes", "right lung"), ("yes", "right costophrenic angle")], "RLZ:- RCP:POS LLZ:UNM LCP:UNM"),
    # more than the seven examples of the plan
    ([("yes", "invented place")], "RLZ:- RCP:- LLZ:- LCP:-"),
    ([("no", "right hilar structures")], "RLZ:- RCP:- LLZ:- LCP:-"),          # known, but without a zone
    ([("no", "invented place"), ("no", "right lung")], "RLZ:NEG RCP:NEG LLZ:- LCP:-"),
    ([("no", "invented place"), ("yes", "left costophrenic angle")], "RLZ:- RCP:- LLZ:- LCP:POS"),
    ([("no", "right costophrenic angle"), ("yes", "right lung")], "RLZ:- RCP:- LLZ:UNM LCP:UNM"),
    ([("yes", "right upper lung zone")], "RLZ:UNM RCP:UNM LLZ:UNM LCP:UNM"),   # a zone that is not valid
    ([], "RLZ:UNM RCP:UNM LLZ:UNM LCP:UNM")])
def test_zone_rule(imagenome, entries, want):
    gold = imagenome(*rows(*entries), imagenome_row("00000011", label_name="pneumonia"))
    assert zones(gold) == want


@pytest.mark.parametrize("entries,want", [
    ([("tentative", "positive", "right"), ("definitive", "negative", "")], "RLZ:- RCP:- LLZ:NEG LCP:NEG"),
    ([("tentative", "positive", "right costophrenic angle"), ("definitive", "negative", "")],
     "RLZ:NEG RCP:UNC LLZ:NEG LCP:NEG"),
    ([("tentative", "positive", "right"), ("definitive", "positive", "right costophrenic angle")],
     "RLZ:- RCP:POS LLZ:UNM LCP:UNM"),
    ([("definitive", "positive", "right"), ("tentative", "positive", "right costophrenic angle")],
     "RLZ:- RCP:- LLZ:UNM LCP:UNM"),
    ([("tentative", "positive", "invented place")], "RLZ:- RCP:- LLZ:- LCP:-"),
    ([("definitive", "positive", "right lower lobe, invented place")], "RLZ:POS RCP:- LLZ:- LCP:-"),
    ([("definitive", "positive", "lung bases")], "RLZ:POS RCP:UNM LLZ:POS LCP:UNM")])
def test_zone_rule_with_uncertain_entries_and_lists_of_places(lunguage, entries, want):
    gold = lunguage(*(lunguage_row("00000011", dx_certainty=c, dx_status=s, location=p) for c, s, p in entries))
    assert zones(gold) == want


@pytest.mark.parametrize("place", ["", "cardiac silhouette", "left lung", "invented place", "left lower lung zone"])
def test_the_heart_has_one_zone(imagenome, place):
    gold = imagenome(imagenome_row("00000011", label_name="enlarged cardiac silhouette", bbox=place))
    assert zones(gold, HEART) == "CS:POS"


def test_zone_rows_and_counts(imagenome):
    gold = imagenome(*rows(("yes", "right upper lung zone"), ("yes", "left lung")))
    t = g.zone_states(gold, PAIRS)
    assert len(t) == sum(len(z) for z in PAIRS.values())
    assert g.invalid_zone_entries(gold, PAIRS) == {EFF: 1}


@pytest.mark.parametrize("seed", SEEDS)
def test_zone_states_never_contradict_the_study_state(world, seed):
    w = world(seed)
    order = {s: i for i, s in enumerate(g.STATE_ORDER)}
    for name in ("lunguage", "imagenome"):
        gold = g.read_gold(name, g.load_map(w.map), "syn")
        z, s = g.zone_states(gold, PAIRS), g.study_states(gold, FINDINGS)
        top = z[z["scored"]].assign(rank=lambda t: t["state"].map(order)).groupby(["study_id", "finding"])["rank"].max()
        of = s.set_index(["study_id", "finding"])["state"].map(order)
        assert (top <= of.loc[top.index]).all()
        unm = s[s["state"] == "UNM"]
        silent = z.merge(unm[["study_id", "finding"]], on=["study_id", "finding"])
        assert set(silent["state"]) == {"UNM"} and silent["scored"].all()    # never NEG, never left out


@pytest.mark.parametrize("seed", SEEDS)
def test_mirrored_places_give_mirrored_zones(tmp_path, seed):
    w = build_gold_world(tmp_path, seed)
    t = pd.read_csv(tmp_path / "attributes.txt", sep="\t", dtype=str, keep_default_na=False)
    swap = {"right": "left", "left": "right"}
    a = g.zone_states(g.read_gold("imagenome", g.load_map(w.map), "syn"), PAIRS)
    t["bbox"] = t["bbox"].str.replace(r"\b(right|left)\b", lambda m: swap[m.group()], regex=True)
    t.to_csv(tmp_path / "attributes.txt", sep="\t", index=False)
    b = g.zone_states(g.read_gold("imagenome", g.load_map(w.map), "syn"), PAIRS)
    side = str.maketrans("RL", "LR")
    keys = ["study_id", "finding", "zone"]
    b["zone"] = [z if z == "CS" else z[0].translate(side) + z[1:] for z in b["zone"]]
    a, b = (x.set_index(keys)["state"].fillna("-").sort_index() for x in (a, b))
    pd.testing.assert_series_equal(a, b)


# --- review of unit 1 (KVS, 2026-12-25): fixes 1 to 4 ------------------------------------------------------------

def test_a_resolved_finding_is_left_out_of_its_zones(lunguage):
    gold = lunguage(lunguage_row("00000021", normed_ent="pneumothorax", location="left apex", improved="resolved"),
                    lunguage_row("00000021", normed_ent="nodule", location="lingula"),
                    lunguage_row("00000022", normed_ent="pneumothorax", location="left apex", improved="resolved"),
                    lunguage_row("00000022", normed_ent="pneumothorax", location="right apex"))
    t = g.zone_states(gold, PAIRS).set_index(["study_id", "finding"])
    gone = t.loc[("syn:00000021", PTX)]
    assert set(gone["aside"]) == {"resolved"} and not gone["scored"].any() and gone["state"].isna().all()
    assert t.loc[("syn:00000021", NOD), "scored"].all()                       # the other finding of the study stays
    still = t.loc[("syn:00000022", PTX)].set_index("zone")
    assert set(still["aside"]) == {""} and still["scored"].all()              # a positive entry that is not resolved
    assert still.loc["RUZ", "state"] == "POS"


@pytest.mark.parametrize("other,name", [(CON, "consolidation"), (ATE, "lobar/segmental collapse"),
                                        (OED, "vascular congestion")])
def test_a_lung_opacity_set_aside_is_left_out_of_its_zones(imagenome, other, name):
    gold = imagenome(imagenome_row("00000023", label_name="airspace opacity", bbox="left mid lung zone"),
                     imagenome_row("00000023", label_name=name, bbox="left mid lung zone"),
                     imagenome_row("00000024", label_name="airspace opacity", bbox="left mid lung zone"))
    t = g.zone_states(gold, PAIRS, [CON, ATE, OED]).set_index(["study_id", "finding"])
    assert set(t.loc[("syn:00000023", OPA), "aside"]) == {"opacity"}
    assert not t.loc[("syn:00000023", OPA), "scored"].any()
    assert t.loc[("syn:00000023", other), "scored"].all() and t.loc[("syn:00000024", OPA), "scored"].all()


@pytest.mark.parametrize("seed", SEEDS)
def test_zones_and_studies_set_the_same_cases_aside(world, seed):
    w = world(seed)
    for name in ("lunguage", "imagenome"):
        gold = g.read_gold(name, g.load_map(w.map), "syn")
        z = g.zone_states(gold, PAIRS, [CON, ATE, OED])
        got = {(name, s, f) for s, f in z.loc[z["aside"] != "", ["study_id", "finding"]].itertuples(index=False)}
        assert got == {k for k, v in w.truth.items() if k[0] == name and v[1]}
        assert not z.loc[z["aside"] != "", "scored"].any()


@pytest.mark.parametrize("value,marked", [("0", False), ("False", False), (" NO ", False), ("", False), ("nan", False),
                                          ("1", True), ("true", True), ("yes", True), ("in 2019", True)])
@pytest.mark.parametrize("column", ["past_hx", "other_source", "assessment_limitations"])
def test_what_counts_as_a_mark(lunguage, column, value, marked):
    gold = lunguage(lunguage_row("00000025", normed_ent="mass", **{column: value}))
    assert bool(gold.entries["marked"].iloc[0]) is marked
    assert gold.counts[f"entries marked {column}"] == int(marked)


def test_no_and_zero_mean_not_marked_in_mark_columns_only(lunguage, imagenome):
    gold = imagenome(imagenome_row("00000026", label_name="mass/nodule (not otherwise specified)", context="No"))
    assert states(gold) == {("6", NOD): "NEG"}                                # "no" is still a state
    gold = lunguage(lunguage_row("00000027", improved="no"), lunguage_row("00000028", location="0"),
                    lunguage_row("00000029", section="false"))
    assert {(r.kind, r.name) for r in gold.missed.itertuples(index=False)} == {
        ("change", "no"), ("place", "0"), ("section", "false")}


def test_bibasal_is_read_wherever_bibasilar_is(lunguage):
    m = g.load_map(REAL_MAP)
    for spec in (m.imagenome, m.lunguage):
        assert [z for z, names in spec.places.items() if "bibasal" in names] == [
            z for z, names in spec.places.items() if "bibasilar" in names]
    a, b = (lunguage(lunguage_row("00000030", normed_ent="atelectasis", location=w)) for w in ("bibasal", "Bibasilar"))
    assert zones(a, ATE) == zones(b, ATE) == "RUZ:UNM RMZ:UNM RLZ:POS LUZ:UNM LMZ:UNM LLZ:POS"
    assert a.counts["entries with an unknown place"] == 0


def test_other_findings_are_counted_at_each_place(imagenome, lunguage):
    gold = imagenome(*[imagenome_row("00000031", label_name="normal", bbox="cardiac silhouette")] * 3,
                     imagenome_row("00000032", label_name="Normal", bbox="left  lung"),
                     imagenome_row("00000032", label_name="goiter", bbox=""),
                     imagenome_row("00000032", label_name="normal", bbox="left lung", section="history"),
                     imagenome_row("00000032", label_name="pneumothorax", bbox="left lung"))
    assert list(gold.other.itertuples(index=False, name=None)) == [
        ("normal", "cardiac silhouette", 3), ("goiter", "(no place)", 1), ("normal", "left lung", 1)]
    gold = lunguage(lunguage_row("00000033", normed_ent="fracture", location="left, invented rib"))
    assert list(gold.other.itertuples(index=False, name=None)) == [("fracture", "invented rib", 1),
                                                                   ("fracture", "left", 1)]
    assert gold.missed.empty                                                  # a place of another finding is no miss


def test_the_opacity_rule_never_touches_lunguage(lunguage):
    gold = lunguage(lunguage_row("00000011", normed_ent="opacity"),
                    lunguage_row("00000011", normed_ent="consolidation"))
    assert aside(gold, [CON, ATE, OED]) == {}


def test_the_module_does_not_know_n1():
    code = Path(g.__file__).read_text(encoding="utf8")
    assert not re.search(r"(?m)^\s*(from|import) .*reports_n1", code)


def test_all_findings_are_covered():
    assert set(ALLOWED) | {HEART} == set(FINDINGS)
