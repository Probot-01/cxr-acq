"""scripts/t1b2_n1_validation.py on invented gold sets: the test lock, ``check``, rounds and refusals (T1.B2).

The lock is opened here only, for invented data, and every file goes to a temporary folder.
"""

import json
import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

import cxr.shared.io as io
import cxr.shared.reports_n1 as n1
from cxr.shared.io import TestLockError, read_table, write_table
from tests.synthetic_n1 import ALLOWED, ATE, CON, EFF, HEART, OED
from tests.synthetic_n1_gold import REAL_CONFIG, build_gold_world, write_map

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import t1b2_n1_validation as job  # noqa: E402

FINDINGS = [*ALLOWED, HEART]
PAIRS = yaml.safe_load((ROOT / "configs/shared/zones.yaml").read_text(encoding="ascii"))["valid_pairs"]
ID = re.compile(r"(?<![0-9a-f])[ps]?0000\d{4}(?![0-9a-f])")
SEEDS = [4101, 4102, *(int(s) for s in os.environ.get("N1_TEST_SEEDS", "").replace(",", " ").split())]
REAL = {"run_type": "real", "out_table": "a.csv", "out_info": "b.json", "work_dir": "data/interim/t1b2"}
_opened: list[str] | None = None


def _hook(event, args):
    if event == "open" and _opened is not None and isinstance(args[0], (str, bytes, Path)):
        _opened.append(str(args[0]))


sys.addaudithook(_hook)


@pytest.fixture
def opened():
    """Every file that Python opens during the test."""
    global _opened
    _opened = []
    yield _opened
    _opened = None


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_gold_world(tmp_path_factory.mktemp("world"), seed=4101)


@pytest.fixture
def make(tmp_path, monkeypatch, world):
    """make(**changes) writes a run config and opens the lock. The working folder is temporary."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(io.UNLOCK_ENV, "1")
    monkeypatch.setattr(job, "DECISIONS", tmp_path / "DECISIONS.md")
    (tmp_path / "DECISIONS.md").write_text("## D-T1B2-2 (2026-12-25) Invented\nNothing here.\n")

    def _make(name="run", **changes):
        return world.config(tmp_path / f"{name}.yaml", **changes)
    return _make


def history(tmp_path, n=1):
    return json.loads((tmp_path / f"work/round_{n}/history.json").read_text())


def last_run(tmp_path):
    reg = pd.read_csv(tmp_path / "work/runs/registry.csv").iloc[-1]
    return reg, json.loads(Path(reg["metrics_path"]).read_text())


# --- the lock (G1) -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["check", "score"])
@pytest.mark.parametrize("include,unlock", [(False, True), (True, False), (False, False)])
def test_nothing_is_opened_while_the_lock_is_on(make, monkeypatch, opened, world, tmp_path, include, unlock, mode):
    cfg = make(include_test=include, mode=mode, rules_signed=True)
    if not unlock:
        monkeypatch.delenv(io.UNLOCK_ENV)
    opened.clear()
    with pytest.raises(TestLockError):
        job.main(cfg)
    assert not [p for p in opened if str(world.folder) in p]        # no gold file, no report, no table, no mapping
    assert not io.UNLOCK_LOG.exists() and not (tmp_path / "work").exists()


def test_every_attempt_is_logged(make):
    job.main(make())
    with pytest.raises(job.GoldError):
        job.main(make(gold_map=str(broken_map(make, lambda m: m["imagenome"]["columns"].update(finding=None)))))
    lines = [x for x in io.UNLOCK_LOG.read_text().splitlines() if "T1.B2" in x]
    assert len(lines) == 2 and all("T1.B2 check, round 1, synthetic" in x for x in lines)


def broken_map(make, change):
    cfg = yaml.safe_load(Path(make("for_map")).read_text())
    m = yaml.safe_load(Path(cfg["gold_map"]).read_text())
    change(m)
    return write_map(m, Path("changed_map.yaml").resolve())


# --- gold patients and tables (G2, G3) ---------------------------------------------------------------------------

@pytest.mark.parametrize("change", [{"split": "fit", "held_out_benchmark": False}, {"held_out_benchmark": False}, None])
def test_a_gold_patient_outside_the_flagged_test_split_stops(make, tmp_path, world, change, capsys):
    split = read_table("split", world.split)
    who = split["subject_id"] == "syn:00001003"
    if change is None:
        split = split[~who]
    else:
        for k, v in change.items():
            split.loc[who, k] = v
    write_table("split", split.reset_index(drop=True), tmp_path / "split.parquet")
    with pytest.raises(job.LeakageError, match="1 benchmark patients") as e:
        job.main(make(split=str(tmp_path / "split.parquet")))
    assert not ID.search(str(e.value)) and not ID.search(capsys.readouterr().out)


def test_a_study_of_another_patient_in_c02_stops(make, tmp_path, world):
    split = read_table("split", world.split)
    studies = pd.read_parquet(world.studies)
    studies.loc[studies["subject_id"] == "syn:00001003", "subject_id"] = "syn:00001004"
    write_table("studies", studies, tmp_path / "studies.parquet")
    assert len(split)
    with pytest.raises(job.GoldError, match="another patient") as e:
        job.main(make(studies=str(tmp_path / "studies.parquet")))
    assert not ID.search(str(e.value))


def test_real_and_invented_data_do_not_mix(make, world, tmp_path):
    paths = {"out_table": "n1_validation.csv", "out_info": "info.json", "work_dir": "data/interim/t1b2"}
    with pytest.raises(ValueError, match="invented"):
        job.main(make(run_type="real", **paths))
    studies = pd.read_parquet(world.studies)
    for c in ("study_id", "subject_id"):
        studies[c] = studies[c].str.replace("syn:", "mimic:")
    write_table("studies", studies, tmp_path / "studies.parquet")
    with pytest.raises(ValueError, match="not invented"):
        job.main(make(studies=str(tmp_path / "studies.parquet")))


@pytest.mark.parametrize("key,value", [("work_dir", "data/processed/x"),
                                       ("out_table", "data/processed/synthetic_x.csv"),
                                       ("out_table", "reports/tables/n1_validation.csv"), ("out_info", "info.json")])
def test_synthetic_run_refuses_real_places_and_names(make, key, value):
    with pytest.raises(ValueError, match="synthetic"):
        job.main(make(**{key: value}))


def test_a_real_run_refuses_the_test_double_and_synthetic_names(make):
    with pytest.raises(ValueError, match="test double"):
        job.main(make(**REAL, settings={"backend": "double", "zones_file": "z.yaml", "cache_size": 0}))
    with pytest.raises(ValueError, match="synthetic"):
        job.main(make(**REAL | {"out_table": "synthetic_a.csv"}))


def test_a_real_run_keeps_its_local_files_out_of_git(make):
    with pytest.raises(ValueError, match="data/interim"):
        job.main(make(**REAL | {"work_dir": "reports/t1b2"}))


def test_real_scores_need_rules_signed_before_any_file_is_opened(make, opened, world, tmp_path):
    cfg = make(**REAL, mode="score")
    opened.clear()
    with pytest.raises(ValueError, match="rules_signed is false.*D-T1B2-2"):
        job.main(cfg)
    assert not [p for p in opened if str(world.folder) in p] and not io.UNLOCK_LOG.exists()


@pytest.mark.parametrize("change", [{"mode": "both"}, {"round": 0}, {"unknown": 1}, {"rules": {"bar": 1.5}},
                                    {"rules": {"list_per_set": 60}}, {"rules": {"opacity_with": ["fracture"]}},
                                    {"code_fix_commit": "the last one"}])
def test_wrong_settings_are_refused(make, change):
    with pytest.raises(ValidationError):
        job.main(make(**change))


# --- check (R6, R19) ---------------------------------------------------------------------------------------------

def test_check_never_touches_n1_or_a_report(make, monkeypatch, opened, world):
    def never(*a, **k):
        raise AssertionError("N1 was called in check")
    for name in ("configure", "read_report", "sections", "sentences", "study_clauses", "split_clauses", "label_clauses",
                 "label_sentence", "label_study", "assign_zone", "aggregate", "read_study", "backend"):
        monkeypatch.setattr(n1, name, never)
    cfg = make()
    opened.clear()
    job.main(cfg)
    seen = [Path(p) for p in opened if str(world.folder) in p]
    assert not [p for p in seen if world.reports in p.parents]
    assert {"Lunguage.csv", "attributes.txt", "sentences.txt"} <= {p.name for p in seen}


@pytest.mark.parametrize("seed", SEEDS)
def test_counts_equal_the_invented_data(tmp_path, make, world, seed):
    w = world if seed == 4101 else build_gold_world(tmp_path / "w", seed)
    m = job.main(w.config(tmp_path / "run.yaml"))
    owner = dict(zip(*(pd.read_parquet(w.studies)[c] for c in ("study_id", "subject_id")), strict=True))
    for name in ("lunguage", "imagenome"):
        got = m["gold"][name]
        cases = {k[1:]: v for k, v in w.truth.items() if k[0] == name}
        studies = {s for s, _ in cases}
        assert got["studies"]["annotated"] == len(studies) == got["documented"]["studies"]
        lost = Counter(w.out_of_reach[s] for s in studies if s in w.out_of_reach)
        assert {k: got["studies"][k] for k in ("not in C02", "no report path", "report file missing")} == {
            k: lost.get(k, 0) for k in ("not in C02", "no report path", "report file missing")}
        assert not studies & set(w.second_studies)
        for f in FINDINGS:
            mine = {s: v for (s, x), v in cases.items() if x == f and s not in w.out_of_reach}
            row = got["findings"][f]
            for state in ("POS", "NEG", "UNC", "UNM"):
                these = [s for s, v in mine.items() if v[0] == state and not v[1]]
                assert row[state] == {"studies": len(these), "patients": len({owner[s] for s in these})}, (f, state)
            assert row["set aside"] == sum(bool(v[1]) for v in mine.values())
            assert row["marked"] == sum(v[2] and not v[1] for v in mine.values())
            n_zones, away = len(PAIRS[f]), sum(bool(v[1]) for v in mine.values())
            assert row["zones set aside"] == away * n_zones
            assert row["zones scored"] + row["zones not scored"] == (len(mine) - away) * n_zones
            assert sum(row["zone states"].values()) == row["zones scored"]
            assert row["enough gold"] == all(row[s]["studies"] >= 30 for s in ("POS", "NEG", "UNM"))


def test_enough_gold_follows_the_config(make):
    few = job.main(make(rules={"min_gold": 1}))["gold"]["lunguage"]["findings"]
    assert few[EFF]["enough gold"] is True


def test_a_difference_to_the_documented_numbers_is_shown_and_does_not_stop(make, capsys):
    m = broken_map(make, lambda m: m["lunguage"]["documented"].update(studies=1473))
    job.main(make(gold_map=str(m)))
    assert "documented 1473: DIFFERENT" in capsys.readouterr().out


def test_the_screen_says_what_it_shows(make, capsys):
    job.main(make())
    out = capsys.readouterr().out
    assert "gold side only" in out and "N1" not in out.replace("without N1", "")
    for word in ("precision", "recall", "F1", "disagree"):
        assert word not in out


def test_missed_names_go_to_a_local_file_only(make, capsys, tmp_path):
    job.main(make())
    t = pd.read_csv(tmp_path / "work/round_1/mapping_misses.csv")
    assert list(t.columns) == ["gold_set", "kind", "name", "place", "n"]
    assert {"invented entity", "invented place"} <= set(t["name"])
    assert "invented entity" not in capsys.readouterr().out
    reg, metrics = last_run(tmp_path)
    assert "invented entity" not in json.dumps(metrics) and reg["status"] == "ok"


def test_places_of_other_findings_go_to_the_local_file_only(make, capsys, tmp_path, world):
    m = job.main(make())
    t = pd.read_csv(tmp_path / "work/round_1/mapping_misses.csv").query("kind == 'other finding'")
    rows = pd.read_csv(world.folder / "attributes.txt", sep="\t")
    ports = int((rows["label_name"] == "chest port").sum())
    assert t.loc[t["gold_set"] == "imagenome", ["name", "place", "n"]].values.tolist() == [["chest port", "svc", ports]]
    assert "chest port" not in capsys.readouterr().out
    assert "other finding" not in m["gold"]["imagenome"]["names the mapping does not know"]


def test_unknown_columns_stop_and_go_to_the_local_file(make, capsys, tmp_path):
    m = broken_map(make, lambda m: m["imagenome"]["columns"].update(finding=None, state="not there"))
    with pytest.raises(job.GoldError, match="not filled in"):
        job.main(make(gold_map=str(m)))
    out = capsys.readouterr().out
    assert "label_name" not in out and "mapping_misses.csv" in out
    t = pd.read_csv(tmp_path / "work/round_1/mapping_misses.csv")
    assert "label_name" in set(t["name"]) and set(t["kind"]) == {"column in the file"}
    reg, metrics = last_run(tmp_path)
    assert reg["status"] == "failed" and metrics["error"] == "GoldError"
    assert history(tmp_path)["attempts"][-1]["done"] is False


def test_no_text_and_no_id_in_any_output(make, capsys, caplog, tmp_path, world):
    caplog.set_level(logging.DEBUG)
    job.main(make())
    with pytest.raises(job.GoldError):
        job.main(make(gold_map=str(broken_map(make, lambda m: m["lunguage"]["states"]["POS"].remove("positive")))))
    lines = {x.strip() for t in world.texts.values() for x in t.splitlines() if len(x.strip()) > 25}
    out = capsys.readouterr()
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(files) > 8
    for name, text in [("screen", out.out + out.err + caplog.text)] + [
            (str(p), p.read_text(encoding="utf8", errors="replace")) for p in files]:
        assert not ID.search(text), name
        assert "INVENTED" not in text and not [x for x in lines if x in text], name


def test_run_record_stays_out_of_the_shared_registry(make, tmp_path):
    before = (ROOT / "runs/registry.csv").read_bytes()
    job.main(make())
    reg, metrics = last_run(tmp_path)
    assert (reg["experiment"], reg["status"]) == ("T1.B2", "ok") and metrics["mode"] == "check"
    assert not (tmp_path / "runs/registry.csv").exists()
    assert (ROOT / "runs/registry.csv").read_bytes() == before
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("synthetic_")]     # check writes no result table


def test_the_real_results_are_ignored_by_git_and_the_real_record_stays_local():
    real = yaml.safe_load(REAL_CONFIG.read_text())
    lines = (ROOT / ".gitignore").read_text().split()
    assert real["out_table"] in lines and real["out_info"] in lines
    assert real["work_dir"].startswith("data/interim/")


# --- what may change within a round (G9) -------------------------------------------------------------------------

def test_the_mapping_may_change(make):
    job.main(make())
    job.main(make(gold_map=str(broken_map(make, lambda m: m["lunguage"]["other_findings"].append("invented entity")))))


@pytest.mark.parametrize("change", [{"rules": {"bar": 0.75}}, {"rules": {"min_gold": 20}}, {"seed": 1},
                                    {"rules": {"opacity_with": [CON, ATE]}}])
def test_a_changed_rule_stops(make, change):
    job.main(make())
    with pytest.raises(job.RoundError, match="new decision entry and a new round"):
        job.main(make(**change))


def test_a_changed_backend_stops(make):
    job.main(make())
    zones = str(ROOT / "configs/shared/zones.yaml")
    with pytest.raises(job.RoundError, match="new round"):
        job.main(make(settings={"backend": "double", "zones_file": zones, "cache_size": 0}))


def test_a_code_fix_needs_its_note_and_a_new_commit(make, monkeypatch, tmp_path):
    job.main(make())
    monkeypatch.setattr(job, "code_version", lambda cfg: "fixed once")
    with pytest.raises(job.RoundError, match="code_fix_commit"):
        job.main(make())
    with pytest.raises(job.RoundError, match="DECISIONS.md"):
        job.main(make(code_fix_commit="abc1234"))
    with (tmp_path / "DECISIONS.md").open("a") as f:
        f.write("2026-12-26: bug fix in commit abc1234, no rule changed.\n")
    job.main(make(code_fix_commit="abc1234"))
    job.main(make(code_fix_commit="abc1234"))                  # nothing changed since then
    monkeypatch.setattr(job, "code_version", lambda cfg: "fixed twice")
    with pytest.raises(job.RoundError, match="already"):
        job.main(make(code_fix_commit="abc1234"))


def test_a_fix_after_a_failed_check_needs_its_note_too(make, monkeypatch):
    m = broken_map(make, lambda m: m["imagenome"]["columns"].update(finding=None))
    with pytest.raises(job.GoldError):
        job.main(make(gold_map=str(m)))
    monkeypatch.setattr(job, "code_version", lambda cfg: "fixed")
    with pytest.raises(job.RoundError, match="code_fix_commit"):
        job.main(make())


@pytest.mark.parametrize("change", [{"rules": {"gate": 0.65}}, {"rules": {"list_size": 40}}, {"seed": 9}])
def test_a_rule_changed_after_a_failed_check_stops_too(make, change):
    """D-T1B2-2, "Changes": the rules are fixed from the first run that reads the gold sets, even if it stops there."""
    m = broken_map(make, lambda m: m["imagenome"]["columns"].update(state=None))
    with pytest.raises(job.GoldError):
        job.main(make(gold_map=str(m)))
    with pytest.raises(job.RoundError, match="new decision entry and a new round"):
        job.main(make(**change))


def test_code_version_sees_every_file_that_decides(make, tmp_path, monkeypatch):
    cfg = job.load_config(make(), job.ValidationConfig)
    before = job.code_version(cfg)
    names = {Path(p).name for p in job.code_files(cfg)}
    assert {"n1_gold.py", "reports_n1.py", "zones.yaml", "t1b2_n1_validation.py"} <= names
    changed = tmp_path / "zones.yaml"
    changed.write_text((ROOT / "configs/shared/zones.yaml").read_text() + "\n# changed\n")
    monkeypatch.setattr(job, "code_files", lambda c: [changed])
    assert job.code_version(cfg) != before


def test_a_scored_round_is_closed(make, tmp_path):
    job.main(make())
    note = tmp_path / "work/round_1/history.json"
    note.write_text(json.dumps(history(tmp_path) | {"scored": "2026-12-26T00:00:00Z"}))
    with pytest.raises(job.RoundError, match="round 1 has a score"):
        job.main(make())


def test_a_later_round_needs_its_decision_entry(make, tmp_path):
    for entry in (None, "D-T1B2-3", "Nothing here."):
        with pytest.raises(job.RoundError, match="round 2"):
            job.main(make(round=2, round_entry=entry))
    with (tmp_path / "DECISIONS.md").open("a") as f:
        f.write("\n## D-T1B2-3 (2026-12-27) Invented second round\n")
    job.main(make(round=2, round_entry="D-T1B2-3", rules={"bar": 0.75}))
    assert history(tmp_path, 2)["attempts"][-1]["done"] is True


def test_oedema_is_in_the_opacity_list_of_the_default_config(make):
    assert job.load_config(make(), job.ValidationConfig).rules.opacity_with == [CON, ATE, OED]
