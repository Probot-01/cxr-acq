"""scripts/t1b2_n1_validation.py, mode ``score``, from start to end on invented gold sets (T1.B2, unit 2).

The lock is opened here only, for invented data, and every file goes to a temporary folder. The reports come from parts
that N1 reads correctly, so without planted errors every score must be 1.
"""

import json
import logging
import os
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

import cxr.shared.io as io
import cxr.shared.n1_validation as v
import cxr.shared.reports_n1 as n1
from cxr.shared.io import read_table, write_table
from tests.synthetic_n1 import ALLOWED, EFF, HEART, OPA, PTX
from tests.synthetic_n1_gold import build_gold_world, write_map

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import t1b2_n1_validation as job  # noqa: E402

FINDINGS = [*ALLOWED, HEART]
SEEDS = [5201, 5202, *(int(s) for s in os.environ.get("N1_TEST_SEEDS", "").replace(",", " ").split())]
ID = re.compile(r"(?<![0-9a-f])[ps]?0000\d{4}(?![0-9a-f])")
SCORE_WORDS = re.compile(r"macro|precision|recall|\bF1\b|reaches|below the bar|\bkeep\b|\bremove\b", re.I)
LOCAL_WITH_IDS = "disagreements.csv"
FAST = {"min_gold": 3, "n_boot": 60}
_opened: list[str] | None = None


def _hook(event, args):
    if event == "open" and _opened is not None and isinstance(args[0], (str, bytes, Path)):
        _opened.append(str(args[0]))


sys.addaudithook(_hook)


@pytest.fixture
def opened():
    global _opened
    _opened = []
    yield _opened
    _opened = None


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_gold_world(tmp_path_factory.mktemp("world"), seed=5201)


@pytest.fixture
def make(tmp_path, monkeypatch, world):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(io.UNLOCK_ENV, "1")
    monkeypatch.setattr(job, "DECISIONS", tmp_path / "DECISIONS.md")
    (tmp_path / "DECISIONS.md").write_text("## D-T1B2-2 (2026-12-25) Invented\nNothing here.\n")

    def _make(name="run", w=world, **changes):
        changes["rules"] = FAST | changes.get("rules", {})
        return w.config(tmp_path / f"{name}.yaml", **changes)
    return _make


@pytest.fixture
def score(make):
    """score(**changes): a check and then a score with the same config. Returns the info of the score."""
    def _score(**changes):
        job.main(make(**changes))
        return job.main(make(**changes, mode="score"))
    return _score


def results(tmp_path, level="study", rules="bar"):
    t = pd.read_csv(tmp_path / "synthetic_n1_validation.csv")
    return t[(t["level"] == level) & (t["rules"] == rules)].set_index(["gold_set", "finding"])


def history(tmp_path, n=1):
    return json.loads((tmp_path / f"work/round_{n}/history.json").read_text())


def changed_gold(tmp_path, world, change):
    """A mapping that points at a changed copy of the invented Lunguage file."""
    rows = pd.read_csv(world.folder / "Lunguage.csv", dtype=str, keep_default_na=False)
    change(rows)
    rows.to_csv(tmp_path / "Lunguage.csv", index=False)
    m = yaml.safe_load(world.map.read_text())
    m["lunguage"]["file"] = str(tmp_path / "Lunguage.csv")
    return str(write_map(m, tmp_path / "map.yaml"))


# --- results (R9, R14, R16, R18) ---------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_reports_that_n1_reads_correctly_score_one(score, tmp_path, world, seed):
    w = world if seed == 5201 else build_gold_world(tmp_path / "w", seed)
    score(w=w)
    t = results(tmp_path)
    assert set(t.index) == {(s, f) for s in ("lunguage", "imagenome") for f in (*FINDINGS, "all")}
    for (name, f), r in t.drop(index="all", level="finding").iterrows():
        mine = {s: x for (g, s, k), x in w.truth.items() if (g, k) == (name, f) and s not in w.out_of_reach}
        for state in ("POS", "NEG", "UNM", "UNC"):
            assert r[state.lower()] == sum(x[0] == state and not x[1] for x in mine.values()), (name, f, state)
        assert (r["neg_as_unm"], r["unm_as_neg"]) == (0, 0), (name, f)
        assert r["set_aside"] == sum(bool(x[1]) for x in mine.values())
        if r["result"] != "not enough gold":
            assert (r["macro_f1"], r["macro_f1_low"], r["result"]) == (1, 1, "reaches the bar"), (name, f)
    z = results(tmp_path, "zone")
    assert (z["f1_pos"].dropna() == 1).all() and (z["neg_as_unm"].dropna() == 0).all() and len(z) == 16


def test_results_name_everything_that_was_measured(score, tmp_path, world):
    score()
    info = json.loads((tmp_path / "synthetic_n1_validation_info.json").read_text())
    assert info["statement"] == v.STATEMENT and "ImaGenome override" in v.STATEMENT
    assert (info["round"], info["run_type"], info["map_status"]) == (1, "synthetic", "NOT VERIFIED")
    assert info["backend"]["name"] == "patterns" and info["rules"]["bar"] == 0.8
    assert info["split_hash"] == io.split_hash(read_table("split", world.split))
    assert info["sha256"]["n1_gold_map.yaml"] == job._file_sha(world.map)
    assert {"reports_n1.py", "zones.yaml", "n1_gold.py", "n1_validation.py", "t1b2_n1_validation.py",
            "t1b1_labels.py"} <= set(info["sha256"])
    assert set(info["proposal"]) == set(FINDINGS) and info["gate"]["wanted"] == 0.7
    assert info["gold"]["lunguage"]["studies"]["scored"] == info["gold"]["lunguage"]["studies"]["annotated"] - 3
    text = (tmp_path / "work/round_1/decision_entry.md").read_text()
    assert v.STATEMENT in text and all(f in text for f in FINDINGS)


def test_a_planted_weak_finding_is_proposed_for_removal(score, tmp_path, world):
    zones = (ROOT / "configs/shared/zones.yaml").read_bytes()

    def swap(rows):
        weak = rows["normed_ent"] == "pneumothorax"
        rows.loc[weak, "dx_status"] = rows.loc[weak, "dx_status"].map({"positive": "negative", "negative": "positive"})
    m = score(gold_map=changed_gold(tmp_path, world, swap))
    t = results(tmp_path)
    assert t.loc[("lunguage", PTX), "result"] == "below the bar" and t.loc[("imagenome", PTX), "macro_f1"] == 1
    assert m["proposal"][PTX] == "remove" and m["proposal"][EFF] == "keep"
    assert m["gate"]["gold_set"] == "lunguage"
    assert (ROOT / "configs/shared/zones.yaml").read_bytes() == zones
    listed = pd.read_csv(tmp_path / "work/round_1" / LOCAL_WITH_IDS, dtype=str)
    assert set(listed["finding"]) == {PTX} and set(listed["gold_set"]) == {"lunguage"}
    first = listed.iloc[0]
    assert {first["gold"], first["n1"]} == {"POS", "NEG"} and first["study_id"] in world.texts
    assert len(listed) == m["disagreements"]["listed"] <= 50
    assert listed["n_wrong_zones"].str.fullmatch(r"\d+").all()      # "8", not "8.0", also if one gold set is empty


def test_swapped_neg_and_unm_in_the_gold_score_lower(score, tmp_path, world):
    def swap(rows):                                           # every negative effusion becomes an entry of nothing
        rows.loc[(rows["dx_status"] == "negative") & rows["normed_ent"].isin(["pleural effusion", "effusion"]),
                 "normed_ent"] = "invented entity"
    score(gold_map=changed_gold(tmp_path, world, swap), rules={"min_gold": 1})
    r = results(tmp_path).loc[("lunguage", EFF)]
    assert r["unm_as_neg"] > 0.2 and r["f1_unm"] < 1 and r["result"] == "not enough gold"


def test_strict_and_opacity_scores_stand_beside_the_bar(score, tmp_path):
    score()
    bar, strict = results(tmp_path), results(tmp_path, rules="strict_unc")
    assert set(strict.index.get_level_values(0)) == {"imagenome"} and len(strict) == 8
    ima = bar.loc["imagenome"].drop(index="all")
    assert (strict.loc["imagenome"]["recall_pos"] <= ima["recall_pos"]).all()
    assert (strict.loc["imagenome"]["recall_pos"] < ima["recall_pos"]).any()
    assert results(tmp_path, rules="with_opacity").index.tolist() == [("imagenome", OPA)]
    assert "only lower" in bar.loc[("imagenome", OPA), "note"]


def test_only_reports_of_gold_studies_are_opened(score, opened, world):
    opened.clear()
    score()
    read = {Path(p).stem for p in opened if world.reports in Path(p).parents}
    gold = {s.split(":")[1] for _, s, _ in world.truth}
    assert read == gold - {s.split(":")[1] for s in world.out_of_reach}
    assert not read & {s.split(":")[1] for s in world.second_studies}


# --- what goes where (R17, G4, G5, G8) ---------------------------------------------------------------------------

def test_no_text_anywhere_and_ids_only_in_the_local_list(score, make, tmp_path, world, capsys, caplog):
    caplog.set_level(logging.DEBUG)

    def swap(rows):
        rows["dx_status"] = rows["dx_status"].map({"positive": "negative", "negative": "positive"}).fillna("")
    score(gold_map=changed_gold(tmp_path, world, swap))
    (tmp_path / "Lunguage.csv").unlink()                      # the invented input itself
    lines = {x.strip() for t in world.texts.values() for x in t.splitlines() if len(x.strip()) > 25}
    out = capsys.readouterr()
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    with_ids = set()
    for name, text in [("screen", out.out + out.err + caplog.text)] + [
            (p.name, p.read_text(encoding="utf8", errors="replace")) for p in files]:
        assert "INVENTED" not in text and not [x for x in lines if x in text], name
        if ID.search(text):
            with_ids.add(name)
    assert with_ids == {LOCAL_WITH_IDS}
    assert 25 < len(pd.read_csv(tmp_path / "work/round_1" / LOCAL_WITH_IDS)) <= 50      # ImaGenome is all right


def test_the_shared_registry_and_reports_folder_stay_as_they_are(score, tmp_path):
    before = (ROOT / "runs/registry.csv").read_bytes(), sorted(p.name for p in (ROOT / "reports/tables").iterdir())
    score()
    assert before == ((ROOT / "runs/registry.csv").read_bytes(),
                      sorted(p.name for p in (ROOT / "reports/tables").iterdir()))
    reg = pd.read_csv(tmp_path / "work/runs/registry.csv")
    assert reg["status"].tolist() == ["ok", "ok"]
    for name in ("synthetic_n1_validation.csv", "synthetic_n1_validation_info.json"):
        assert (tmp_path / "work/round_1" / name).read_bytes() == (tmp_path / name).read_bytes()   # a later round
    assert not list(tmp_path.rglob("*labels*")) and not list(tmp_path.rglob("*.tmp"))


# --- order of the runs (R19, G9, G11) ----------------------------------------------------------------------------

def test_score_needs_a_finished_check(make):
    with pytest.raises(job.RoundError, match="finished check"):
        job.main(make(mode="score"))


def test_a_failed_check_is_not_enough(make, tmp_path):
    m = yaml.safe_load(Path(yaml.safe_load(Path(make()).read_text())["gold_map"]).read_text())
    m["imagenome"]["columns"]["finding"] = None
    bad = str(write_map(m, tmp_path / "bad.yaml"))
    with pytest.raises(job.GoldError):
        job.main(make(gold_map=bad))
    with pytest.raises(job.RoundError, match="finished check"):
        job.main(make(gold_map=bad, mode="score"))


def test_a_mapping_changed_after_the_check_needs_a_new_check(make, tmp_path, world):
    job.main(make())
    m = yaml.safe_load(world.map.read_text())
    m["lunguage"]["other_findings"].append("invented entity")
    new = str(write_map(m, tmp_path / "new.yaml"))
    with pytest.raises(job.RoundError, match="finished check"):
        job.main(make(gold_map=new, mode="score"))
    job.main(make(gold_map=new))
    assert job.main(make(gold_map=new, mode="score"))["mode"] == "score"


@pytest.mark.parametrize("change", [{"rules": {"bar": 0.7}}, {"seed": 4}])
def test_a_rule_changed_after_the_check_stops(make, change):
    job.main(make())
    with pytest.raises(job.RoundError, match="new round"):
        job.main(make(**change, mode="score"))


def test_a_split_changed_after_the_check_stops(make, tmp_path, world, opened):
    job.main(make())
    split = read_table("split", world.split)
    split.loc[split["split"] == "fit", "split"] = "val"       # not a gold patient
    write_table("split", split, tmp_path / "split.parquet")
    opened.clear()
    with pytest.raises(job.RoundError, match="split.*new round"):
        job.main(make(split=str(tmp_path / "split.parquet"), mode="score"))
    assert not [p for p in opened if p.endswith((".txt", "Lunguage.csv"))]


def test_the_chexbert_settings_are_fixed_within_a_round(make):
    cfg = job.load_config(make(), job.ValidationConfig)

    def frozen(**given):
        settings = cfg.settings.model_copy(update={"chexbert": n1.ChexbertSettings(bert_dir="b", **given)})
        return job.frozen(cfg.model_copy(update={"settings": settings}), "h")
    assert frozen(checkpoint="one.pth") != frozen(checkpoint="two.pth")
    assert frozen(checkpoint="one.pth") == frozen(checkpoint="one.pth", batch_size=4, device="cpu")   # speed only
    assert job.frozen(cfg, "h")["chexbert"] is None


@pytest.mark.parametrize("name", ["n1_validation.py", "t1b1_labels.py", "n1_gold.py", "reports_n1.py", "zones.yaml",
                                  "t1b2_n1_validation.py", "resampling.py"])
def test_each_code_file_changed_after_the_check_stops(make, monkeypatch, tmp_path, name):
    job.main(make())
    real = job.code_files
    paths = {p.name: p for p in real(job.load_config(make(), job.ValidationConfig))}
    copy = tmp_path / "changed" / name
    copy.parent.mkdir()
    copy.write_bytes(paths[name].read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(job, "code_files", lambda cfg: [copy if p.name == name else p for p in real(cfg)])
    with pytest.raises(job.RoundError, match="code_fix_commit"):
        job.main(make(mode="score"))


def test_another_way_to_draw_patients_after_the_check_stops_both_modes(make, monkeypatch, tmp_path):
    """resampling.py makes the intervals. The watched file must be the one the script really uses."""
    w = build_gold_world(tmp_path / "w", seed=9301)
    used = Path(sys.modules["cxr.stats.resampling"].cluster_weights.__code__.co_filename)
    real, text = job.code_files, used.read_text(encoding="utf-8")
    assert used in real(job.load_config(make(w=w), job.ValidationConfig))
    job.main(make(w=w))
    copy = tmp_path / "resampling.py"
    for old, new in (("rng.multinomial(k,", "rng.multinomial(k - 1,"), ("default_rng(seed)", "default_rng(seed + 1)")):
        assert text.count(old) == 1
        copy.write_text(text.replace(old, new), encoding="utf-8")
        with monkeypatch.context() as patch:
            patch.setattr(job, "code_files", lambda cfg: [copy if p == used else p for p in real(cfg)])
            for mode in ("check", "score"):
                with pytest.raises(job.RoundError, match="code_fix_commit"):
                    job.main(make(w=w, mode=mode))
    m = job.main(make(w=w, mode="score"))                      # the unchanged file is accepted
    assert "resampling.py" in m["sha256"] and len(real(job.load_config(make(w=w), job.ValidationConfig))) == 7


def test_a_second_score_stops(score, make, tmp_path):
    score()
    before = (tmp_path / "synthetic_n1_validation.csv").read_bytes()
    for mode in ("score", "check"):
        with pytest.raises(job.RoundError, match="round 1 has a score"):
            job.main(make(mode=mode))
    assert (tmp_path / "synthetic_n1_validation.csv").read_bytes() == before and history(tmp_path)["scored"]


def test_a_real_round_is_closed_by_its_results_too(make, tmp_path):
    (tmp_path / "b.json").write_text(json.dumps({"round": 1}))
    cfg = job.load_config(make(run_type="real", out_table="a.csv", out_info="b.json", work_dir="data/interim/t1b2"),
                          job.ValidationConfig)
    with pytest.raises(job.RoundError, match="round 1 has a score"):      # also if the history was deleted
        job.open_round(cfg, "hash")
    with pytest.raises(job.RoundError, match="round 1 has a score"):
        job.open_round(cfg.model_copy(update={"mode": "score"}), "hash")


@pytest.mark.parametrize("where", ["metric_table", "disagreements", "propose", "decision_text"])
def test_a_crash_shows_no_score_and_may_be_repeated(make, monkeypatch, tmp_path, capsys, where):
    job.main(make())
    capsys.readouterr()
    real = getattr(v, where)

    def crash(*a, **k):
        real(*a, **k)
        raise RuntimeError("planted")
    monkeypatch.setattr(v, where, crash)
    with pytest.raises(RuntimeError, match="planted"):
        job.main(make(mode="score"))
    out = capsys.readouterr()
    assert not SCORE_WORDS.search(out.out + out.err)
    assert not list(tmp_path.glob("synthetic_*")) and not (tmp_path / "work/round_1" / LOCAL_WITH_IDS).exists()
    reg = pd.read_csv(tmp_path / "work/runs/registry.csv").iloc[-1]
    metrics = Path(reg["metrics_path"]).read_text()
    assert reg["status"] == "failed" and json.loads(metrics)["error"] == "RuntimeError"
    assert not SCORE_WORDS.search(metrics)
    h = history(tmp_path)
    assert h["scored"] is None
    assert [(a["mode"], a["done"]) for a in h["attempts"]] == [("check", True), ("score", False)]
    monkeypatch.setattr(v, where, real)
    assert job.main(make(mode="score"))["gate"]["reached"] is True


def test_a_stop_while_writing_leaves_no_score_where_git_looks(make, monkeypatch, tmp_path):
    job.main(make())
    real = Path.write_text

    def full_disk(self, *a, **k):
        if self.name.startswith("synthetic_n1_validation_info"):
            raise OSError("planted")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(OSError, match="planted"):
        job.main(make(mode="score"))
    assert not list(tmp_path.glob("synthetic_*")) and history(tmp_path)["scored"] is None
    monkeypatch.setattr(Path, "write_text", real)
    job.main(make(mode="score"))
    assert history(tmp_path)["scored"] and not list(tmp_path.rglob("*.tmp"))


def test_every_score_is_in_the_unlock_log(score):
    score()
    lines = io.UNLOCK_LOG.read_text().splitlines()
    assert sum("T1.B2 check, round 1, synthetic" in x for x in lines) == 1
    assert sum("T1.B2 score, round 1, synthetic" in x for x in lines) == 1


def test_a_second_round_keeps_the_first_results(score, make, tmp_path):
    score()
    first = (tmp_path / "work/round_1/synthetic_n1_validation.csv").read_bytes()
    with (tmp_path / "DECISIONS.md").open("a") as f:
        f.write("\n## D-T1B2-3 (2026-12-27) Invented second round\n")
    m = score(round=2, round_entry="D-T1B2-3", rules={"bar": 0.75})
    assert m["round"] == 2 and m["rules"]["bar"] == 0.75
    assert (tmp_path / "work/round_1/synthetic_n1_validation.csv").read_bytes() == first


# --- the screen --------------------------------------------------------------------------------------------------

def test_the_summary_says_what_was_measured(score, capsys):
    m = score()
    out = capsys.readouterr().out
    assert v.STATEMENT in out and "patterns" in out and "not a decision" in out
    assert all(f in out for f in FINDINGS)
    n = m["gold"]["lunguage"]["rows"]["entries with an unknown finding name"]
    assert n > 0 and f"count against N1: 0 in an unknown section, {n} with an unknown finding name" in out


def test_the_backend_is_the_one_of_the_config(score, monkeypatch):
    asked = []
    real = n1.PatternBackend.label
    monkeypatch.setattr(n1.PatternBackend, "label", lambda self, c: asked.append(len(c)) or real(self, c))
    assert score()["backend"]["name"] == "patterns" and asked
