"""scripts/t1b1_labels.py on invented studies: gatekeeping, shards, resume, table, run record, pilot, safety (T1.B1)."""

import importlib.util
import json
import logging
import os
import shutil
import socket
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

import cxr.shared.reports_n1 as n1
from cxr.shared.io import TestLockError, read_metadata, read_table, split_hash, write_table
from tests.synthetic_n1 import NO_ROWS, TEST_STUDY, UNKNOWN_STUDY, build_world

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("t1b1_labels", ROOT / "scripts/t1b1_labels.py")
job = importlib.util.module_from_spec(_spec)
sys.modules["t1b1_labels"] = job                   # pydantic looks the module up to resolve the types
_spec.loader.exec_module(job)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("world"))


@pytest.fixture
def make(tmp_path, monkeypatch, world):
    """make(name, **changes) writes a config and returns its path. The working folder is temporary."""
    monkeypatch.chdir(tmp_path)

    def _make(name="run", base="n1_synthetic.yaml", **changes):
        cfg = yaml.safe_load((ROOT / "configs/shared" / base).read_text())
        cfg.update(studies=str(world.studies), split=str(world.split), report_root=str(world.reports),
                   imagenome=str(world.imagenome), shard_size=25, shard_dir=f"{name}/shards", pilot_dir=f"{name}/pilot",
                   out=f"{name}/labels.parquet", out_distribution=f"{name}/distribution.csv")
        settings = {**cfg["settings"], "zones_file": str(ROOT / "configs/shared/zones.yaml"),
                    **changes.pop("settings", {})}
        cfg.update(changes, settings=settings)
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return str(path)

    yield _make
    n1.configure(ROOT / "configs/shared/n1_synthetic.yaml")


def c06(path, world):
    return read_table("labels_n1", path, current_split_hash=split_hash(read_table("split", world.split)))


def last_run():
    reg = pd.read_csv("runs/registry.csv").iloc[-1]
    return reg, json.loads(Path(reg["metrics_path"]).read_text())


# --- 2.1 the invented studies ----------------------------------------------------------------------

def test_world_is_linked_and_valid(world):
    studies, split = read_table("studies", world.studies), read_table("split", world.split)
    assert set(NO_ROWS) | {TEST_STUDY, UNKNOWN_STUDY} | set(world.texts) == set(studies["study_id"])
    assert (split["split"] == "test").sum() == 1
    assert set(studies["subject_id"]) - set(split["subject_id"]) == {"syn:p-s911"}
    assert not any(":" in p for p in studies["report_path"].dropna())
    assert studies["study_id"].str.startswith("syn:").all()


# --- 2.2 config and gatekeeping --------------------------------------------------------------------

@pytest.mark.parametrize("key,value", [
    ("out", "data/processed/labels/labels_n1.parquet"), ("shard_dir", "data/processed/x"),
    ("out_distribution", "data/interim/../processed/d.csv"), ("pilot_dir", "data/processed/pilot")])
def test_synthetic_run_refuses_processed_paths(make, monkeypatch, key, value):
    path = make(**{key: value})
    with pytest.raises(ValueError, match="synthetic"):
        job.main(path)
    assert not Path("runs").exists()


def test_real_run_refuses_invented_ids_and_the_test_double(make):
    real = {"run_type": "real", "dataset": {"name": "x", "version": "1"}, "settings": {"backend": "patterns"}}
    with pytest.raises(ValueError, match="invented"):
        job.main(make(**real))
    with pytest.raises(ValidationError, match="double"):
        job.main(make(**{**real, "settings": {"backend": "double"}}))


@pytest.mark.parametrize("dataset", [None, {"name": "x", "version": ""}, {"name": "", "version": "1"}, {"name": "x"}])
def test_real_run_needs_dataset_name_and_version(make, dataset):
    with pytest.raises(ValidationError):
        job.main(make(run_type="real", dataset=dataset, settings={"backend": "patterns"}))


def test_the_real_config_is_complete_and_starts_with_a_pilot():
    cfg = job.load_config(ROOT / "configs/shared/n1.yaml", job.LabelConfig)
    assert (cfg.run_type, cfg.settings.backend, cfg.include_test) == ("real", "chexbert", False)
    assert cfg.pilot_studies == 200 and cfg.dataset.name and cfg.dataset.version
    assert cfg.out == "data/processed/labels/labels_n1.parquet" and cfg.pilot_dir == "data/interim/t1b1_pilot"
    assert cfg.shard_dir.startswith("data/interim/")
    synthetic = job.load_config(ROOT / "configs/shared/n1_synthetic.yaml", job.LabelConfig)
    assert (synthetic.run_type, synthetic.settings.backend, synthetic.pilot_studies) == ("synthetic", "patterns", 0)
    with pytest.raises(ValidationError):
        job.LabelConfig.model_validate({**synthetic.model_dump(), "typo": 1})


def test_the_real_config_names_the_planned_version_and_device():
    cfg = job.load_config(ROOT / "configs/shared/n1.yaml", job.LabelConfig)
    assert (cfg.dataset.name, cfg.dataset.version) == ("MIMIC-CXR", "2.1.0")         # main3.pdf section 5.1 (G5)
    assert cfg.settings.chexbert.device == "auto"                                   # G3


def test_locked_include_test_raises(make):
    with pytest.raises(TestLockError):
        job.main(make(include_test=True))


def test_test_and_unknown_patients_are_never_opened(make, monkeypatch, world):
    opened, real = [], n1.read_report
    monkeypatch.setattr(n1, "read_report", lambda p: opened.append(Path(p).name) or real(p))
    m = job.main(make())
    assert len(opened) == len(world.texts) + 3 and not {"syn_s910.txt", "syn_s911.txt"} & set(opened)
    assert m["n_test_left_out"] == 1 and m["no_rows"]["subject_not_in_split"] == 1
    assert not set(c06("run/labels.parquet", world)["study_id"]) & {TEST_STUDY, UNKNOWN_STUDY}


def test_relative_config_is_one_file_for_script_and_reader(make):
    make("run")
    assert job.main("run.yaml")["n_read"] > 0


# --- 2.3 reading loop ------------------------------------------------------------------------------

def test_rows_and_reasons(make, world):
    m = job.main(make())
    df = c06("run/labels.parquet", world)
    assert set(df["study_id"]) == set(world.texts) and (df.groupby("study_id").size() == 43).all()
    assert m["no_rows"] == {**dict.fromkeys(NO_ROWS.values(), 1), "subject_not_in_split": 1}
    assert m["n_read"] == len(world.texts) and sum(m["section_types"].values()) == len(world.texts)
    assert df["study_id"].is_monotonic_increasing
    one = n1.read_study("syn:s001", world.texts["syn:s001"]).rows        # the script adds nothing to the reader
    got = df[df["study_id"] == "syn:s001"].to_dict("records")
    assert [{**r, "sentence_ids": list(r["sentence_ids"])} for r in got] == one
    assert (df.loc[df["study_id"] == "syn:s000", "source"] == "imagenome").any()
    assert m["counts"]["imagenome_unmapped"] == 1


def test_each_clause_is_labelled_once_per_shard(make, monkeypatch, world):
    path = make(settings={"backend": "double", "cache_size": 0}, shard_size=1000)
    calls, real = [], n1.DoubleBackend.label
    monkeypatch.setattr(n1.DoubleBackend, "label", lambda self, c: calls.append(list(c)) or real(self, c))
    m = job.main(path)
    assert len(calls) == 1 and len(calls[0]) == len(set(calls[0])) == m["n_unique_clauses"] < m["n_clauses"]


def test_nothing_readable_is_a_failed_run(make, tmp_path, world):
    s = read_table("studies", world.studies)
    s = s[s["study_id"].isin([*NO_ROWS, UNKNOWN_STUDY])].reset_index(drop=True)
    write_table("studies", s, tmp_path / "s.parquet")
    with pytest.raises(job.NothingReadError):
        job.main(make(studies=str(tmp_path / "s.parquet")))
    reg, m = last_run()
    assert reg["status"] == "failed" and m["no_rows"]["missing_file"] == 1 and not Path("run/labels.parquet").exists()


# --- 2.4 shards, resume, merge ---------------------------------------------------------------------

def test_stop_and_resume_gives_the_same_table(make, monkeypatch, world):
    full = job.main(make("full"))
    path, real, n = make("part"), job.label_shard, []

    def stop(*a, **k):
        n.append(1)
        if len(n) == 3:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(job, "label_shard", stop)
    with pytest.raises(KeyboardInterrupt):
        job.main(path)
    assert last_run()[0]["status"] == "failed" and not Path("part/labels.parquet").exists()
    done = sorted(p.name for p in Path("part/shards").glob("shard_*.json"))
    assert len(done) == 2
    (Path("part/shards") / "shard_00002.parquet").write_bytes(b"half-written")      # no .json: must not be used
    monkeypatch.setattr(job, "label_shard", real)
    m = job.main(path)
    assert m["n_shards_reused"] == 2
    pd.testing.assert_frame_equal(c06("part/labels.parquet", world), c06("full/labels.parquet", world))
    assert Path("part/distribution.csv").read_bytes() == Path("full/distribution.csv").read_bytes()
    same = ("n_read", "no_rows", "counts", "section_types", "states", "n_studies")
    assert {k: m[k] for k in same} == {k: full[k] for k in same}


def test_resume_redoes_shards_with_missing_or_unreadable_reports(make, capsys, tmp_path, world):
    """Reports that come back later must not stay out of C06 (G4)."""
    full = job.main(make("full"))
    root, away = tmp_path / "reports", tmp_path / "away"
    shutil.copytree(world.reports, root)
    names = read_table("studies", world.studies).set_index("study_id")["report_path"]
    ids = sorted(world.texts)
    hidden = [names[ids[0]], names[ids[1]], names[ids[30]]]                          # shards 0, 0 and 1
    away.mkdir()
    for name in hidden:
        shutil.move(root / name, away / Path(name).name)
    (root / hidden[2]).mkdir()                                                      # exists, but cannot be read
    path = make("part", report_root=str(root))
    first = job.main(path)
    assert first["no_rows"]["missing_file"] == full["no_rows"]["missing_file"] + 2
    assert first["no_rows"]["unreadable"] == full["no_rows"]["unreadable"] + 1 and first["n_shards_redone"] == 0
    (root / hidden[2]).rmdir()
    for name in hidden:
        shutil.move(away / Path(name).name, root / name)
    capsys.readouterr()
    again = job.main(path)
    # shards 0 and 1, and the last one, which holds the studies whose reports never exist
    assert again["n_shards_redone"] == 3 and "n_shards_redone: 3" in capsys.readouterr().out
    assert again["n_shards_reused"] == again["n_shards"] - 3
    pd.testing.assert_frame_equal(c06("part/labels.parquet", world), c06("full/labels.parquet", world))
    assert Path("part/distribution.csv").read_bytes() == Path("full/distribution.csv").read_bytes()
    assert {k: again[k] for k in ("n_read", "no_rows", "counts", "states")} == \
        {k: full[k] for k in ("n_read", "no_rows", "counts", "states")}


def test_a_stopped_redo_is_done_again(make, monkeypatch, world):
    """The old table of a shard is not used once the shard is being redone."""
    path, real = make("part"), job.label_shard
    job.main(path)
    monkeypatch.setattr(job, "label_shard", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        job.main(path)
    assert not sorted(Path("part/shards").glob("shard_*.json"))[-1].name.startswith("shard_00003")
    monkeypatch.setattr(job, "label_shard", real)
    job.main(path)
    job.main(make("full"))
    pd.testing.assert_frame_equal(c06("part/labels.parquet", world), c06("full/labels.parquet", world))


def test_shard_size_does_not_change_the_table(make, world):
    job.main(make("a", shard_size=7))
    job.main(make("b", shard_size=1000))
    pd.testing.assert_frame_equal(c06("a/labels.parquet", world), c06("b/labels.parquet", world))


def _new_split(world, tmp):
    s = read_table("split", world.split)
    s.loc[s["split"] == "val", "split"] = "cal_p1"
    write_table("split", s, tmp / "split2.parquet")
    return {"split": str(tmp / "split2.parquet")}


def _new_inputs(world, tmp):
    s = read_table("studies", world.studies)
    write_table("studies", s.iloc[1:].reset_index(drop=True), tmp / "studies2.parquet")
    return {"studies": str(tmp / "studies2.parquet")}


@pytest.mark.parametrize("part,change", [
    ("split hash", _new_split), ("input tables", _new_inputs), ("config", lambda w, t: {"seed": 1}),
    ("dataset", lambda w, t: {"dataset": {"name": "invented", "version": "2"}}),
    ("backend", lambda w, t: {"settings": {"backend": "double"}}), ("code version", None)])
def test_changed_fingerprint_is_refused_by_name(make, monkeypatch, tmp_path, world, part, change):
    job.main(make())
    if change is None:
        monkeypatch.setattr(job, "code_version", lambda: "other code")
        path = make()
    else:
        path = make(**change(world, tmp_path))
    with pytest.raises(ValueError, match=f"different {part}[^,]*:"):
        job.main(path)


def test_changed_word_list_counts_as_a_changed_config(make, tmp_path):
    job.main(make())
    zones = tmp_path / "zones.yaml"
    zones.write_text((ROOT / "configs/shared/zones.yaml").read_text() + "# changed\n")
    with pytest.raises(ValueError, match="config"):
        job.main(make(settings={"zones_file": str(zones)}))


# --- 2.5 table and run record ----------------------------------------------------------------------

def test_distribution_table_and_run_record(make, world):
    job.main(make())
    df, t = c06("run/labels.parquet", world), pd.read_csv("run/distribution.csv")
    assert list(t.columns) == ["finding", "state", "n_rows", "n_studies", "n_zone_inferred"] and len(t) == 32
    assert t["n_rows"].sum() == len(df) and t["n_zone_inferred"].sum() == df["zone_inferred"].sum()
    for f, state, rows, studies, _ in t.itertuples(index=False):
        part = df[(df["finding"] == f) & (df["state"] == state)]
        assert (rows, studies) == (len(part), part["study_id"].nunique())
    reg, m = last_run()
    assert reg["status"] == "ok" and reg["split_hash"] == read_metadata("run/labels.parquet")["cxr.split_hash"]
    assert m["backend"] == {"name": "patterns", "version": "1", "status": "rules TO VALIDATE"}
    assert m["device"] == "cpu"
    assert m["dataset"]["name"] and m["dataset"]["version"] and m["run_type"] == "synthetic"
    assert set(m["fingerprint"]) == {"split hash", "input tables", "config", "dataset", "backend", "code version"}
    assert m["reports_per_second"] > 0 and m["seconds"] > 0 and m["counts"]["unlocalised"] > 0
    assert m["states"]["pleural_effusion"]["POS"] == int(t.set_index(["finding", "state"]).loc[
        ("pleural_effusion", "POS"), "n_rows"])


def test_a_crash_is_recorded_without_text(make, monkeypatch):
    def crash(*a, **k):
        raise RuntimeError("Secret report text")

    monkeypatch.setattr(job, "distribution", crash)
    with pytest.raises(RuntimeError):
        job.main(make())
    reg, m = last_run()
    assert reg["status"] == "failed" and m["error"] == "RuntimeError" and "Secret" not in json.dumps(m)


# --- 2.6 pilot -------------------------------------------------------------------------------------

def test_pilot(make, monkeypatch, capsys, caplog, world):
    opened, real = [], n1.read_report
    monkeypatch.setattr(n1, "read_report", lambda p: opened.append(Path(p).stem.replace("_", ":")) or real(p))
    with caplog.at_level(logging.INFO):
        m = job.main(make("p1", pilot_studies=20))
    s = read_table("studies", world.studies).merge(read_table("split", world.split), on="subject_id")
    fit = set(s.loc[s["split"] == "fit", "study_id"])
    ids = Path("p1/pilot/study_ids.txt").read_text().split()
    assert len(ids) == 20 == m["n_studies"] and set(ids) <= fit and set(opened) <= set(ids)
    assert not Path("p1/labels.parquet").exists() and not Path("p1/distribution.csv").exists()
    assert not Path("p1/shards").exists()
    assert Path("p1/pilot/labels_n1_pilot.parquet").exists() and Path("p1/pilot/distribution.csv").exists()
    screen = "".join(capsys.readouterr()) + caplog.text
    assert not any(i in screen for i in ids) and "syn:" not in Path(last_run()[0]["metrics_path"]).read_text()
    for word in ("section_types", "no_rows", "states", "counts", "reports_per_second"):
        assert word in screen
    job.main(make("p2", pilot_studies=20))
    assert Path("p2/pilot/study_ids.txt").read_text().split() == ids
    job.main(make("p3", pilot_studies=20, seed=1))
    assert Path("p3/pilot/study_ids.txt").read_text().split() != ids


@pytest.mark.parametrize("change", [{"out": "p/pilot/labels_n1_pilot.parquet"}, {"pilot_dir": "p"},
                                    {"shard_dir": "p/pilot/shards"}])
def test_pilot_refuses_the_final_paths(make, change):
    with pytest.raises(ValueError, match="pilot"):
        job.main(make("p", pilot_studies=5, **change))


# --- 2.7 safety tests on the whole script ----------------------------------------------------------

def _sentences(world):
    """Every sentence of every report, without case and line breaks; short ones are too common to search for."""
    out = set()
    for raw in [*world.texts.values(), "Test patient with a large mass.", "Unknown patient with a large mass."]:
        out |= {s.lower().strip(" .") for s in n1.sentences(n1.sections(raw))}
    return {s for s in out if len(s) > 12}


def test_no_report_text_in_any_output(make, capsys, caplog, world):
    n1.configure(ROOT / "configs/shared/n1_synthetic.yaml")
    wanted = _sentences(world)
    assert len(wanted) > 150
    with caplog.at_level(logging.DEBUG):
        job.main(make("all"))
        job.main(make("pilot", pilot_studies=20))
    blobs = {"screen and log": "".join(capsys.readouterr()) + caplog.text}
    for p in Path().rglob("*"):
        if p.is_file() and p.suffix == ".parquet":
            blobs[str(p)] = pd.read_parquet(p).to_csv(index=False) + str(read_metadata(p))
        elif p.is_file():
            blobs[str(p)] = p.read_text(encoding="utf-8")
    assert len(blobs) > 12
    for name, blob in blobs.items():
        low = " ".join(blob.lower().split())
        assert not [s for s in wanted if s in low], name


def test_runs_with_sockets_blocked(make, monkeypatch):
    def blocked(*a, **k):
        raise AssertionError("network access")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    assert job.main(make())["n_read"] > 0
    source = (ROOT / "scripts/t1b1_labels.py").read_text(encoding="utf-8")
    assert not any(w in source for w in ("import requests", "urllib", "http", "import socket"))


def test_unm_check_stops_the_script(make, monkeypatch, capsys):
    real = n1._row
    monkeypatch.setattr(n1, "_row", lambda *a, **k: {**real(*a, **k), "state": "NEG"})
    with pytest.raises(n1.UnmentionedError):
        job.main(make())
    assert last_run()[0]["status"] == "failed" and not Path("run/labels.parquet").exists()


def test_the_test_lock_is_not_touched():
    source = (ROOT / "scripts/t1b1_labels.py").read_text(encoding="utf-8")
    assert "environ" not in source and "CXR_UNLOCK_TEST" not in os.environ


# --- 2.8 fit with Saad's N2 ------------------------------------------------------------------------

def test_n2_reads_with_the_same_sentence_ids(make, world):
    from cxr.paper2.stable_n2 import N2Config, make_reader

    job.main(make())
    n1.configure(ROOT / "configs/shared/n1_synthetic.yaml")
    settings = job.load_config(ROOT / "configs/paper2/n2.yaml", N2Config).settings
    reader = make_reader(settings.model_copy(update={"reader": "n1"}))
    df = c06("run/labels.parquet", world)
    checked = 0
    for study, raw in world.texts.items():
        text = reader.sentences(reader.sections(raw))
        rows = df[(df["study_id"] == study) & (df["state"] != "UNM")]
        for f, ids in zip(rows["finding"], rows["sentence_ids"], strict=True):
            for i in ids:
                assert f in reader.mentions(text[i]), (study, f, i)
                checked += 1
    assert checked > 200
