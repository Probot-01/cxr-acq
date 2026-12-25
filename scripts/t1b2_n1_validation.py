"""T1.B2: validation of the report reader N1 against two expert-annotated gold sets.

Usage: python scripts/t1b2_n1_validation.py [--config configs/shared/n1_validation_synthetic.yaml]

Modes (config key ``mode``):
* check: reads the gold files and the mapping. Shows counts of the gold side and what the mapping does not know. It
  never runs N1 and never opens a report, so it can be repeated before the score (D-T1B2-2, "Changes").
* score: labels the reports of the gold studies with N1 and compares them. One run per round, after a check with the
  same rules, split, code and mapping. Results are written in the last step; before it nothing about a score is shown.

Every gold patient is in the test split. So nothing is opened unless ``include_test: true`` and the test lock is open
(D-T1B2-1); every attempt appears in the unlock log. The screen and the run record show counts and scores only. Local
files in ``<work_dir>/round_N``: ``mapping_misses.csv`` (names from the gold files), ``disagreements.csv`` (with ids),
``decision_entry.md`` and a copy of the results. Run records go to ``<work_dir>/runs``, never to the shared registry.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import Field, model_validator
from t1b1_labels import INVENTED, PROCESSED, _code, _file_sha, _inside, _sha, _write_json, read_one

import cxr.shared.n1_gold as n1_gold
import cxr.shared.n1_validation as v
import cxr.shared.reports_n1 as n1
import cxr.stats.resampling as resampling
from cxr.config import BaseConfig, load_config
from cxr.runs import end_run, start_run
from cxr.shared.contracts import get_contract
from cxr.shared.io import TestLockError, guard_test, read_table, split_hash
from cxr.shared.leakage import LeakageError, check_benchmarks_in_test
from cxr.shared.n1_gold import Gold, GoldError
from cxr.utils import set_seed

ROOT = Path(__file__).resolve().parents[1]
DECISIONS = ROOT / "DECISIONS.md"
RULES_ENTRY = "D-T1B2-2"                               # the entry that holds the rules of the first round
STATES = ("POS", "NEG", "UNC", "UNM")
NO_REPORT = ("not in C02", "no report path", "report file missing")
MARK = "synthetic_"                                    # start of every result file of a synthetic run
LOCAL = "data/interim"                                 # not in git: names from the gold files may be written here


class RoundError(RuntimeError):
    """This run is not allowed in this round (D-T1B2-2, "Changes")."""


class Rules(n1_gold._Strict):
    """The numbers of D-T1B2-2. They have no default, so a missing one is an error."""

    bar: float = Field(gt=0, le=1)
    gate: float = Field(gt=0, le=1)
    min_gold: int = Field(ge=1)
    n_boot: int = Field(ge=1)
    ci: float = Field(gt=0, lt=1)
    list_size: int = Field(ge=1)
    list_per_set: int = Field(ge=1)
    imagenome_unc_is_pos: bool
    opacity_with: list[str]

    @model_validator(mode="after")
    def _possible(self) -> Rules:
        if self.list_per_set > self.list_size:
            raise ValueError("list_per_set is larger than list_size")
        findings = next(c.allowed for c in get_contract("labels_n1").columns if c.name == "finding")
        if wrong := set(self.opacity_with) - set(findings):
            raise ValueError(f"opacity_with: not a finding of C06: {sorted(wrong)}")
        return self


class ValidationConfig(BaseConfig):
    run_type: Literal["real", "synthetic"]
    mode: Literal["check", "score"]
    round: int = Field(ge=1)
    round_entry: str | None
    code_fix_commit: str | None = Field(pattern="^[0-9a-f]{7,40}$")
    rules_signed: bool
    include_test: bool
    studies: str
    split: str
    report_root: str
    gold_map: str
    work_dir: str
    out_table: str
    out_info: str
    rules: Rules
    settings: n1.N1Settings

    @model_validator(mode="after")
    def _real_or_synthetic(self) -> ValidationConfig:
        marked = [Path(p).name.startswith(MARK) for p in (self.out_table, self.out_info)]
        if self.run_type == "synthetic":
            if any(_inside(p, PROCESSED) for p in (self.work_dir, self.out_table, self.out_info)):
                raise ValueError(f"a synthetic run must not write to {PROCESSED}")
            if not all(marked):
                raise ValueError(f"the result files of a synthetic run start with {MARK}")
            return self
        if not _inside(self.work_dir, LOCAL):
            raise ValueError(f"work_dir of a real run must be in {LOCAL}, which git ignores")
        if self.settings.backend == "double":
            raise ValueError("a real run refuses the test double")
        if any(marked):
            raise ValueError(f"the result files of a real run must not start with {MARK}")
        if self.mode == "score" and not self.rules_signed:
            raise ValueError(f"no real score: rules_signed is false. KVS sets it for the real run ({RULES_ENTRY})")
        return self


# ---------------------------------------------------------------------------------------------
# rounds: what may change between two runs
# ---------------------------------------------------------------------------------------------

def round_dir(cfg: ValidationConfig, number: int | None = None) -> Path:
    return Path(cfg.work_dir) / f"round_{number or cfg.round}"


def code_files(cfg: ValidationConfig) -> list[Path]:
    """The files that decide a result, besides the config and the mapping."""
    return [Path(n1.__file__), n1.resolve(cfg.settings.zones_file), Path(n1_gold.__file__), Path(v.__file__),
            Path(__file__), Path(__file__).with_name("t1b1_labels.py"), Path(resampling.__file__)]


def code_version(cfg: ValidationConfig) -> str:
    return _sha(*(_code(p) for p in code_files(cfg)))


def frozen(cfg: ValidationConfig, current_split: str) -> dict:
    """What must stay the same within a round."""
    chexbert = cfg.settings.chexbert
    return {**cfg.rules.model_dump(), "seed": cfg.seed, "backend": cfg.settings.backend,
            "chexbert": chexbert and chexbert.model_dump(exclude={"device", "batch_size"}), "split hash": current_split}


def _history(folder: Path) -> dict | None:
    note = folder / "history.json"
    return json.loads(note.read_text()) if note.exists() else None


def has_results(cfg: ValidationConfig) -> bool:
    """True if the real result file is of this round or a later one, also if the local history is gone (G9)."""
    info = Path(cfg.out_info)
    return cfg.run_type == "real" and info.exists() and json.loads(info.read_text())["round"] >= cfg.round


def open_round(cfg: ValidationConfig, current_split: str) -> dict:
    """The history of this round, or RoundError if this run is not allowed. Opens no gold file and no report."""
    decisions = Path(DECISIONS).read_text(encoding="utf-8")
    if cfg.round > 1:
        entry = cfg.round_entry or ""
        used = {(_history(round_dir(cfg, n)) or {}).get("round_entry") for n in range(2, cfg.round)}
        if (not re.fullmatch(r"D-T1B2-([3-9]|[1-9]\d+)", entry) or entry in used
                or not re.search(rf"(?m)^## {entry}\b", decisions)):
            raise RoundError(f"round {cfg.round} needs its own new entry in DECISIONS.md, named in round_entry")
    now = {"frozen": frozen(cfg, current_split), "code": code_version(cfg)}
    h = _history(round_dir(cfg)) or {"round": cfg.round, "round_entry": cfg.round_entry, "frozen": now["frozen"],
                                     "scored": None, "attempts": []}
    if h["scored"] or has_results(cfg):
        raise RoundError(f"round {cfg.round} has a score: another run needs a new decision entry and a new round")
    if changed := sorted(k for k in now["frozen"] if h["frozen"].get(k) != now["frozen"][k]):
        raise RoundError(f"changed since the first run of round {cfg.round}: {', '.join(changed)}. This needs a new "
                         "decision entry and a new round")
    if h["attempts"] and h["attempts"][-1]["code"] != now["code"]:
        fix = cfg.code_fix_commit
        if not fix:
            raise RoundError("the code changed since the last run: a bug fix that changes no rule needs "
                             "code_fix_commit and a dated note in DECISIONS.md; other changes need a new round")
        if fix in {a["fix"] for a in h["attempts"]}:
            raise RoundError("the code changed again, but code_fix_commit was already used for an earlier change")
        if fix not in decisions:
            raise RoundError("DECISIONS.md has no note that names the commit in code_fix_commit")
    if cfg.mode == "score":
        checks = [a for a in h["attempts"] if a["mode"] == "check" and a["done"]]
        if not checks or (checks[-1]["code"], checks[-1]["map"]) != (now["code"], _file_sha(n1.resolve(cfg.gold_map))):
            raise RoundError("score needs a finished check with the same code and mapping: run mode check first")
    return h


def note_attempt(cfg: ValidationConfig, history: dict, done: bool) -> None:
    """Add this run to the history (``done`` False), or mark it as finished (``done`` True)."""
    if done:
        history["attempts"][-1]["done"] = True
    else:
        history["attempts"].append({
            "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "mode": cfg.mode, "code": code_version(cfg),
            "map": _file_sha(n1.resolve(cfg.gold_map)), "fix": cfg.code_fix_commit, "done": False})
    folder = round_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    _write_json(folder / "history.json", history)


# ---------------------------------------------------------------------------------------------
# tables of the repository
# ---------------------------------------------------------------------------------------------

def refuse_mix(cfg: ValidationConfig, *ids: pd.Series) -> None:
    """Invented ids in a real run, or other ids in a synthetic one, stop the run (G7)."""
    for x in ids:
        invented = x.str.startswith(INVENTED)
        if cfg.run_type == "real" and invented.any():
            raise ValueError("a real run refuses invented ids (they start with syn: or fx:)")
        if cfg.run_type == "synthetic" and not invented.all():
            raise ValueError("a synthetic run refuses ids that are not invented")


def check_patients(gold: Gold, split: pd.DataFrame) -> None:
    """Every gold patient must be in test and flagged. The message holds counts, never ids (G2)."""
    if problems := check_benchmarks_in_test(split, gold.studies["subject_id"]):
        raise LeakageError(f"{gold.name}: " + "; ".join(p.split(", e.g.")[0] for p in problems))


def find_reports(gold: Gold, studies: pd.DataFrame, root: Path) -> pd.Series:
    """study_id -> "" if a report file is there, else why not. Looks for the files, opens none."""
    known = studies.set_index("study_id")
    of = gold.studies.set_index("study_id")["subject_id"]
    here = of.index.intersection(known.index)
    if wrong := int((known.loc[here, "subject_id"] != of[here]).sum()):
        raise GoldError(f"{gold.name}: {wrong} studies belong to another patient in C02")

    def why(study: str) -> str:
        if study not in known.index:
            return "not in C02"
        path = known.at[study, "report_path"]
        if path is None or pd.isna(path):
            return "no report path"
        return "" if (root / path).is_file() else "report file missing"
    return pd.Series({s: why(s) for s in of.index}, dtype=object)


# ---------------------------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------------------------

def summarise(gold: Gold, reports: pd.Series, spec: n1_gold.GoldSpec, rules: Rules, pairs: dict) -> dict:
    """Counts of one gold set. The counts per finding and zone use only studies whose report file is there."""
    usable = set(reports.index[reports == ""])
    states = n1_gold.study_states(gold, list(pairs), rules.opacity_with)
    states = states[states["study_id"].isin(usable)]
    zones = n1_gold.zone_states(gold, pairs, rules.opacity_with)
    zones = zones[zones["study_id"].isin(usable)]
    wrong_zone = n1_gold.invalid_zone_entries(gold, pairs)
    findings = {}
    for f, t in states.groupby("finding", sort=False):
        kept, z = t[t["aside"] == ""], zones[zones["finding"] == f]
        row: dict = {s: {"studies": int((kept["state"] == s).sum()),
                         "patients": int(kept.loc[kept["state"] == s, "subject_id"].nunique())} for s in STATES}
        findings[f] = row | {
            "set aside": int((t["aside"] != "").sum()), "marked": int(kept["marked"].sum()),
            "enough gold": all(row[s]["studies"] >= rules.min_gold for s in v.BAR),
            "zones scored": int(z["scored"].sum()), "zones set aside": int((z["aside"] != "").sum()),
            "zones not scored": int((~z["scored"] & (z["aside"] == "")).sum()),
            "zone states": {s: int((z["state"] == s).sum()) for s in STATES},
            "entries at a zone that is not valid": wrong_zone.get(f, 0)}
    return {
        "documented": spec.documented.model_dump(), "rows": gold.counts, "sections known": gold.sections_known,
        "studies": {"annotated": len(gold.studies), "patients": int(gold.studies["subject_id"].nunique()),
                    **{k: int((reports == k).sum()) for k in NO_REPORT}},
        "names the mapping does not know": {k: len(g) for k, g in gold.missed.groupby("kind")},
        "findings": findings}


def write_misses(cfg: ValidationConfig, tables: Iterable[tuple[str, pd.DataFrame]]) -> Path:
    """Names from the gold files that the mapping does not know, and where the names of other findings occur ("other
    finding"). For KVS, on this machine only."""
    path = round_dir(cfg) / "mapping_misses.csv"
    parts = [t.assign(gold_set=name) for name, t in tables if len(t)]
    t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    t.reindex(columns=["gold_set", "kind", "name", "place", "n"]).to_csv(path, index=False, lineterminator="\n")
    return path


def _against(n: int, documented: int | None) -> str:
    if documented is None:
        return f"{n} (not documented)"
    return f"{n} (documented {documented}: {'same' if n == documented else 'DIFFERENT'})"


def report(cfg: ValidationConfig, m: dict, status: str) -> None:
    """Print the counts of ``check``. No ids, no names from the gold files."""
    print(f"T1.B2 check, round {cfg.round}, {cfg.run_type} data. Mapping: {status}.")
    print("Counts of the gold side only, made without N1 and without opening a report.")
    for name, g in m["gold"].items():
        d, s, rows = g["documented"], g["studies"], g["rows"]
        print(f"\n{name}: studies {_against(s['annotated'], d['studies'])}, "
              f"patients {_against(s['patients'], d['patients'])}, rows {_against(rows['rows'], d['rows'])}")
        for k, n in rows.items():
            if k not in ("rows", "studies", "patients"):
                print(f"  {n:>6}  {k}")
        if not g["sections known"]:
            print("  the files have no sections, so entries from the history cannot be left out")
        print("  studies left out below: " + ", ".join(f"{k} {s[k]}" for k in NO_REPORT))
        unknown = g["names the mapping does not know"]
        print("  different names the mapping does not know: "
              + (", ".join(f"{k} {n}" for k, n in unknown.items()) or "none"))
        table = pd.DataFrame([{
            "finding": f, **{s: f"{r[s]['studies']} ({r[s]['patients']})" for s in STATES}, "set aside": r["set aside"],
            "marked": r["marked"], "enough gold": "yes" if r["enough gold"] else "NO",
            "zones scored": r["zones scored"], "zones not scored": r["zones not scored"]}
            for f, r in g["findings"].items()])
        print("  studies (patients) for each gold state:")
        print("  " + table.to_string(index=False).replace("\n", "\n  "))
    print(f"\nNames the mapping does not know, and other findings by place: {m['misses']} "
          "(local file, do not commit or send it)")


# ---------------------------------------------------------------------------------------------
# both modes
# ---------------------------------------------------------------------------------------------

def valid_pairs(cfg: ValidationConfig) -> dict[str, list[str]]:
    """finding -> valid zones, from the file itself, because ``check`` must not touch N1."""
    return yaml.safe_load(n1.resolve(cfg.settings.zones_file).read_text(encoding="ascii"))["valid_pairs"]


def read_gold_sets(cfg: ValidationConfig, split: pd.DataFrame, studies: pd.DataFrame,
                   m: dict) -> dict[str, tuple[Gold, pd.Series]]:
    """name -> (gold set, reports as in ``find_reports``). Fills ``m`` with the counts of the gold side."""
    gold_map = n1_gold.load_map(n1.resolve(cfg.gold_map))
    out, missed = {}, []
    m["map_status"], m["gold"] = gold_map.status, {}
    for name, spec in gold_map.specs().items():
        try:
            gold = n1_gold.read_gold(name, gold_map, "mimic" if cfg.run_type == "real" else "syn")
        except GoldError as e:
            if e.details is not None:
                print(f"{name}: stopped. Names from the file: {write_misses(cfg, [(name, e.details)])}")
            raise
        check_patients(gold, split)
        reports = find_reports(gold, studies, Path(cfg.report_root))
        m["gold"][name] = summarise(gold, reports, spec, cfg.rules, valid_pairs(cfg))
        missed += [(name, gold.missed), (name, gold.other.rename(columns={"finding": "name"}).assign(
            kind="other finding"))]
        out[name] = (gold, reports)
    m["misses"] = write_misses(cfg, missed).as_posix()
    return out


# ---------------------------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------------------------

def compare(cfg: ValidationConfig, sets: Mapping[str, tuple[Gold, pd.Series]], labels: v.N1Labels,
            m: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(metric table, list of disagreements) of both gold sets. Adds the counts of N1's side to ``m``."""
    rules, pairs = cfg.rules, valid_pairs(cfg)
    tables, cases, zones = [], {}, {}
    for name, (gold, _) in sets.items():
        subjects = gold.studies.set_index("study_id")["subject_id"]
        cases[name] = v.study_cases(n1_gold.study_states(gold, list(pairs), rules.opacity_with), labels.rows)
        zones[name] = v.zone_cases(n1_gold.zone_states(gold, pairs, rules.opacity_with), subjects, labels.rows)
        patients = sorted(set(cases[name]["subject_id"]))
        t = v.metric_table(name, cases[name], zones[name], patients,
                           resampling.cluster_weights(np.array(patients, dtype=object), rules.n_boot, cfg.seed),
                           unc_is_pos=rules.imagenome_unc_is_pos, min_gold=rules.min_gold, bar=rules.bar, ci=rules.ci)
        lost = {f: sum(n for (s, g), n in labels.lost.items() if g == f and s in subjects.index) for f in pairs}
        t["lost_mentions"] = t["finding"].map(lost).where((t["level"] == "study") & (t["rules"] == "bar"))
        tables.append(t)
        reasons = pd.Series({s: r for s, r in labels.no_report.items() if s in subjects.index}, dtype=object)
        m["gold"][name]["studies"] |= {"scored": cases[name]["study_id"].nunique(), "patients scored": len(patients),
                                       "report not readable": reasons.value_counts().to_dict()}
    listed = v.disagreements(cases, zones, labels.rows, unc_is_pos=rules.imagenome_unc_is_pos, size=rules.list_size,
                             per_set=rules.list_per_set)
    return pd.concat(tables, ignore_index=True), listed


def run_score(cfg: ValidationConfig, sets: Mapping[str, tuple[Gold, pd.Series]], studies: pd.DataFrame, config: str,
              m: dict) -> dict[Path, str]:
    """Label the reports, compare, and fill ``m``. Returns every result file as text; nothing is written or shown."""
    n1.configure(Path(config).resolve())
    b = n1.backend()
    m["backend"] = {"name": b.name, "version": b.version, "status": b.status}
    usable = {s for _, reports in sets.values() for s in reports.index[reports == ""]}
    wanted = studies[studies["study_id"].isin(usable)].sort_values("study_id")
    labels = v.label_gold_studies(wanted, lambda path: read_one(Path(cfg.report_root), path))
    table, listed = compare(cfg, sets, labels, m)
    m |= {"statement": v.STATEMENT, "rules": cfg.rules.model_dump(), "seed": cfg.seed,
          "sha256": {p.name: _sha(_code(p)) for p in code_files(cfg)}
          | {n1.resolve(cfg.gold_map).name: _file_sha(n1.resolve(cfg.gold_map))},
          "proposal": v.propose(table), "gate": v.gate(table, cfg.rules.gate),
          "disagreements": {"listed": len(listed), "by gold set": listed["gold_set"].value_counts().to_dict()}}
    text = v.decision_text(table, m | {"bar": cfg.rules.bar, "gate": cfg.rules.gate, "ci": cfg.rules.ci})
    csv = table.to_csv(index=False, lineterminator="\n", float_format="%.6g")
    info = json.dumps(m, indent=1, sort_keys=True)
    folder = round_dir(cfg)
    m["table"] = table                                 # for the summary on the screen only
    return {folder / "disagreements.csv": listed.to_csv(index=False, lineterminator="\n"),
            folder / "decision_entry.md": text,
            folder / Path(cfg.out_table).name: csv, folder / Path(cfg.out_info).name: info,
            Path(cfg.out_table): csv, Path(cfg.out_info): info}


def publish(cfg: ValidationConfig, history: dict, files: Mapping[Path, str]) -> None:
    """Last step of ``score``: write the local files under a temporary name, close the round, give them their names, and
    only then write outside the local folder. A stop before the round is closed leaves no result, so the run may be
    repeated (D-T1B2-1); after that the results are in the local folder."""
    local = [p for p in files if p.parent == round_dir(cfg)]
    for p in local:
        p.with_name(p.name + ".tmp").write_text(files[p], encoding="utf-8", newline="\n")
    history["scored"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    note_attempt(cfg, history, done=True)
    for p in local:
        os.replace(p.with_name(p.name + ".tmp"), p)
    for p in files.keys() - set(local):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(files[p], encoding="utf-8", newline="\n")


def report_scores(cfg: ValidationConfig, m: dict, table: pd.DataFrame) -> None:
    """Print the result. No ids, no names from the gold files, no text."""
    b, g = m["backend"], m["gate"]
    print(f"T1.B2 score, round {cfg.round}, {cfg.run_type} data. Backend: {b['name']} {b['version']} ({b['status']}). "
          f"Mapping: {m['map_status']}.")
    print(m["statement"])
    t = table[(table["level"] == "study") & (table["rules"] == "bar")]
    for name, s in ((k, x["studies"]) for k, x in m["gold"].items()):
        print(f"\n{name}: {s['scored']} of {s['annotated']} annotated studies scored, {s['patients scored']} patients. "
              + ", ".join(f"{k} {n}" for k, n in ({k: s[k] for k in NO_REPORT} | s["report not readable"]).items()))
        rows = m["gold"][name]["rows"]
        print("  entries that read as UNM and count against N1: "
              + ", ".join(f"{rows[k]} {k.removeprefix('entries ')}" for k in
                          ("entries in an unknown section", "entries with an unknown finding name")))
        rows = [{"finding": r["finding"], "macro-F1": v.shown(r), "result": r["result"],
                 **({"NEG read as UNM": f"{r['neg_as_unm']:.3f}", "UNM read as NEG": f"{r['unm_as_neg']:.3f}",
                     "POS/NEG/UNM": f"{r['pos']:.0f}/{r['neg']:.0f}/{r['unm']:.0f}", "UNC": f"{r['unc']:.0f}",
                     "set aside": f"{r['set_aside']:.0f}", "lost": f"{r['lost_mentions']:.0f}"}
                    if r["finding"] != v.ALL else {})} for r in t[t["gold_set"] == name].to_dict("records")]
        print("  " + pd.DataFrame(rows).fillna("").to_string(index=False).replace("\n", "\n  "))
    print("\nProposal for the finding list (not a decision; KVS and Saad decide):")
    for f, p in m["proposal"].items():
        print(f"  {f}: {p}")
    print(f"Gate G-P1, lower gold set, at least {g['wanted']}: "
          + (f"{'reached' if g['reached'] else 'NOT reached'} ({g['value']:.3f}, {g['gold_set']})"
             if g["value"] is not None else "no value")
          + (f"; without enough gold: {', '.join(g['without_enough_gold'])}" if g["without_enough_gold"] else ""))
    print(f"Results: {cfg.out_table}, {cfg.out_info}. Local, with ids, do not commit or send: "
          f"{(round_dir(cfg) / 'disagreements.csv').as_posix()}")


def main(config: str) -> dict:
    cfg = load_config(config, ValidationConfig)
    if not cfg.include_test:
        raise TestLockError("T1.B2 reads gold patients of the test split: it needs include_test: true (D-T1B2-1)")
    guard_test(f"T1.B2 {cfg.mode}, round {cfg.round}, {cfg.run_type}")
    set_seed(cfg.seed)
    split = read_table("split", cfg.split)
    refuse_mix(cfg, split["subject_id"])
    h = split_hash(split)
    history = open_round(cfg, h)
    studies = read_table("studies", cfg.studies, split_df=split, allow_test=cfg.include_test)
    refuse_mix(cfg, studies["study_id"], studies["subject_id"])
    note_attempt(cfg, history, done=False)
    run = start_run(cfg.model_dump(), cfg.paper, cfg.experiment, cfg.seed, split_hash=h,
                    runs_dir=Path(cfg.work_dir) / "runs")
    known = {"mode": cfg.mode, "run_type": cfg.run_type, "round": cfg.round, "split_hash": h,
             "code": history["attempts"][-1]["code"], "map": history["attempts"][-1]["map"]}
    m: dict = dict(known)
    table = None
    try:
        sets = read_gold_sets(cfg, split, studies, m)
        if cfg.mode == "score":
            files = run_score(cfg, sets, studies, config, m)
            table = m.pop("table")
            publish(cfg, history, files)
        else:
            note_attempt(cfg, history, done=True)
        end_run(run, m)
    except BaseException as e:                       # also a stop by hand; the message may not be repeated here
        end_run(run, known | {"error": type(e).__name__}, status="failed")
        raise
    if table is None:
        report(cfg, m, m["map_status"])
    else:
        report_scores(cfg, m, table)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shared/n1_validation_synthetic.yaml")
    main(ap.parse_args().config)
