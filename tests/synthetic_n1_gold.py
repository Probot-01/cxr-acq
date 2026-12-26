"""Invented gold files, reports, C02 and C05 for T1.B2. Nothing here comes from a real record.

The gold labels come from the parts that ``tests.synthetic_n1.random_reports`` chose for each report, never from N1 and
never from ``cxr.shared.n1_gold``. ``GoldWorld.truth`` holds what the reading code must find.

The value lists are those of the real mapping (configs/shared/n1_gold_map.yaml). Only the paths, the documented numbers
and the column names that nobody knows yet are invented, so the tests use the mapping of the real run.
"""

from __future__ import annotations

import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import yaml

from cxr.shared.io import write_table
from tests.synthetic_n1 import ALLOWED, CON, EFF, HEART, NAMES, OPA, PTX, RandomReport, random_reports

ROOT = Path(__file__).resolve().parents[1]
REAL_MAP = ROOT / "configs/shared/n1_gold_map.yaml"
REAL_CONFIG = ROOT / "configs/shared/n1_validation.yaml"
SYNTHETIC_CONFIG = ROOT / "configs/shared/n1_validation_synthetic.yaml"

IMAGENOME_COLUMNS = {"subject": "patient_id", "study": "study_id", "sentence": "row_id", "finding": "label_name",
                     "state": "context", "place": "bbox"}
SENTENCE_COLUMNS = {"study": "study_id", "sentence": "row_id", "section": "section"}
REGION = {"RUZ": "right upper lung zone", "RMZ": "right mid lung zone", "RLZ": "right lower lung zone",
          "RCP": "right costophrenic angle", "LUZ": "left upper lung zone", "LMZ": "left mid lung zone",
          "LLZ": "left lower lung zone", "LCP": "left costophrenic angle", "CS": "cardiac silhouette",
          "right": "right lung", "left": "left lung"}
LOCATION = {"RUZ": "right upper lobe", "RMZ": "right mid lung", "RLZ": "right lower lobe",
            "RCP": "right costophrenic angle", "LUZ": "left upper lobe", "LMZ": "left mid lung",
            "LLZ": "left lower lobe", "LCP": "left costophrenic angle", "CS": "cardiac silhouette",
            "right": "right", "left": "left"}
LABEL = {EFF: ["pleural effusion"], CON: ["consolidation"], "atelectasis": ["atelectasis", "linear/patchy atelectasis"],
         OPA: ["lung opacity", "infiltration"], "pulmonary_oedema": ["pulmonary edema/hazy opacity"],
         PTX: ["pneumothorax"], "nodule_mass": ["mass/nodule (not otherwise specified)"],
         HEART: ["enlarged cardiac silhouette"]}
ENTITY = {EFF: ["pleural effusion", "effusion"], CON: ["consolidation"], "atelectasis": ["atelectasis"],
          OPA: ["opacity"], "pulmonary_oedema": ["pulmonary edema", "edema"], PTX: ["pneumothorax"],
          "nodule_mass": ["nodule", "mass"], HEART: ["cardiomegaly"]}
UNRELATED = "An invented tube is in place."
ODD_PLACE = "invented place"                       # a place that the mapping does not know
ODD_NAME = "invented entity"                       # a finding name that the mapping does not know
MARKS = ("past_hx", "other_source", "assessment_limitations")
RANK = ("UNM", "NEG", "UNC", "POS")


# ---------------------------------------------------------------------------------------------
# single files, also used by the unit tests
# ---------------------------------------------------------------------------------------------

def lunguage_row(study: str, subject: str = "00000001", **values: str) -> dict[str, str]:
    """One row of an invented Lunguage.csv: a certain positive effusion in FINDINGS, unless changed."""
    row = {"subject_id": f"p{subject}", "study_id": f"s{study}", "section": "findings", "sent_idx": "1", "ent_idx": "1",
           "report": "INVENTED REPORT TEXT", "section_report": "INVENTED SECTION TEXT",
           "sent": "INVENTED SENTENCE TEXT", "cat": "pf", "ent": "effusion", "normed_ent": "pleural effusion",
           "dx_status": "positive", "dx_certainty": "definitive", "location": "", "improved": "",
           **dict.fromkeys(MARKS, "")}
    unknown = set(values) - set(row)
    assert not unknown, unknown
    return row | values


def imagenome_row(study: str, subject: str = "00000001", **values: str) -> dict[str, str]:
    """One row of an invented attributes file: an effusion in the right lung, unless changed."""
    row = {"patient_id": subject, "study_id": study, "row_id": "1", "section": "finalreport", "bbox": "right lung",
           "context": "yes", "label_name": "pleural effusion", "sentence": "INVENTED SENTENCE TEXT"}
    unknown = set(values) - set(row)
    assert not unknown, unknown
    return row | values


def write_rows(path: Path, rows: Sequence[Mapping[str, str]], sep: str = ",", drop: Sequence[str] = ()) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).drop(columns=list(drop)).to_csv(path, sep=sep, index=False, lineterminator="\n")
    return path


def invented_map(folder: Path, section_from: str = "column") -> dict:
    """The real mapping with paths below ``folder`` and invented names for the columns that are not documented.
    ``section_from``: "column", "sentences_file" or "absent"."""
    m = yaml.safe_load(REAL_MAP.read_text(encoding="ascii"))
    ima, lung = m["imagenome"], m["lunguage"]
    ima["file"], lung["file"] = str(folder / "attributes.txt"), str(folder / "Lunguage.csv")
    ima["columns"].update(IMAGENOME_COLUMNS, section="section" if section_from == "column" else section_from)
    ima["sentences"] = {"file": str(folder / "sentences.txt"), "separator": "auto", "columns": dict(SENTENCE_COLUMNS)}
    return m


def write_map(m: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(m, sort_keys=False), encoding="ascii")
    return path


# ---------------------------------------------------------------------------------------------
# a whole world of linked files
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GoldWorld:
    """Paths of all files; ``truth``: (gold set, study, finding) -> (state, why set aside or "", marked) for every
    annotated study; ``places``: (gold set, study, finding) -> [(state, zone, side, "both" or ODD_PLACE)]."""

    folder: Path
    map: Path
    studies: Path
    split: Path
    reports: Path
    texts: dict[str, str]
    truth: dict[tuple[str, str, str], tuple[str, str, bool]]
    places: dict[tuple[str, str, str], list[tuple[str, str]]]
    second_studies: list[str]
    out_of_reach: dict[str, str]                   # study -> why no report can be opened

    def config(self, path: Path, **changes) -> str:
        """Write a run config for this world; ``changes`` replace top-level keys, ``rules`` is merged."""
        cfg = yaml.safe_load(SYNTHETIC_CONFIG.read_text(encoding="ascii"))
        cfg |= {"studies": str(self.studies), "split": str(self.split), "report_root": str(self.reports),
                "gold_map": str(self.map), "work_dir": str(path.parent / "work"),
                "out_table": str(path.parent / "synthetic_n1_validation.csv"),
                "out_info": str(path.parent / "synthetic_n1_validation_info.json")}
        cfg["settings"]["zones_file"] = str(ROOT / "configs/shared/zones.yaml")
        cfg["rules"] |= changes.pop("rules", {})
        path.write_text(yaml.safe_dump(cfg | changes), encoding="ascii")
        return str(path)


def _places(finding: str, zones: Mapping[str, bool]) -> list[str]:
    """Drawn zones -> places as an annotator would name them: exact zones, a side, or the whole chest."""
    exact = [z for z, inferred in zones.items() if not inferred]
    if finding == HEART:
        return ["CS"]
    sides = [s for s, letter in (("right", "R"), ("left", "L"))
             if any(z[0] == letter for z, inferred in zones.items() if inferred)]
    return exact + (["both"] if len(sides) == 2 else sides)


def _stated(report: RandomReport) -> dict[str, tuple[str, list[str]]]:
    """finding -> (state, places) for the findings the report speaks about."""
    zones: dict[str, dict[str, bool]] = {}
    states: dict[str, str] = {}
    for (f, z), (state, inferred) in report.labels.items():
        zones.setdefault(f, {})[z] = inferred
        states[f] = state
    return {f: (states[f], _places(f, zones[f])) for f in zones}


def _add_sentence(report: RandomReport, sentence: str) -> RandomReport:
    where = "findings" if report.findings else "impression"
    return replace(report, **{where: (*getattr(report, where), sentence)})


def build_gold_world(folder: str | Path, seed: int = 0, n_imagenome: int = 40, n_lunguage: int = 25,
                     section_from: str = "sentences_file") -> GoldWorld:
    """``n_imagenome`` patients with a first study in the attributes file and a second one only in the sentences file;
    ``n_lunguage`` patients with one to five studies. Three studies are in both gold sets."""
    folder = Path(folder)
    rng = random.Random(f"gold {seed}")
    per_patient = [rng.randint(1, 5) for _ in range(n_lunguage)]
    per_patient[0], per_patient[1] = 1, 5          # always one patient with one study and one with several
    reports = iter(random_reports(seed, sum(per_patient) + 2 * n_imagenome + 10))
    truth: dict = {}
    places: dict = {}
    texts: dict[str, str] = {}
    owner: dict[str, str] = {}                     # raw study id -> raw patient id
    lung, ima, sentences, second = [], [], [], []
    numbers = iter(range(1, 100000))

    def new_study(patient: str) -> str:
        study = f"{50000 + next(numbers):08d}"
        owner[study] = patient
        return study

    def note(gold: str, study: str, f: str, state: str, where: Sequence[str], aside: str = "", marked: bool = False):
        old, old_aside, old_marked = truth.get((gold, study, f), ("UNM", "", False))
        truth[(gold, study, f)] = (max(old, state, key=RANK.index), aside or old_aside, marked or old_marked)
        places.setdefault((gold, study, f), []).extend((state, p) for p in where)

    def lunguage_rows(study: str, report: RandomReport, resolved: str | None) -> None:
        base = {"study": study, "subject": owner[study], "report": report.raw()}
        add = lung.append
        for f, (state, where) in _stated(report).items():
            if f == resolved:
                continue
            marked = rng.random() < 0.1
            odd = f != HEART and rng.random() < 0.05
            where = [ODD_PLACE] if odd else where
            add(lunguage_row(**base, normed_ent=rng.choice(ENTITY[f]), section=rng.choice(["findings", "impression"]),
                             dx_status="negative" if state == "NEG" else "positive",
                             dx_certainty="tentative" if state == "UNC" else "definitive",
                             location=", ".join(LOCATION.get(p, "" if p == "both" else p) for p in where),
                             **({rng.choice(MARKS): "invented mark"} if marked else {})))
            note("lunguage", study, f, state, where, marked=marked)
        if resolved:
            add(lunguage_row(**base, normed_ent=ENTITY[resolved][0], improved="resolved"))
            note("lunguage", study, resolved, "POS", ["both"], aside="resolved")
        add(lunguage_row(**base, normed_ent=ODD_NAME, dx_status="", dx_certainty="", sent=UNRELATED))
        spoken = _stated(report)
        silent = [f for f in ALLOWED if f not in spoken]
        if silent and rng.random() < 0.3:          # the history names a finding that must not count
            add(lunguage_row(**base, normed_ent=ENTITY[rng.choice(silent)][0], section="history"))

    def imagenome_rows(study: str, report: RandomReport) -> None:
        number = iter(range(1, 100))
        subject = owner[study]

        def add(section: str = "finalreport", **values) -> None:
            n = str(next(number))
            ima.append(imagenome_row(study, subject, row_id=n, section=section, sentence=report.raw(), **values))
            sentences.append({"patient_id": subject, "study_id": study, "row_id": n, "section": section,
                              "sentence": report.raw()})

        spoken = _stated(report)
        for f, (state, where) in spoken.items():
            odd = f != HEART and rng.random() < 0.05
            where = [ODD_PLACE] if odd else where
            regions = [r for p in where for r in (("right", "left") if p == "both" else (p,))]
            for r in regions:
                add(label_name=rng.choice(LABEL[f]), context="no" if state == "NEG" else "yes", bbox=REGION.get(r, r))
            gold_state = "NEG" if state == "NEG" else "POS"          # probable counts as true in this gold set
            note("imagenome", study, f, gold_state, regions)
        child = next((f for f in (CON, "atelectasis", "pulmonary_oedema") if spoken.get(f, ("",))[0] in ("POS", "UNC")),
                     None)
        if child and spoken.get(OPA, ("",))[0] != "NEG" and rng.random() < 0.5:   # an added parent (Q5)
            region = rng.choice(["right", "left"])
            add(label_name="lung opacity", context="yes", bbox=REGION[region])
            note("imagenome", study, OPA, "POS", [region])
        if child and truth.get(("imagenome", study, OPA), ("UNM",))[0] == "POS":
            note("imagenome", study, OPA, "POS", [], aside="opacity")
        add(label_name="chest port", context="yes", bbox="svc")
        silent = [f for f in ALLOWED if f not in spoken and f != OPA]
        if silent and rng.random() < 0.3:
            add(section="history", label_name=LABEL[rng.choice(silent)][0], context="yes")

    shared = []
    for i, k in enumerate(per_patient):
        for j in range(k):
            study, report = new_study(f"{1000 + i:08d}"), next(reports)
            silent = [f for f in ALLOWED if f not in _stated(report)]
            resolved = rng.choice(silent) if silent and rng.random() < 0.15 else None
            if resolved:
                report = _add_sentence(report, f"Previously seen {NAMES[resolved][0][0]} has resolved.")
            texts[study] = report.raw()
            lunguage_rows(study, report, resolved)
            if j == 0 and resolved is None and len(shared) < 3:
                shared.append((study, report))
    for i in range(n_imagenome):
        if i < len(shared):
            study, report = shared[i]
        else:
            study, report = new_study(f"{3000 + i:08d}"), next(reports)
            texts[study] = report.raw()
        imagenome_rows(study, report)
        later, report = new_study(owner[study]), next(reports)
        texts[later] = report.raw()
        second.append(later)
        sentences.append({"patient_id": owner[later], "study_id": later, "row_id": "1", "section": "finalreport",
                          "sentence": report.raw()})
    # one study in each gold set whose entries are all about something else: UNM for all eight findings
    for gold, patient in (("lunguage", "00009001"), ("imagenome", "00009002")):
        study = new_study(patient)
        texts[study] = "FINDINGS: An invented tube is in place.\n"
        if gold == "lunguage":
            lung.append(lunguage_row(study, patient, normed_ent=ODD_NAME, dx_status="", dx_certainty=""))
        else:
            ima.append(imagenome_row(study, patient, label_name="chest port", bbox="svc", sentence=UNRELATED))
            sentences.append({"patient_id": patient, "study_id": study, "row_id": "1", "section": "finalreport",
                              "sentence": UNRELATED})
        truth.setdefault((gold, study, EFF), ("UNM", "", False))

    annotated = {(g, s) for g, s, _ in truth} | {("lunguage", r["study_id"][1:]) for r in lung} \
        | {("imagenome", r["study_id"]) for r in ima}
    for g, s in annotated:
        for f in (*ALLOWED, HEART):
            truth.setdefault((g, s, f), ("UNM", "", False))

    # studies whose report cannot be opened: the last three Lunguage studies of the patient who has five
    lost = [s for s in owner if owner[s] == "00001001" and s not in second][-3:]
    reach = dict(zip(lost, ("not in C02", "no report path", "report file missing"), strict=True))
    write_rows(folder / "Lunguage.csv", lung)
    write_rows(folder / "attributes.txt", ima, sep="\t", drop=() if section_from == "column" else ["section"])
    write_rows(folder / "sentences.txt", sentences, sep="\t")
    rows, split = [], {}
    for study, patient in owner.items():
        split[patient] = ("test", True)
        why = reach.get(study)
        path = f"files/{study}.txt"
        if why != "not in C02":
            rows.append((study, patient, None if why == "no report path" else path))
        if why is None:
            (folder / "reports/files").mkdir(parents=True, exist_ok=True)
            (folder / "reports" / path).write_bytes(texts[study].encode())
    for i, part in enumerate(["fit", "val", "test"]):                 # patients outside the gold sets
        study, patient = f"{90001 + i:08d}", f"{8001 + i:08d}"
        rows.append((study, patient, f"files/{study}.txt"))
        split[patient] = (part, False)
        (folder / f"reports/files/{study}.txt").write_text("FINDINGS: Not a gold patient, large mass.\n")
    c02 = pd.DataFrame([{"study_id": f"syn:{s}", "subject_id": f"syn:{p}", "study_datetime": pd.NaT,
                         "order_in_patient": 1, "n_frontal": 1, "report_path": path} for s, p, path in rows])
    c02["study_datetime"] = pd.to_datetime(c02["study_datetime"])
    write_table("studies", c02, folder / "C02_studies.parquet")
    write_table("split", pd.DataFrame([{"subject_id": f"syn:{p}", "split": part, "held_out_benchmark": flag}
                                       for p, (part, flag) in split.items()]), folder / "C05_split.parquet")
    m = invented_map(folder, section_from)
    for gold, table, study in (("imagenome", ima, "study_id"), ("lunguage", lung, "study_id")):
        subject = "patient_id" if gold == "imagenome" else "subject_id"
        m[gold]["documented"] = {"studies": len({r[study] for r in table}), "rows": len(table),
                                 "patients": len({r[subject] for r in table})}
    return GoldWorld(folder, write_map(m, folder / "n1_gold_map.yaml"), folder / "C02_studies.parquet",
                     folder / "C05_split.parquet", folder / "reports", {f"syn:{s}": t for s, t in texts.items()},
                     {(g, f"syn:{s}", f): v for (g, s, f), v in truth.items()},
                     {(g, f"syn:{s}", f): v for (g, s, f), v in places.items()},
                     [f"syn:{s}" for s in second], {f"syn:{s}": why for s, why in reach.items()})


if __name__ == "__main__":                       # python -m tests.synthetic_n1_gold data/interim/t1b2_synthetic
    build_gold_world(sys.argv[1], seed=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
