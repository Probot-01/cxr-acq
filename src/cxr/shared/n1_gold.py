"""The two expert-annotated gold sets of T1.B2, read through a mapping file (configs/shared/n1_gold_map.yaml).

Input: a gold file of Chest ImaGenome or Lunguage. Output: the gold state (POS, NEG, UNC, UNM) of every annotated study
for each finding, and for each valid zone. This module knows nothing about N1, so a run that uses only this module
cannot show how N1 performs.

Rules (DECISIONS.md, D-T1B2-1 and D-T1B2-2):
* only the columns named in the mapping are loaded, never report text;
* what the mapping does not know is counted and listed, never dropped silently;
* messages hold counts, never ids, names or text. ``GoldError.details`` holds the names for a local file;
* a finding without an entry in an annotated study is UNM, never NEG.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cxr.shared.benchmarks import normalise_subject
from cxr.shared.contracts import get_contract

STATE_ORDER = ("UNM", "NEG", "UNC", "POS")            # later beats earlier, as in N1
RANK = {s: i for i, s in enumerate(STATE_ORDER)}
AREAS = {"right": "R", "left": "L", "both": "RL"}     # places that hold several zones
UNKNOWN = "unknown"
ABSENT, FROM_SENTENCES = "absent", "sentences_file"   # special values for the section column
SEPARATORS = {"tab": "\t", "comma": ","}
ALWAYS_TEXT = {"sent", "report", "section_report", "sentence"}
LETTER = {"subject": "p", "study": "s"}
ADDS_OPACITY = "imagenome"                            # the only gold set with the lung opacity rule (Q5)


class GoldError(ValueError):
    """The gold files and the mapping do not fit together. ``details`` (kind, name, n) is for a local file only."""

    def __init__(self, message: str, details: pd.DataFrame | None = None):
        super().__init__(message)
        self.details = details


# ---------------------------------------------------------------------------------------------
# mapping
# ---------------------------------------------------------------------------------------------

def _norm(value: object) -> str:
    return " ".join(str(value).lower().split())


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Documented(_Strict):
    studies: int | None
    patients: int | None
    rows: int | None


class SentenceColumns(_Strict):
    study: str | None
    sentence: str | None
    section: str | None


class SentenceFile(_Strict):
    file: str
    separator: Literal["auto", "tab", "comma"]
    columns: SentenceColumns


class Columns(_Strict):
    subject: str | None
    study: str | None
    section: str | None
    finding: str | None
    state: str | None
    place: str | None
    sentence: str | None = None
    certainty: str | None = None
    change: str | None = None
    marks: list[str] = []

    def named(self) -> list[str]:
        """Every column name that is filled in."""
        return [c for c in (*self.model_dump(exclude={"marks"}).values(), *self.marks) if c]


class Sections(_Strict):
    use: list[str]
    leave_out: list[str]


class Certainty(_Strict):
    certain: list[str]
    uncertain: list[str]


def _one_meaning(groups: Mapping[str, Iterable[str]], what: str) -> None:
    """Raise if a name is in two groups that exclude each other."""
    seen = Counter(n for names in groups.values() for n in {_norm(x) for x in names})
    if twice := sorted(n for n, k in seen.items() if k > 1):
        raise ValueError(f"{what}: more than one meaning for {twice}")


class GoldSpec(_Strict):
    """How one gold file is read. Names are compared in lower case with single spaces."""

    file: str
    separator: Literal["auto", "tab", "comma"]
    documented: Documented
    columns: Columns
    sentences: SentenceFile | None = None
    sections: Sections
    states: dict[Literal["POS", "NEG"], list[str]]
    certainty: Certainty | None = None
    resolved: list[str] = []
    findings: dict[str, list[str]]
    other_findings: list[str]
    places: dict[str, list[str]]

    @model_validator(mode="after")
    def _consistent(self) -> GoldSpec:
        allowed = {c.name: set(c.allowed or ()) for c in get_contract("labels_n1").columns}
        if wrong := set(self.findings) - allowed["finding"]:
            raise ValueError(f"not a finding of C06: {sorted(wrong)}")
        if wrong := set(self.places) - allowed["zone"] - {*AREAS, UNKNOWN}:
            raise ValueError(f"not a zone of C06 and not an area: {sorted(wrong)}")
        _one_meaning(self.sections.model_dump(), "sections")
        _one_meaning(self.states, "states")
        if self.certainty:
            _one_meaning(self.certainty.model_dump(), "certainty")
        _one_meaning({"a finding": {n for names in self.findings.values() for n in names},
                      "other_findings": self.other_findings}, "findings")
        zones = {n for z, names in self.places.items() if z in allowed["zone"] for n in names}
        _one_meaning({"a zone": zones, **{a: self.places.get(a, []) for a in (*AREAS, UNKNOWN)}}, "places")
        only_section = self.columns.model_dump(exclude={"section", "marks"}).values()
        if {ABSENT, FROM_SENTENCES} & set(only_section):
            raise ValueError(f"only the section can be {ABSENT} or {FROM_SENTENCES}")
        if self.columns.section == FROM_SENTENCES and self.sentences is None:
            raise ValueError("a sentences file is needed for its sections")
        return self


class GoldMap(_Strict):
    status: str = Field(min_length=1)
    empty_values: list[str]
    not_marked: list[str]                             # in mark columns only: "no" is also a state
    text_columns: list[str]
    imagenome: GoldSpec
    lunguage: GoldSpec

    @model_validator(mode="after")
    def _no_text(self) -> GoldMap:
        text = {_norm(c) for c in self.text_columns}
        if missing := ALWAYS_TEXT - text:
            raise ValueError(f"text_columns must hold {sorted(missing)}")
        for name, spec in self.specs().items():
            used = spec.columns.named()
            if spec.sentences:
                used += [c for c in spec.sentences.columns.model_dump().values() if c]
            if wrong := sorted(c for c in used if _norm(c) in text):
                raise ValueError(f"{name}: {wrong} holds report text and is never loaded")
        return self

    def specs(self) -> dict[str, GoldSpec]:
        return {"imagenome": self.imagenome, "lunguage": self.lunguage}


def load_map(path: str | Path) -> GoldMap:
    return GoldMap.model_validate(yaml.safe_load(Path(path).read_text(encoding="ascii")))


# ---------------------------------------------------------------------------------------------
# ids
# ---------------------------------------------------------------------------------------------

def repo_id(raw: object, kind: str, source: str) -> str:
    """Raw patient or study id of a gold file -> repository id, for example "mimic:" and eight digits.

    ``kind`` is "subject" or "study". A leading p (patient) or s (study), spaces and a trailing ".0" are accepted;
    anything else raises ValueError. The message never holds the id.
    """
    s = str(raw).strip().lower().removeprefix(LETTER.get(kind, "?"))
    try:
        if kind not in LETTER or not s[:1].isdigit():
            raise ValueError
        return f"{source}:{normalise_subject(s)}"
    except ValueError:
        raise ValueError(f"not a {kind} id: expected eight digits") from None


def _ids(raw: pd.Series, kind: str, source: str, gold: str) -> pd.Series:
    known, wrong = {}, 0
    for r in raw.unique():
        try:
            known[r] = repo_id(r, kind, source)
        except ValueError:
            wrong += 1
    if wrong:
        raise GoldError(f"{gold}: {wrong} different {kind} ids are not eight digits")
    return raw.map(known)


# ---------------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Gold:
    """One gold set.

    ``studies``: study_id, subject_id of every annotated study, taken before anything is filtered (R5).
    ``entries``: study_id, finding, state (POS, NEG, UNC), places (zones, areas or "unknown"), resolved, marked.
    ``counts``: what happened to the rows. ``missed``: kind, name, n of everything the mapping does not know; names from
    the file, so for a local file only. ``other``: finding, place, n of the known names that are none of the 8 findings,
    for the same local file. ``sections_known`` is False if the files have no usable sections.
    """

    name: str
    studies: pd.DataFrame
    entries: pd.DataFrame
    counts: dict[str, int]
    missed: pd.DataFrame
    other: pd.DataFrame
    sections_known: bool


def _details(kind: str, names: Iterable[str]) -> pd.DataFrame:
    n = Counter(names)
    return pd.DataFrame([(kind, k, v) for k, v in sorted(n.items(), key=lambda x: (-x[1], x[0]))],
                        columns=["kind", "name", "n"])


def _read_columns(path: str, separator: str, wanted: Mapping[str, str | None], gold: str) -> pd.DataFrame:
    """The wanted columns (role -> column name) as text, named by role. Stops if one is not filled in or missing."""
    if not Path(path).is_file():
        raise GoldError(f"{gold}: gold file not found")
    with Path(path).open(encoding="utf-8-sig", errors="replace", newline="") as f:
        header = f.readline()
    sep = SEPARATORS.get(separator) or ("\t" if "\t" in header else ",")
    how = {"sep": sep, "dtype": str, "keep_default_na": False, "encoding": "utf-8-sig", "encoding_errors": "replace"}
    found = [str(c) for c in pd.read_csv(path, nrows=0, **how).columns]
    for problem, roles in (("columns are not filled in the mapping", [r for r, c in wanted.items() if not c]),
                           ("columns are not in the file", [r for r, c in wanted.items() if c and c not in found])):
        if roles:
            raise GoldError(f"{gold}: {len(roles)} {problem}: {', '.join(roles)}",
                            _details("column in the file", found))
    t = pd.read_csv(path, usecols=sorted(set(wanted.values())), **how)
    return pd.DataFrame({role: t[c] for role, c in wanted.items()})


def _sentence_key(ids: pd.Series) -> pd.Series:
    return ids.str.strip().str.removesuffix(".0")


def _sections_from_sentences(t: pd.DataFrame, spec: GoldSpec, source: str, gold: str) -> pd.Series:
    """The section of every entry, looked up by study and sentence id. Studies that are only in the sentences file are
    ignored. Stops unless every entry matches exactly one sentence."""
    c = spec.sentences.columns
    s = _read_columns(spec.sentences.file, spec.sentences.separator, c.model_dump(), f"{gold} sentences file")
    s["study"] = _ids(s["study"], "study", source, f"{gold} sentences file")
    s["sentence"] = _sentence_key(s["sentence"])
    keys = pd.MultiIndex.from_arrays([t["study"], _sentence_key(t["sentence"])])
    matches = s.groupby(["study", "sentence"]).size().reindex(keys, fill_value=0)
    if wrong := int((matches != 1).sum()):
        raise GoldError(f"{gold}: {wrong} of {len(t)} entries do not match exactly one sentence of the sentences file")
    return s.drop_duplicates(["study", "sentence"]).set_index(["study", "sentence"])["section"].reindex(keys).set_axis(
        t.index)


def _lookup(groups: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """name -> the groups it belongs to."""
    out: dict[str, tuple[str, ...]] = {}
    for group, names in groups.items():
        for n in names:
            out[_norm(n)] = (*out.get(_norm(n), ()), group)
    return out


def _place_parts(text: str, known: Mapping[str, tuple]) -> list[str]:
    """The places named in one cell: the whole text if the mapping knows it, else its parts between commas."""
    return [text] if text in known else [p for p in (x.strip() for x in text.split(",")) if p] or [""]


def _by_place(t: pd.DataFrame, known: Mapping[str, tuple]) -> pd.DataFrame:
    """finding, place, n: how often each finding name occurs at each place."""
    n = Counter((f, p or "(no place)") for f, text in zip(t["finding"], t["place"], strict=True)
                for p in _place_parts(text, known))
    return pd.DataFrame([(*k, v) for k, v in sorted(n.items(), key=lambda x: (-x[1], x[0]))],
                        columns=["finding", "place", "n"])


def _states(t: pd.DataFrame, spec: GoldSpec, gold: str) -> pd.Series:
    """POS, NEG or UNC for each row. A value that the mapping does not know stops the run."""
    of_state = _lookup(spec.states)
    state = t["state"].map(lambda v: of_state.get(v, (None,))[0])
    wrong = [t.loc[state.isna(), "state"]]
    if spec.certainty:
        of_certainty = _lookup(spec.certainty.model_dump())
        certainty = t["certainty"].map(lambda v: of_certainty.get(v, (None,))[0])
        wrong.append(t.loc[certainty.isna(), "certainty"])
        state = state.where(certainty != "uncertain", "UNC")
    values = pd.concat(wrong)
    if len(values):
        raise GoldError(f"{gold}: {len(values)} entries of the 8 findings have a state or certainty that the mapping "
                        f"does not know ({values.nunique()} different values)", _details("state or certainty", values))
    return state


def read_gold(name: str, gold_map: GoldMap, source: str) -> Gold:
    """Read one gold set. ``source`` is the prefix of the repository ids ("mimic" for the real files)."""
    spec = gold_map.specs()[name]
    c = spec.columns
    wanted = {r: getattr(c, r) for r in ("subject", "study", "finding", "state", "place")}
    if c.section not in (ABSENT, FROM_SENTENCES):
        wanted["section"] = c.section
    if c.section == FROM_SENTENCES:
        wanted["sentence"] = c.sentence
    if spec.certainty:
        wanted["certainty"] = c.certainty
    if spec.resolved:
        wanted["change"] = c.change
    wanted |= {f"mark {m}": m for m in c.marks}
    t = _read_columns(spec.file, spec.separator, wanted, name)

    t["subject"], t["study"] = _ids(t["subject"], "subject", source, name), _ids(t["study"], "study", source, name)
    studies = t[["study", "subject"]].drop_duplicates().rename(columns={"study": "study_id", "subject": "subject_id"})
    if wrong := int(studies["study_id"].duplicated().sum()):
        raise GoldError(f"{name}: {wrong} studies belong to more than one patient")
    if c.section == FROM_SENTENCES:
        t["section"] = _sections_from_sentences(t, spec, source, name)
    empty = {_norm(v) for v in gold_map.empty_values}
    for col in t.columns.difference(["subject", "study", "sentence"]):
        t[col] = t[col].map({v: "" if _norm(v) in empty else _norm(v) for v in t[col].unique()})

    counts = {"rows": len(t), "studies": len(studies), "patients": studies["subject_id"].nunique()}
    missed = []
    if c.section != ABSENT:                            # 1. sections
        use, leave_out = ({_norm(x) for x in names} for names in (spec.sections.use, spec.sections.leave_out))
        strange = t[~t["section"].isin(use | leave_out)]
        counts["entries left out by section"] = int(t["section"].isin(leave_out).sum())
        counts["entries in an unknown section"] = len(strange)
        missed.append(_details("section", strange["section"]))
        t = t[t["section"].isin(use)]
    else:
        counts |= {"entries left out by section": 0, "entries in an unknown section": 0}
    of_finding, other = _lookup(spec.findings), {_norm(x) for x in spec.other_findings}      # 2. findings
    ours = t["finding"].isin(of_finding)
    strange = t[~ours & ~t["finding"].isin(other)]
    counts["entries with an unknown finding name"] = len(strange)
    of_place = _lookup(spec.places)
    others = t[t["finding"].isin(other)]
    counts["entries of other findings"] = len(others)
    missed.append(_details("finding", strange["finding"]))
    t = t[ours].copy()
    counts["rows of the 8 findings"] = len(t)

    t["state"] = _states(t, spec, name)                # 3. states, changes and marks
    t["resolved"] = False
    if spec.resolved:
        gone = {_norm(x) for x in spec.resolved}
        t["resolved"] = t["change"].isin(gone)
        missed.append(_details("change", t.loc[(t["state"] == "POS") & ~t["resolved"] & (t["change"] != ""), "change"]))
    t["marked"], no_mark = False, {"", *(_norm(x) for x in gold_map.not_marked)}
    for m in c.marks:
        marked = ~t[f"mark {m}"].isin(no_mark)
        counts[f"entries marked {m}"] = int(marked.sum())
        t["marked"] |= marked

    places, strange_places, n_strange = {}, [], 0      # 4. places
    for text, n in t["place"].value_counts(sort=False).items():
        parts = _place_parts(text, of_place)
        places[text] = tuple(dict.fromkeys(code for p in parts for code in
                                           (("both",) if p == "" else of_place.get(p, (UNKNOWN,)))))
        if strange := [p for p in parts if p and p not in of_place]:
            strange_places += strange * n
            n_strange += n
    missed.append(_details("place", strange_places))
    counts["entries with an unknown place"] = n_strange
    t["places"] = t["place"].map(places)

    t["finding"] = t["finding"].map(of_finding)        # 5. one row per finding: a name can mean two
    t = t.explode("finding").rename(columns={"study": "study_id"})
    counts["entries of the 8 findings"] = len(t)
    return Gold(name, studies.sort_values("study_id").reset_index(drop=True),
                t[["study_id", "finding", "state", "places", "resolved", "marked"]].reset_index(drop=True), counts,
                pd.concat(missed, ignore_index=True), _by_place(others, of_place), c.section != ABSENT)


# ---------------------------------------------------------------------------------------------
# states
# ---------------------------------------------------------------------------------------------

def study_states(gold: Gold, findings: Sequence[str], opacity_with: Sequence[str] = ()) -> pd.DataFrame:
    """One row per annotated study and finding: study_id, subject_id, finding, state, aside, marked.

    ``state`` is the strongest entry, whatever its place; UNM without an entry. ``aside`` says why a case is left out of
    the bar: "resolved" (positive, but every positive entry is resolved; Q4), "opacity" (lung opacity present together
    with a finding of ``opacity_with``; Q5; ImaGenome only, whatever is passed) or "". ``marked``: an entry is marked as
    past history, other source or assessment limitation.
    """
    e = gold.entries.assign(rank=gold.entries["state"].map(RANK),
                            still=(gold.entries["state"] == "POS") & ~gold.entries["resolved"].astype(bool))
    g = e.groupby(["study_id", "finding"]).agg(rank=("rank", "max"), still=("still", "any"), marked=("marked", "any"))
    every = pd.MultiIndex.from_product([gold.studies["study_id"], findings], names=["study_id", "finding"])
    t = g.reindex(every)
    t["state"] = [STATE_ORDER[int(r)] if r == r else "UNM" for r in t["rank"]]
    t["marked"] = t["marked"].eq(True)
    t["aside"] = ""
    pos = t["state"] == "POS"
    t.loc[pos & ~t["still"].eq(True), "aside"] = "resolved"
    t = t.reset_index()
    if gold.name == ADDS_OPACITY:
        pos = t["state"] == "POS"
        with_other = set(t.loc[pos & t["finding"].isin(opacity_with), "study_id"])
        t.loc[pos & (t["finding"] == "lung_opacity") & t["study_id"].isin(with_other), "aside"] = "opacity"
    t = t.merge(gold.studies, on="study_id", how="left")
    return t[["study_id", "subject_id", "finding", "state", "aside", "marked"]]


def _covers(place: str, zone: str) -> bool:
    return zone[0] in AREAS.get(place, "")


def _zone_state(entries: Sequence[tuple[str, Sequence[str]]], zone: str, only_zone: bool) -> str | None:
    """Gold state of one zone, or None if it cannot be scored. ``entries``: (state, places) of one study and finding.

    Clear: an exact zone with any state, and NEG for an area. Unclear: POS or UNC for an area, and any state at an
    unknown place. If an unclear entry is stronger than every clear one, nobody knows the state of this zone.
    """
    clear = unclear = 0
    for state, places in entries:
        rank = RANK[state]
        for p in places:
            if p == zone or only_zone or (state == "NEG" and _covers(p, zone)):
                clear = max(clear, rank)
            elif p == UNKNOWN or _covers(p, zone):
                unclear = max(unclear, rank)
    return None if unclear > clear else STATE_ORDER[clear]


def zone_states(gold: Gold, valid_pairs: Mapping[str, Sequence[str]], opacity_with: Sequence[str] = ()) -> pd.DataFrame:
    """One row per annotated study and valid (finding, zone) pair: study_id, finding, zone, state, aside, scored.

    ``aside`` is the reason of ``study_states``: such a case is left out at zone level too. ``state`` is None where
    ``scored`` is False (R14)."""
    of: dict[tuple[str, str], list] = {}
    for r in gold.entries.itertuples():
        of.setdefault((r.study_id, r.finding), []).append((r.state, r.places))
    cases = study_states(gold, list(valid_pairs), opacity_with)
    rows = [(s, f, z, None if aside else _zone_state(of.get((s, f), ()), z, len(valid_pairs[f]) == 1), aside)
            for s, f, aside in cases[["study_id", "finding", "aside"]].itertuples(index=False) for z in valid_pairs[f]]
    t = pd.DataFrame(rows, columns=["study_id", "finding", "zone", "state", "aside"]).astype({"state": object})
    return t.assign(scored=t["state"].notna())


def invalid_zone_entries(gold: Gold, valid_pairs: Mapping[str, Sequence[str]]) -> dict[str, int]:
    """Entries whose exact zone is not valid for the finding, per finding. They change no zone."""
    n: Counter = Counter()
    for r in gold.entries.itertuples():
        zones = valid_pairs[r.finding]
        exact = [p for p in r.places if re.fullmatch(r"[A-Z]{2,3}", p)]
        if len(zones) > 1 and any(p not in zones for p in exact):
            n[r.finding] += 1
    return dict(n)
