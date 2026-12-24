"""Explicit-stable pair miner N2 (T2.A2, contract C11) and its precision audit.

A consecutive pair (C03) is **C2-stable for finding f** when the current report

1. contains an explicit no-change phrase ("unchanged", "no interval change", "stable", "similar to
   prior", ...) scoped to f (the clause mentions f) or to the whole study (the clause mentions no
   finding and no other named structure such as lines or the mediastinum);
2. contains no change phrase for f (a clause that mentions f) and no study-scoped change phrase; and
3. has no Chest ImaGenome ``worsened`` / ``improved`` relation for f, where ImaGenome covers the pair.

Silence is never stability: a pair with no no-change phrase is never C2, and a study-scoped
phrase only qualifies findings that the current report mentions (C06 state other than UNM),
unless ``study_scope_requires_mention`` is switched off. The zones of a C2 row are the C06 zones
of the current study where f is mentioned (state POS, NEG or UNC). **C1** rows are accepted
same-study retakes (C04), one row per valid (finding, zone), with ``pair_id = retake_id``.

Negation. A no-change phrase preceded by a negator ("no longer stable", "not unchanged") is not
stability; with ``negated_no_change_is_change`` it counts as a change cue. A negated change phrase
("no new consolidation", "without increase") is neither change nor stability.

Report reading. Report text is read from ``report_root / C02.report_path`` on the approved
machine and never written out; C11 keeps only sentence identifiers ``<study_id>#<index>``.
The default reader (``reader: builtin``) extracts the FINDINGS and IMPRESSION sections, splits
sentences and finds finding mentions with the term lists in ``configs/paper2/n2.yaml``. Once
T1.B1 exists, ``reader: n1`` uses ``cxr.shared.reports_n1`` instead (see :func:`make_reader`), so
that N2 sentence indices match C06 ``sentence_ids``.
"""

from __future__ import annotations

import importlib
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cxr.stats.agreement import cohen_kappa, wilson_ci

log = logging.getLogger(__name__)

FINDINGS = ("pleural_effusion", "consolidation", "atelectasis", "lung_opacity", "pulmonary_oedema",
            "pneumothorax", "nodule_mass", "enlarged_cardiac_silhouette")
ZONES = ("RUZ", "RMZ", "RLZ", "RCP", "LUZ", "LMZ", "LLZ", "LCP", "CS")
EXPLICIT = ("POS", "NEG", "UNC")  # states that mean "mentioned"; UNM is not


class Lexicon(BaseModel):
    """Phrase lists (lower case, matched on word boundaries). See configs/paper2/n2.yaml."""

    model_config = ConfigDict(extra="forbid")
    no_change: list[str]
    change: list[str]
    negators: list[str]
    negation_window: int = Field(3, ge=0)          # tokens before a phrase searched for a negator
    finding_terms: dict[str, list[str]]
    other_subjects: list[str] = []                 # structures that are not findings (lines, mediastinum, ...)
    clause_splitters: list[str] = [";", " but ", " however ", " whereas ", " while "]
    sections: list[str] = ["FINDINGS", "IMPRESSION"]


class N2Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lexicon: Lexicon
    reader: str = Field("builtin", pattern="^(builtin|n1)$")
    whole_report_if_no_sections: bool = True
    study_scope_requires_mention: bool = True
    negated_no_change_is_change: bool = True
    imagenome_blocking_relations: list[str] = ["worsened", "improved"]
    c1_valid_zones: dict[str, list[str]]           # finding -> zones for C1 rows TO VALIDATE (final F from T1.B2)


class AuditSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(200, ge=1)
    seed: int = Field(0, ge=0)
    readers: list[str] = ["saad", "kvs"]
    confidence: float = Field(0.95, gt=0, lt=1)
    precision_min: float = Field(0.8, gt=0, le=1)


class N2Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field("p2", pattern="^p2$")
    experiment: str = "T2.A2"
    split: str
    pairs: str
    studies: str
    retakes: str
    images: str | None = None
    labels: str
    report_root: str
    imagenome_relations: str | None = None
    settings: N2Settings
    audit: AuditSettings = AuditSettings()
    out: str
    out_candidates: str
    out_counts: str
    out_audit_sheet: str
    out_audit_metrics: str
    out_audit_by_transition: str


# ---------------------------------------------------------------------------------------------
# text reader (builtin or N1)
# ---------------------------------------------------------------------------------------------

@dataclass
class Reader:
    """The three text operations N2 needs.

    * ``sections(raw) -> str``: text of the sections to read (FINDINGS, IMPRESSION);
    * ``sentences(text) -> list[str]``: sentences in report order (index = sentence id);
    * ``mentions(sentence) -> set[str]``: findings mentioned in a sentence or clause.
    """

    sections: Callable[[str], str]
    sentences: Callable[[str], list[str]]
    mentions: Callable[[str], set[str]]


def _phrase_re(phrases: Iterable[str]) -> re.Pattern | None:
    ps = sorted({p.strip().lower() for p in phrases if p.strip()}, key=len, reverse=True)
    if not ps:
        return None
    return re.compile(r"(?<![a-z])(" + "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in ps) + r")(?![a-z])")


def builtin_reader(settings: N2Settings) -> Reader:
    lex = settings.lexicon
    head = re.compile(r"^\s*([A-Z][A-Z /]+):", re.M)
    wanted = {s.upper() for s in lex.sections}
    terms = {f: _phrase_re(t) for f, t in lex.finding_terms.items()}

    def sections(raw: str) -> str:
        heads = list(head.finditer(raw))
        parts = [raw[h.end(): (heads[i + 1].start() if i + 1 < len(heads) else len(raw))]
                 for i, h in enumerate(heads) if h.group(1).strip().upper() in wanted]
        if not parts and settings.whole_report_if_no_sections:
            return raw
        return "\n".join(parts)

    def sentences(text: str) -> list[str]:
        out = []
        for line in text.splitlines():
            out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
        return out

    def mentions(sentence: str) -> set[str]:
        s = sentence.lower()
        return {f for f, r in terms.items() if r is not None and r.search(s)}

    return Reader(sections, sentences, mentions)


def n1_reader(module: str = "cxr.shared.reports_n1") -> Reader:
    """Adapter to the T1.B1 reader. Expected API (Document 3, T1.B1, to confirm with KVS):
    ``sections(raw) -> str`` (or ``read_report`` returning the FINDINGS+IMPRESSION text when given raw
    text), ``sentences(text) -> list[str]`` and ``label_sentence(sentence) -> {finding: state}``; a finding
    is mentioned when its state is not UNM."""
    m = importlib.import_module(module)
    for name in ("sentences", "label_sentence"):
        if not hasattr(m, name):
            raise AttributeError(f"{module} has no {name}(): the N1 adapter needs it (T1.B1)")
    sec = getattr(m, "sections", None) or (lambda raw: raw)

    def mentions(sentence: str) -> set[str]:
        return {f for f, st in dict(m.label_sentence(sentence)).items() if st != "UNM"}

    return Reader(sec, m.sentences, mentions)


def make_reader(settings: N2Settings) -> Reader:
    return n1_reader() if settings.reader == "n1" else builtin_reader(settings)


# ---------------------------------------------------------------------------------------------
# clause classification
# ---------------------------------------------------------------------------------------------

@dataclass
class ClauseCues:
    """What one clause says: findings mentioned and whether it states no change / change."""

    findings: set[str]
    no_change: bool
    change: bool
    other_subject: bool

    @property
    def study_scoped(self) -> bool:
        return not self.findings and not self.other_subject


@dataclass
class Matcher:
    """Compiled lexicon."""

    settings: N2Settings
    no_change: re.Pattern | None = field(init=False)
    change: re.Pattern | None = field(init=False)
    negators: set[str] = field(init=False)
    other: re.Pattern | None = field(init=False)
    splitter: re.Pattern | None = field(init=False)

    def __post_init__(self) -> None:
        lex = self.settings.lexicon
        self.no_change = _phrase_re(lex.no_change)
        self.change = _phrase_re(lex.change)
        self.negators = {n.lower() for n in lex.negators}
        self.other = _phrase_re(lex.other_subjects)
        sp = [re.escape(s) for s in lex.clause_splitters if s]
        self.splitter = re.compile("|".join(sp), re.I) if sp else None

    def _negated(self, text: str, start: int) -> bool:
        """True if a negator occurs among the ``negation_window`` tokens before ``start``.
        Multi-word negators ("no longer") are matched against the joined preceding tokens."""
        toks = re.findall(r"[a-z']+", text[:start])[-self.settings.lexicon.negation_window:]
        if not toks:
            return False
        joined = " ".join(toks)
        return any(t in self.negators for t in toks) or any(
            " " in n and re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", joined) for n in self.negators)

    def clause(self, text: str, findings: set[str]) -> ClauseCues:
        s = text.lower()
        no_change = change = False
        masked = s
        if self.no_change is not None:
            for m in self.no_change.finditer(s):
                if self._negated(s, m.start()):
                    change |= self.settings.negated_no_change_is_change
                else:
                    no_change = True
                masked = masked[: m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
        if self.change is not None:
            for m in self.change.finditer(masked):
                if not self._negated(masked, m.start()):
                    change = True
        other = bool(self.other.search(s)) if self.other is not None else False
        return ClauseCues(findings, no_change, change, other)

    def clauses(self, sentence: str) -> list[str]:
        if self.splitter is None:
            return [sentence]
        return [c for c in self.splitter.split(sentence) if c.strip()]


@dataclass
class ReportCues:
    """Per finding: sentence indices with finding-scoped no-change, and whether a change is stated.
    Study-scoped no-change sentence indices and study-scoped change are kept separately."""

    stable: dict[str, list[int]]
    changed: set[str]
    study_stable: list[int]
    study_change: bool
    mentioned: set[str]


def report_cues(raw: str, reader: Reader, matcher: Matcher) -> ReportCues:
    """Read one current report. Input: raw report text. Output: :class:`ReportCues` (no text kept)."""
    stable: dict[str, list[int]] = {}
    changed: set[str] = set()
    study_stable: list[int] = []
    study_change = False
    mentioned: set[str] = set()
    for i, sent in enumerate(reader.sentences(reader.sections(raw))):
        for cl in matcher.clauses(sent):
            cues = matcher.clause(cl, reader.mentions(cl))
            mentioned |= cues.findings
            if cues.study_scoped:
                if cues.no_change and i not in study_stable:
                    study_stable.append(i)
                study_change |= cues.change
                continue
            for f in cues.findings:
                if cues.change:
                    changed.add(f)
                if cues.no_change:
                    stable.setdefault(f, [])
                    if i not in stable[f]:
                        stable[f].append(i)
    return ReportCues(stable, changed, study_stable, study_change, mentioned)


# ---------------------------------------------------------------------------------------------
# mining
# ---------------------------------------------------------------------------------------------

def mentioned_zones(labels: pd.DataFrame) -> dict[tuple[str, str], list[str]]:
    """(study_id, finding) -> zones where C06 has an explicit state (POS, NEG or UNC). UNM is not a mention."""
    m = labels[labels["state"].isin(EXPLICIT)]
    return {k: sorted(g["zone"]) for k, g in m.groupby(["study_id", "finding"])}


def imagenome_blocks(relations: pd.DataFrame | None, blocking: Iterable[str]) -> set[tuple[str, str, str]]:
    """(prior_study, current_study, finding) with a blocking ImaGenome relation in any zone."""
    if relations is None or relations.empty:
        return set()
    r = relations[relations["relation"].isin(set(blocking))]
    return set(map(tuple, r[["prior_study", "current_study", "finding"]].to_numpy()))


def mine_c2(pairs: pd.DataFrame, studies: pd.DataFrame, labels: pd.DataFrame,
            read_report: Callable[[str], str], settings: N2Settings,
            relations: pd.DataFrame | None = None, reader: Reader | None = None
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mine C2 rows.

    Inputs: C03 ``pairs`` (test rows already removed by the caller), C02 ``studies`` (report_path),
    C06 ``labels``, a function returning the raw text for a report_path, settings, optional
    ImaGenome ``relations`` (prior_study, current_study, finding, zone, relation).
    Output: (C11 C2 rows, candidates) where ``candidates`` has one row per (pair, finding) that
    has any no-change evidence, with the outcome and reason, and no text.
    """
    reader = reader or make_reader(settings)
    matcher = Matcher(settings)
    zones = mentioned_zones(labels)
    blocked = imagenome_blocks(relations, settings.imagenome_blocking_relations)
    rpath = studies.set_index("study_id")["report_path"]
    rows, cand = [], []
    for p in pairs[["pair_id", "prior_study", "current_study", "v0", "v1"]].itertuples(index=False):
        if p.current_study not in rpath.index:
            cand.append({"pair_id": p.pair_id, "finding": None, "outcome": "excluded", "reason": "no report",
                         "transition": f"{p.v0}>{p.v1}", "scope": None, "n_zones": 0})
            continue
        cues = report_cues(read_report(rpath[p.current_study]), reader, matcher)
        for f in FINDINGS:
            z = zones.get((p.current_study, f), [])
            f_mentioned = bool(z) or f in cues.mentioned
            ids = list(cues.stable.get(f, []))
            scope = "finding" if ids else None
            if cues.study_stable and (f_mentioned or not settings.study_scope_requires_mention):
                ids = sorted(set(ids) | set(cues.study_stable))
                scope = scope or "study"
            if not ids:
                continue  # silence is not stability
            reason = None
            if f in cues.changed:
                reason = "change phrase for finding"
            elif cues.study_change:
                reason = "study-scoped change phrase"
            elif (p.prior_study, p.current_study, f) in blocked:
                reason = "ImaGenome worsened/improved"
            elif not z:
                reason = "no mentioned zone in C06"
            cand.append({"pair_id": p.pair_id, "finding": f, "outcome": "C2" if reason is None else "excluded",
                         "reason": reason, "transition": f"{p.v0}>{p.v1}", "scope": scope, "n_zones": len(z)})
            if reason is None:
                ev = [f"{p.current_study}#{i}" for i in ids]
                rows += [{"pair_id": p.pair_id, "finding": f, "zone": zz, "population": "C2",
                          "evidence_text_ids": ev} for zz in z]
    return _c11(rows), pd.DataFrame(cand, columns=["pair_id", "finding", "outcome", "reason", "transition",
                                                    "scope", "n_zones"])


def c1_rows(retakes: pd.DataFrame, valid_zones: Mapping[str, list[str]]) -> pd.DataFrame:
    """C1 rows: every accepted retake x every valid (finding, zone); pair_id = retake_id, no evidence text."""
    acc = retakes.loc[retakes["accepted_c1"], "retake_id"]
    rows = [{"pair_id": r, "finding": f, "zone": z, "population": "C1", "evidence_text_ids": []}
            for r in acc for f, zs in valid_zones.items() for z in zs]
    return _c11(rows)


def _c11(rows: list[dict]) -> pd.DataFrame:
    cols = ["pair_id", "finding", "zone", "population", "evidence_text_ids"]
    return pd.DataFrame(rows, columns=cols)


def counts_by_transition(c11: pd.DataFrame, pairs: pd.DataFrame, retakes: pd.DataFrame | None = None,
                         images: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pairs and (pair, finding) rows per population and view transition (C1 views from C01)."""
    t = pairs.assign(transition=pairs["v0"].astype(str) + ">" + pairs["v1"].astype(str))[["pair_id", "transition"]]
    if retakes is not None and images is not None and len(retakes):
        v = images.set_index("dicom_id")["view"]
        rt = pd.DataFrame({"pair_id": retakes["retake_id"],
                           "transition": retakes["dicom_a"].map(v).astype(str) + ">"
                           + retakes["dicom_b"].map(v).astype(str)})
        t = pd.concat([t, rt], ignore_index=True)
    d = c11.merge(t, on="pair_id", how="left").fillna({"transition": "unknown"})
    g = d.groupby(["population", "transition"])
    return pd.DataFrame({"n_pairs": g["pair_id"].nunique(),
                         "n_pair_findings": g.apply(lambda x: len(x[["pair_id", "finding"]].drop_duplicates()),
                                                    include_groups=False),
                         "n_rows": g.size()}).reset_index()


# ---------------------------------------------------------------------------------------------
# precision audit
# ---------------------------------------------------------------------------------------------

MARKS = {"correct": True, "incorrect": False, "1": True, "0": False, "y": True, "n": False,
         "yes": True, "no": False, "true": True, "false": False}


def audit_sheet(candidates: pd.DataFrame, c11: pd.DataFrame, n: int, seed: int,
                readers: Iterable[str]) -> pd.DataFrame:
    """Sample ``n`` C2 (pair, finding) units uniformly at random (numpy default_rng(seed)) for reading.

    Output columns: audit_id, pair_id, finding, transition, scope, evidence_text_ids (';'-joined ids,
    no text), one empty ``mark_<reader>`` column per reader, ``adjudicated`` (empty) and ``note`` (empty).
    """
    c2 = candidates[candidates["outcome"] == "C2"].sort_values(["pair_id", "finding"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    k = min(n, len(c2))
    if k < n:
        log.warning("only %d C2 (pair, finding) units to audit (asked for %d)", k, n)
    pick = c2.iloc[np.sort(rng.choice(len(c2), size=k, replace=False))].reset_index(drop=True)
    ev = c11[c11["population"] == "C2"].drop_duplicates(["pair_id", "finding"]).set_index(["pair_id", "finding"])
    sheet = pd.DataFrame({
        "audit_id": [f"n2a{i:03d}" for i in range(k)], "pair_id": pick["pair_id"], "finding": pick["finding"],
        "transition": pick["transition"], "scope": pick["scope"],
        "evidence_text_ids": [";".join(ev.loc[(p, f), "evidence_text_ids"])
                              for p, f in zip(pick["pair_id"], pick["finding"], strict=True)]})
    for r in readers:
        sheet[f"mark_{r}"] = ""
    sheet["adjudicated"] = ""
    sheet["note"] = ""
    return sheet


def _marks(s: pd.Series) -> pd.Series:
    v = s.fillna("").astype(str).str.strip().str.lower()
    bad = sorted(set(v) - set(MARKS) - {""})
    if bad:
        raise ValueError(f"unknown audit marks {bad}; use correct/incorrect")
    return v.map(lambda x: MARKS.get(x))


def audit_metrics(sheet: pd.DataFrame, readers: list[str], confidence: float = 0.95,
                  precision_min: float = 0.8) -> tuple[dict, pd.DataFrame]:
    """Precision of N2 with Wilson CIs, inter-reader agreement and counts per view transition.

    The final mark of a unit is ``adjudicated`` when filled, else the readers' common mark when they
    agree; disagreements without adjudication are unresolved and block the final precision.
    Output: (summary dict, per-transition table).
    """
    m = {r: _marks(sheet[f"mark_{r}"]) for r in readers}
    adj = _marks(sheet["adjudicated"]) if "adjudicated" in sheet else pd.Series([None] * len(sheet))
    out: dict = {"n_units": len(sheet)}
    for r, s in m.items():
        done = s.notna()
        x, n = int(s[done].sum()), int(done.sum())
        lo, hi = wilson_ci(x, n, confidence)
        out.update({f"n_marked_{r}": n, f"precision_{r}": x / n if n else None, f"ci_lo_{r}": lo, f"ci_hi_{r}": hi})
    both = pd.concat(m.values(), axis=1).notna().all(axis=1) if m else pd.Series(False, index=sheet.index)
    if len(readers) == 2:
        a, b = (m[r][both].astype(bool).tolist() for r in readers)
        out["kappa"] = cohen_kappa(a, b) if a else None
        out["raw_agreement"] = float(np.mean([x == y for x, y in zip(a, b, strict=True)])) if a else None
    agree = pd.Series([None] * len(sheet), index=sheet.index, dtype=object)
    if m:
        vals = pd.concat(m.values(), axis=1)
        same = both & vals.nunique(axis=1).eq(1)
        agree[same] = vals[same].iloc[:, 0]
    final = adj.where(adj.notna(), agree)
    out["n_unresolved"] = int((both & final.isna()).sum())
    out["n_unmarked"] = int((~both).sum())
    resolved = final.notna()
    x, n = int(final[resolved].astype(bool).sum()), int(resolved.sum())
    lo, hi = wilson_ci(x, n, confidence)
    complete = out["n_unresolved"] == 0 and out["n_unmarked"] == 0 and n > 0
    out.update({"n_final": n, "precision": x / n if n else None, "ci_lo": lo, "ci_hi": hi, "complete": complete,
                "precision_min": precision_min,
                "stop_rule": None if not complete else bool(x / n < precision_min)})
    per = []
    for t, g in sheet.assign(final=final).groupby("transition", sort=True):
        fg = g["final"].dropna().astype(bool)
        lo, hi = wilson_ci(int(fg.sum()), len(fg), confidence)
        per.append({"transition": t, "n_units": len(g), "n_final": len(fg),
                    "precision": fg.mean() if len(fg) else np.nan, "ci_lo": lo, "ci_hi": hi})
    return out, pd.DataFrame(per)


def read_report_from(root: str | Path) -> Callable[[str], str]:
    """Report loader for C02 ``report_path`` values relative to ``root`` (approved machine only)."""
    base = Path(root)

    def read(path: str) -> str:
        return (base / path).read_text(encoding="utf-8", errors="replace")

    return read
