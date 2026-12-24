"""N5 report change-claim check (T6.A1, E2.5; methodology Section 6.6).

From the current report of a pair, claims (finding, zone, direction) are extracted with the N2/N1
finding terms plus change words; a claim of change whose Delta s lies inside the calibrated stable
interval C(x) = [q_lo - Q_k, q_hi + Q_k] (C13) is flagged "not supported beyond acquisition variation".
No text is generated and no report text is written: claims are kept as identifiers (study id,
sentence index, character span) plus the extracted fields.

Zone: side words ("right", "left", "bilateral", "bibasilar") and level words ("upper", "mid",
"lower", "base", "costophrenic") narrow the claim to zones; without them the claim covers every
zone of the finding that C13 has for the pair, and ``zone_rule`` says whether it is flagged when
Delta s is inside C(x) in all those zones (default) or in any.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import fisher_exact, norm

from cxr.paper2.stable_n2 import Reader, _phrase_re
from cxr.stats.agreement import wilson_ci
from cxr.stats.resampling import cluster_weights

WORSE, IMPROVED = "worse", "improved"


class N5Lexicon(BaseModel):
    """Change words by direction; ``new``/``resolved`` are kept as sub-types of worse/improved."""

    model_config = ConfigDict(extra="forbid")
    worse: list[str]
    new: list[str] = ["new", "newly", "interval development", "developing", "has developed"]
    improved: list[str]
    resolved: list[str] = ["resolved", "resolution", "cleared", "no longer seen", "no longer present"]
    negators: list[str] = ["no", "not", "without", "none", "negative for", "free of"]
    negation_window: int = Field(3, ge=0)
    clause_splitters: list[str] = [";", " but ", " however ", " whereas ", " while ", " although "]
    side_terms: dict[str, list[str]] = {"R": ["right"], "L": ["left"],
                                        "RL": ["bilateral", "both", "bibasilar", "bibasal", "bilaterally"]}
    level_terms: dict[str, list[str]] = {"UZ": ["upper", "apical", "apex", "apices"],
                                         "MZ": ["mid", "middle", "perihilar"],
                                         "LZ": ["lower", "base", "bases", "basal", "basilar", "bibasilar",
                                                "bibasal", "retrocardiac"],
                                         "CP": ["costophrenic", "cp angle"]}
    whole_finding_zones: dict[str, list[str]] = {"enlarged_cardiac_silhouette": ["CS"]}


def _negated(text: str, start: int, negators: set[str], window: int) -> bool:
    before = text[:start]
    toks = re.findall(r"[a-z']+", before)[-window:] if window else []
    joined = " ".join(toks)
    return any(t in negators for t in toks) or any(
        " " in n and re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", joined) for n in negators)


class ClaimExtractor:
    """Compiled N5 lexicon over an N1/N2 reader (whose ``mentions`` finds the findings)."""

    def __init__(self, lex: N5Lexicon, reader: Reader):
        self.lex, self.reader = lex, reader
        self.neg = {n.lower() for n in lex.negators}
        self.res = {"worse": _phrase_re(lex.worse), "new": _phrase_re(lex.new),
                    "improved": _phrase_re(lex.improved), "resolved": _phrase_re(lex.resolved)}
        self.sides = {k: _phrase_re(v) for k, v in lex.side_terms.items()}
        self.levels = {k: _phrase_re(v) for k, v in lex.level_terms.items()}
        sp = [re.escape(s) for s in lex.clause_splitters if s]
        self.splitter = re.compile("|".join(sp), re.I) if sp else None

    def _clauses(self, sentence: str) -> list[tuple[int, str]]:
        if self.splitter is None:
            return [(0, sentence)]
        out, pos = [], 0
        for m in self.splitter.finditer(sentence):
            out.append((pos, sentence[pos:m.start()]))
            pos = m.end()
        out.append((pos, sentence[pos:]))
        return out

    def direction(self, clause: str) -> tuple[str | None, str | None]:
        """(direction, sub-type) of an un-negated change cue; ("mixed", None) if both directions."""
        s = clause.lower()
        hits: dict[str, bool] = {}
        for k, r in self.res.items():
            if r is not None:
                hits[k] = any(not _negated(s, m.start(), self.neg, self.lex.negation_window) for m in r.finditer(s))
        w, i = hits.get("worse") or hits.get("new"), hits.get("improved") or hits.get("resolved")
        if w and i:
            return "mixed", None
        if w:
            return WORSE, "new" if hits.get("new") and not hits.get("worse") else "worse"
        if i:
            return IMPROVED, "resolved" if hits.get("resolved") and not hits.get("improved") else "improved"
        return None, None

    def zones(self, clause: str, finding: str) -> tuple[list[str] | None, str]:
        """Zones named in the clause for ``finding`` (None = unspecified) and a short code of the words."""
        if finding in self.lex.whole_finding_zones:
            return list(self.lex.whole_finding_zones[finding]), "whole"
        s = clause.lower()
        side = sorted({c for k, r in self.sides.items() if r is not None and r.search(s) for c in k})
        lev = sorted(k for k, r in self.levels.items() if r is not None and r.search(s))
        if not side and not lev:
            return None, ""
        side = side or ["L", "R"]
        lev = lev or ["UZ", "MZ", "LZ", "CP"]
        return sorted(f"{a}{b}" for a in side for b in lev), "".join(side) + "/" + ",".join(lev)

    def claims(self, study_id: str, raw: str) -> list[dict]:
        """Claims of one report: one row per (sentence clause, finding) with a change cue."""
        out = []
        for si, sent in enumerate(self.reader.sentences(self.reader.sections(raw))):
            for ci, (off, clause) in enumerate(self._clauses(sent)):
                d, sub = self.direction(clause)
                if d is None:
                    continue
                for f in sorted(self.reader.mentions(clause)):
                    z, code = self.zones(clause, f)
                    out.append({"study_id": study_id, "sentence_idx": si, "clause_idx": ci, "char_start": off,
                                "char_end": off + len(clause), "finding": f, "direction": d, "subtype": sub,
                                "zones": None if z is None else ";".join(z), "zone_words": code})
        return out


def extract_claims(studies: pd.DataFrame, read: Callable[[str], str], ex: ClaimExtractor) -> pd.DataFrame:
    """Claims of every study in ``studies`` (C02 rows); mixed-direction clauses are kept with
    direction ``mixed`` and never checked."""
    rows = []
    for s in studies[studies["report_path"].notna()].itertuples(index=False):
        rows += ex.claims(s.study_id, read(s.report_path))
    cols = ["study_id", "sentence_idx", "clause_idx", "char_start", "char_end", "finding", "direction", "subtype",
            "zones", "zone_words"]
    return pd.DataFrame(rows, columns=cols)


def check_claims(claims: pd.DataFrame, pairs: pd.DataFrame, c13: pd.DataFrame, zone_rule: str = "all") -> pd.DataFrame:
    """Join claims of current studies to their pair's C13 rows and flag them.

    ``pairs``: C03 rows (pair_id, subject_id, current_study). Output: one row per
    (pair, claim) with ``n_zones`` (C13 zones the claim covers with an interval), ``n_inside``,
    ``status`` in {flagged, supported, opposite, not_evaluable, mixed} and ``image_decisions``.
    ``supported``: outside C(x) in the claimed direction in at least one zone; ``opposite``: outside
    only in the other direction.
    """
    if zone_rule not in ("all", "any"):
        raise ValueError("zone_rule must be all or any")
    cur = pairs[["pair_id", "subject_id", "current_study"]].rename(columns={"current_study": "study_id"})
    m = claims.merge(cur, on="study_id")
    dec = c13.copy()
    dec["lo"], dec["hi"] = dec["q_lo"] - dec["Q_k"], dec["q_hi"] + dec["Q_k"]
    by = {k: g for k, g in dec.groupby(["pair_id", "finding"])}
    out = []
    for r in m.itertuples(index=False):
        row = r._asdict()
        g = by.get((r.pair_id, r.finding))
        if r.direction == "mixed":
            out.append({**row, "n_zones": 0, "n_inside": 0, "status": "mixed", "image_decisions": ""})
            continue
        if g is not None and isinstance(r.zones, str) and r.zones:
            g = g[g["zone"].isin(r.zones.split(";"))]
        g = None if g is None else g[g["lo"].notna() & g["hi"].notna()]
        if g is None or g.empty:
            out.append({**row, "n_zones": 0, "n_inside": 0, "status": "not_evaluable", "image_decisions": ""})
            continue
        ds, lo, hi = g["delta_s"].to_numpy(), g["lo"].to_numpy(), g["hi"].to_numpy()
        inside = (ds >= lo) & (ds <= hi)
        flagged = inside.all() if zone_rule == "all" else inside.any()
        if flagged:
            status = "flagged"
        else:
            towards = (ds > hi) if r.direction == WORSE else (ds < lo)
            status = "supported" if towards.any() else "opposite"
        out.append({**row, "n_zones": int(len(g)), "n_inside": int(inside.sum()), "status": status,
                    "image_decisions": ";".join(sorted(set(g["decision"].astype(str))))})
    return pd.DataFrame(out)


def flag_rate(checked: pd.DataFrame, n_boot: int, seed: int, ci_level: float = 0.95,
              by: str | None = None) -> pd.DataFrame:
    """Flag rate among evaluable change claims (flagged / (flagged + supported + opposite)), with a
    patient-cluster bootstrap CI (primary) and a Wilson CI that ignores clustering (secondary)."""
    ev = checked[checked["status"].isin(["flagged", "supported", "opposite"])]
    groups = [("all", ev)] + ([(k, g) for k, g in ev.groupby(by)] if by else [])
    rows = []
    a = (1 - ci_level) / 2
    for k, g in groups:
        y = (g["status"] == "flagged").to_numpy(float)
        n = len(y)
        rate = float(y.mean()) if n else float("nan")
        lo = hi = float("nan")
        if n:
            W = cluster_weights(g["subject_id"].to_numpy(), n_boot, seed)
            tot = W.sum(axis=1)
            bs = (W @ y)[tot > 0] / tot[tot > 0]
            lo, hi = float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))
        wl, wh = wilson_ci(int(y.sum()), n, ci_level)
        rows.append({"group": k, "n_claims": n, "n_flagged": int(y.sum()), "n_patients": g["subject_id"].nunique(),
                     "flag_rate": rate, "ci_low": lo, "ci_high": hi, "wilson_low": wl, "wilson_high": wh})
    out = pd.DataFrame(rows)
    counts = checked["status"].value_counts()
    out.attrs["status_counts"] = {s: int(counts.get(s, 0)) for s in
                                  ("flagged", "supported", "opposite", "not_evaluable", "mixed")}
    return out


def odds_ratio(a: int, b: int, c: int, d: int, ci_level: float = 0.95) -> dict:
    """Odds ratio of the 2x2 table [[a, b], [c, d]] (rows flagged / not flagged; columns expert-stable /
    expert-change), Woolf CI with a 0.5 correction when a cell is zero, Fisher exact two-sided p."""
    corr = 0.5 if 0 in (a, b, c, d) else 0.0
    A, B, C, D = (x + corr for x in (a, b, c, d))
    if min(A, B, C, D) == 0:
        return {"odds_ratio": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_fisher": float("nan"),
                "corrected": bool(corr)}
    lor = np.log(A * D / (B * C))
    se = np.sqrt(1 / A + 1 / B + 1 / C + 1 / D)
    z = float(norm.ppf(0.5 + ci_level / 2))
    p = float(fisher_exact([[a, b], [c, d]])[1]) if (a + b) and (c + d) else float("nan")
    return {"odds_ratio": float(np.exp(lor)), "ci_low": float(np.exp(lor - z * se)),
            "ci_high": float(np.exp(lor + z * se)), "p_fisher": p, "corrected": bool(corr)}


def enrichment(checked: pd.DataFrame, labels: pd.DataFrame, benchmark: str, ci_level: float = 0.95) -> dict:
    """Enrichment of expert-stable labels among flagged claims on ``benchmark`` (MS-CXR-T).

    ``labels``: benchmark, pair_id, finding, label (improved | stable | worse), finding-level. One unit per
    evaluable (pair, finding) claim; a (pair, finding) with several claims is flagged if any is.
    """
    lab = labels[labels["benchmark"] == benchmark][["pair_id", "finding", "label"]].drop_duplicates(
        ["pair_id", "finding"])
    ev = checked[checked["status"].isin(["flagged", "supported", "opposite"])]
    u = (ev.assign(flag=ev["status"].eq("flagged")).groupby(["pair_id", "finding"], as_index=False)["flag"].any()
         .merge(lab, on=["pair_id", "finding"]))
    st = u["label"].eq("stable")
    a, b = int((u["flag"] & st).sum()), int((u["flag"] & ~st).sum())
    c, d = int((~u["flag"] & st).sum()), int((~u["flag"] & ~st).sum())
    return {"benchmark": benchmark, "n_units": len(u), "flagged_stable": a, "flagged_change": b,
            "unflagged_stable": c, "unflagged_change": d,
            "p_stable_flagged": a / (a + b) if a + b else float("nan"),
            "p_stable_unflagged": c / (c + d) if c + d else float("nan"), **odds_ratio(a, b, c, d, ci_level)}


def audit_sheet(claims: pd.DataFrame, n: int, seed: int, readers: list[str]) -> pd.DataFrame:
    """Sample ``n`` claims (numpy default_rng(seed)) for the extraction-precision audit. Identifiers and
    extracted fields only; readers mark ``correct``/``incorrect`` against the report on the approved
    machine. ``transition`` is set to the direction so that stable_n2.audit_metrics reports per direction."""
    c = claims[claims["direction"] != "mixed"].sort_values(["study_id", "sentence_idx", "clause_idx", "finding"])
    c = c.reset_index(drop=True)
    k = min(n, len(c))
    pick = c.iloc[np.sort(np.random.default_rng(seed).choice(len(c), size=k, replace=False))].reset_index(drop=True)
    sheet = pd.DataFrame({"audit_id": [f"n5a{i:03d}" for i in range(k)]})
    for col in ("study_id", "sentence_idx", "clause_idx", "char_start", "char_end", "finding", "direction",
                "subtype", "zones"):
        sheet[col] = pick[col].to_numpy()
    sheet["transition"] = sheet["direction"]
    for r in readers:
        sheet[f"mark_{r}"] = ""
    sheet["adjudicated"] = ""
    sheet["note"] = ""
    return sheet
