"""N3 positioning cues (T6.A1, E2.5; methodology Section 6.6).

A rule lexicon finds technique cues ("AP", "portable", "supine", "semi-upright", "rotated", "low lung
volumes", "poor inspiration", "limited by") in the technique and findings sections of a report, with
negation handling ("no rotation", "not rotated"). The cues validate the acquisition descriptors: AUROC
of g_rot (absolute value) for "rotated" and of g_insp (negated: low inspiration = low g_insp) for low
volumes / poor inspiration, with a patient-cluster bootstrap CI. H2.5 expects AUROC > 0.7.

Report text is read on the approved machine and never written out: the output is one row per study
with a boolean per cue.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cxr.paper2.stable_n2 import _phrase_re
from cxr.stats.resampling import cluster_weights


class N3Lexicon(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sections: list[str] = ["TECHNIQUE", "EXAMINATION", "FINDINGS"]
    whole_report_if_no_sections: bool = True
    cues: dict[str, list[str]]
    negators: list[str] = ["no", "not", "without", "none"]
    negation_window: int = Field(3, ge=0)


class CueTest(BaseModel):
    """One descriptor-vs-cue AUROC: score = transform(descriptor of the study's frontal film)."""

    model_config = ConfigDict(extra="forbid")
    cue: str
    descriptor: str
    transform: str = Field("identity", pattern="^(identity|neg|abs)$")


def section_text(raw: str, sections: list[str], whole_if_none: bool = True) -> str:
    head = re.compile(r"^\s*([A-Z][A-Z /]+):", re.M)
    wanted = {s.upper() for s in sections}
    heads = list(head.finditer(raw))
    parts = [raw[h.end(): (heads[i + 1].start() if i + 1 < len(heads) else len(raw))]
             for i, h in enumerate(heads) if h.group(1).strip().upper() in wanted]
    if not parts and whole_if_none:
        return raw
    return "\n".join(parts)


def negated(text: str, start: int, negators: set[str], window: int) -> bool:
    """A negator among the ``window`` tokens before ``start``, not separated by a sentence or clause end."""
    before = re.split(r"[.;:]", text[:start])[-1]
    toks = re.findall(r"[a-z']+", before)[-window:] if window else []
    return any(t in negators for t in toks)


def find_cues(raw: str, lex: N3Lexicon) -> dict[str, bool]:
    """Cue flags of one report (True = an un-negated mention in the configured sections)."""
    text = section_text(raw, lex.sections, lex.whole_report_if_no_sections).lower()
    neg = {n.lower() for n in lex.negators}
    out = {}
    for cue, phrases in lex.cues.items():
        r = _phrase_re(phrases)
        out[cue] = bool(r is not None and any(not negated(text, m.start(), neg, lex.negation_window)
                                              for m in r.finditer(text)))
    return out


def study_cues(studies: pd.DataFrame, read: Callable[[str], str], lex: N3Lexicon) -> pd.DataFrame:
    """One row per study (C02 rows with a report_path): study_id, subject_id and one bool column per cue."""
    rows = []
    for s in studies[studies["report_path"].notna()].itertuples(index=False):
        rows.append({"study_id": s.study_id, "subject_id": s.subject_id, **find_cues(read(s.report_path), lex)})
    return pd.DataFrame(rows)


def study_descriptors(images: pd.DataFrame, acq: pd.DataFrame, descriptors: list[str]) -> pd.DataFrame:
    """Descriptors per study: mean over the study's frontal films in C10 (C01 is_frontal)."""
    fr = images[images["is_frontal"]][["dicom_id", "study_id"]]
    m = fr.merge(acq[["dicom_id", *descriptors]], on="dicom_id")
    return m.groupby("study_id")[descriptors].mean().reset_index()


def _score(x: np.ndarray, transform: str) -> np.ndarray:
    return {"identity": x, "neg": -x, "abs": np.abs(x)}[transform]


def auroc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y)) < 2:
        return float("nan")
    if w is not None and (w[y == 1].sum() == 0 or w[y == 0].sum() == 0):
        return float("nan")
    return float(roc_auc_score(y, s, sample_weight=w))


def cue_aurocs(cues: pd.DataFrame, desc: pd.DataFrame, tests: list[CueTest], n_boot: int, seed: int,
               ci_level: float = 0.95, threshold: float = 0.7) -> pd.DataFrame:
    """AUROC of each descriptor for its cue, with a patient-cluster bootstrap CI.
    ``passes`` = AUROC > ``threshold`` (H2.5); ``passes_ci`` = lower CI bound > threshold."""
    m = cues.merge(desc, on="study_id")
    rows = []
    for t in tests:
        d = m[m[t.descriptor].notna()]
        y = d[t.cue].to_numpy(int)
        s = _score(d[t.descriptor].to_numpy(float), t.transform)
        a = auroc(y, s)
        lo = hi = float("nan")
        if len(d) and not np.isnan(a):
            W = cluster_weights(d["subject_id"].to_numpy(), n_boot, seed)
            bs = np.array([auroc(y, s, W[r]) for r in range(n_boot)])
            bs = bs[~np.isnan(bs)]
            if len(bs):
                lo, hi = (float(np.quantile(bs, q)) for q in ((1 - ci_level) / 2, 1 - (1 - ci_level) / 2))
        rows.append({"cue": t.cue, "descriptor": t.descriptor, "transform": t.transform, "n_studies": len(d),
                     "n_cue": int(y.sum()), "auroc": a, "ci_low": lo, "ci_high": hi,
                     "passes": bool(a > threshold) if not np.isnan(a) else False,
                     "passes_ci": bool(lo > threshold) if not np.isnan(lo) else False})
    return pd.DataFrame(rows)
