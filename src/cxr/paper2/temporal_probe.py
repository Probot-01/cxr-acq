"""B2.4 temporal-encoder baseline (T4.A3; methodology Section 6.7): a learned change classifier.

Pair features of prior and current film -> linear three-class head (worsened / no change / improved)
trained on ImaGenome comparison relations of fit pairs, with per-finding thresholds set on val.

Features. The plan's first choice is BioViL-T image features computed locally; if its weights cannot
be obtained under a compatible licence, the fallback is RAD-DINO zone features from the shared
pipeline (contract C08, T2.B2) with pair features [z0; z1; z1 - z0]. ``FeatureStore`` reads either:

* C08: an index table (dicom_id, zone, shard, row) plus ``.npy`` shards (float16 [n, dim]) and a JSON
  header ``header.json`` in the shard folder with encoder_id, checkpoint_hash, preprocessing_config
  (and dim). Zone-level features.
* an image-level index (dicom_id, shard, row; no zone column) in the same layout, e.g. BioViL-T
  image embeddings; every zone of a film then gets the film's vector.

Head (``ProbeHead``): per finding, standardised features (+ zone one-hot) -> multinomial logistic
regression (scikit-learn), class-balanced, L2 strength C from the config. Decision for a row:
worse if p_worse >= t_worse,f and p_worse > p_improved; improved symmetrically; stable otherwise.
Thresholds per finding are chosen on val labelled rows (``choose_thresholds``): maximise macro-F1,
or keep the val stable false-change rate at or below alpha ("stable_fcr"), as configured.
Output is C13-shaped (q_lo, q_hi, Q_k and p-values null; extra columns p_improved, p_stable, p_worse).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cxr.paper2.decide import known_absent
from cxr.paper2.graph_eval import three_class

CLASSES = ("improved", "stable", "worse")
RELATION_TO_CLASS = {"worsened": "worse", "improved": "improved", "no change": "stable", "no_change": "stable"}
HEADER_FIELDS = ("encoder_id", "checkpoint_hash", "preprocessing_config")
ZONES = ("RUZ", "RMZ", "RLZ", "RCP", "LUZ", "LMZ", "LLZ", "LCP", "CS")


class FeatureStore:
    """Read-only access to feature shards (see module docstring)."""

    def __init__(self, index: pd.DataFrame, shard_dir: str | Path, header_name: str = "header.json"):
        self.dir = Path(shard_dir)
        hp = self.dir / header_name
        if not hp.exists():
            raise FileNotFoundError(f"feature header {hp} missing (C08 needs {HEADER_FIELDS})")
        self.header = json.loads(hp.read_text())
        miss = [f for f in HEADER_FIELDS if not self.header.get(f)]
        if miss:
            raise ValueError(f"feature header lacks {miss}")
        self.zone_level = "zone" in index.columns
        key = ["dicom_id", "zone"] if self.zone_level else ["dicom_id"]
        if index.duplicated(key).any():
            raise ValueError("feature index has duplicate keys")
        self.index = index.set_index(key)[["shard", "row"]]
        self._shards: dict[str, np.ndarray] = {}
        self.dim = int(self.header.get("dim") or self._shard(index["shard"].iloc[0]).shape[1])

    def _shard(self, name: str) -> np.ndarray:
        if name not in self._shards:
            arr = np.load(self.dir / name, mmap_mode="r")
            if arr.ndim != 2:
                raise ValueError(f"shard {name} is not 2-D")
            self._shards[name] = arr
        return self._shards[name]

    def get(self, dicom_ids, zones) -> tuple[np.ndarray, np.ndarray]:
        """Features [n, dim] (float32) and a boolean ``found`` mask; missing rows are zeros."""
        keys = list(zip(dicom_ids, zones, strict=True)) if self.zone_level else list(dicom_ids)
        loc = self.index.reindex(pd.MultiIndex.from_tuples(keys) if self.zone_level else pd.Index(keys))
        found = loc["shard"].notna().to_numpy()
        out = np.zeros((len(keys), self.dim), np.float32)
        for name, g in loc[found].reset_index(drop=True).assign(_i=np.nonzero(found)[0]).groupby("shard"):
            arr = self._shard(name)
            if arr.shape[1] != self.dim:
                raise ValueError(f"shard {name} has dim {arr.shape[1]}, header says {self.dim}")
            out[g["_i"].to_numpy()] = np.asarray(arr[g["row"].astype(int).to_numpy()], np.float32)
        return out, found


def pair_features(store: FeatureStore, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """[z0; z1; z1 - z0] for each row of the Paper 2 input table, and a mask of rows with both films."""
    z0, f0 = store.get(table["prior_dicom"], table["zone"])
    z1, f1 = store.get(table["current_dicom"], table["zone"])
    return np.hstack([z0, z1, z1 - z0]), f0 & f1


def relation_targets(table: pd.DataFrame, relations: pd.DataFrame) -> pd.Series:
    """Three-class target per table row from ImaGenome relations (T3 CSV format); NaN = unlabelled.
    Several disagreeing relations for one (pair, finding, zone) leave it unlabelled."""
    r = relations[relations["zone"].notna()].copy()
    bad = set(r["relation"]) - set(RELATION_TO_CLASS)
    if bad:
        raise ValueError(f"unknown relation values {sorted(bad)}")
    r["target"] = r["relation"].map(RELATION_TO_CLASS)
    r = r.groupby(["prior_study", "current_study", "finding", "zone"])["target"].agg(
        lambda x: x.iloc[0] if x.nunique() == 1 else None).dropna().reset_index()
    m = table[["prior_study", "current_study", "finding", "zone"]].merge(
        r, on=["prior_study", "current_study", "finding", "zone"], how="left")
    return pd.Series(m["target"].to_numpy(), index=table.index)


def _l2_strength(cls, C: float) -> dict:
    """scikit-learn >= 1.10 names the L2 strength alpha = 1 / C; older versions take C."""
    import inspect

    return {"alpha": 1.0 / C} if "alpha" in inspect.signature(cls).parameters else {"C": C}


@dataclass
class ProbeHead:
    """Per-finding multinomial logistic head (see module docstring)."""

    C: float = 1.0
    max_iter: int = 2000
    zone_onehot: bool = True
    seed: int = 0
    models_: dict = field(default_factory=dict)

    def _x(self, X: np.ndarray, zones: pd.Series) -> np.ndarray:
        if not self.zone_onehot:
            return X
        oh = np.stack([(zones == z).to_numpy(float) for z in ZONES], axis=1)
        return np.hstack([X, oh])

    def fit(self, X: np.ndarray, table: pd.DataFrame, y: pd.Series) -> ProbeHead:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        for f, ix in table.groupby("finding").indices.items():
            yy = y.iloc[ix]
            ok = yy.notna().to_numpy()
            if ok.sum() == 0 or yy[ok].nunique() < 2:
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(**_l2_strength(LogisticRegression, self.C),
                                                                     max_iter=self.max_iter,
                                                                     class_weight="balanced",
                                                                     random_state=self.seed))
            clf.fit(self._x(X[ix][ok], table["zone"].iloc[ix][ok]), yy[ok].to_numpy())
            self.models_[f] = clf
        if not self.models_:
            raise ValueError("no finding has labelled fit rows with at least two classes")
        return self

    def predict_proba(self, X: np.ndarray, table: pd.DataFrame) -> np.ndarray:
        """[n, 3] in CLASSES order; NaN rows for findings without a model."""
        P = np.full((len(table), 3), np.nan)
        for f, ix in table.groupby("finding").indices.items():
            clf = self.models_.get(f)
            if clf is None:
                continue
            p = clf.predict_proba(self._x(X[ix], table["zone"].iloc[ix]))
            cls = list(clf.classes_)
            for j, c in enumerate(CLASSES):
                P[ix, j] = p[:, cls.index(c)] if c in cls else 0.0
        return P


def calls(P: np.ndarray, t_worse: np.ndarray, t_improved: np.ndarray) -> np.ndarray:
    """Three-class calls from probabilities and per-row thresholds; rows with NaN probabilities -> stable."""
    pi, pw = P[:, 0], P[:, 2]
    worse = (pw >= t_worse) & (pw > pi)
    imp = (pi >= t_improved) & (pi > pw)
    out = np.full(len(P), "stable", dtype=object)
    out[worse] = "worse"
    out[imp & ~worse] = "improved"
    return out


def choose_thresholds(P: np.ndarray, findings: pd.Series, label: pd.Series, stable: np.ndarray, grid: list[float],
                      rule: str = "macro_f1", alpha: float = 0.1) -> pd.DataFrame:
    """Per finding (t_worse, t_improved) on val.

    ``macro_f1``: maximise macro-F1 on labelled rows. ``stable_fcr``: among pairs whose false-change rate
    on val stable rows is <= alpha, maximise macro-F1 (falls back to the lowest rate if none qualifies).
    Ties go to the larger thresholds (fewer change calls).
    """
    rows = []
    for f in sorted(set(findings)):
        m = (findings == f).to_numpy()
        lab = label.to_numpy()[m]
        has = pd.notna(lab)
        best = None
        for tw in grid:
            for ti in grid:
                c = calls(P[m], np.full(m.sum(), tw), np.full(m.sum(), ti))
                mf1 = three_class(lab[has], c[has])["macro_f1"] if has.any() else float("nan")
                st = stable[m]
                fcr = float(np.mean(c[st] != "stable")) if st.any() else float("nan")
                ok = rule == "macro_f1" or not (fcr > alpha)
                score = (ok, np.nan_to_num(mf1, nan=-1.0) if rule == "macro_f1" or ok else -fcr, tw + ti)
                if best is None or score > best[0]:
                    best = (score, tw, ti, mf1, fcr)
        rows.append({"finding": f, "t_worse": best[1], "t_improved": best[2], "val_macro_f1": best[3],
                     "val_stable_fcr": best[4], "n_labelled": int(has.sum()), "n_stable": int(stable[m].sum())})
    return pd.DataFrame(rows)


def decisions(table: pd.DataFrame, P: np.ndarray, found: np.ndarray, thresholds: pd.DataFrame,
              absent_threshold: dict, run_id: str) -> pd.DataFrame:
    """C13 rows for B2.4. Indeterminate: features missing for either film, failed zone mask, or no model
    for the finding. "new"/"resolved" follow the decision rule's known-absent condition."""
    th = thresholds.set_index("finding")
    tw = table["finding"].map(th["t_worse"]).to_numpy(float)
    ti = table["finding"].map(th["t_improved"]).to_numpy(float)
    c = calls(np.nan_to_num(P, nan=0.0), np.nan_to_num(tw, nan=np.inf), np.nan_to_num(ti, nan=np.inf))
    prior_abs = known_absent(table["prior_state"], table["s0"], table["finding"], absent_threshold).to_numpy()
    cur_abs = known_absent(table["current_state"], table["s1"], table["finding"], absent_threshold).to_numpy()
    dec = c.copy()
    dec[(c == "worse") & prior_abs] = "new"
    dec[(c == "improved") & cur_abs] = "resolved"
    reasons = []
    no_model = np.isnan(P).any(axis=1) | np.isnan(tw)
    mask_ok = table["mask_ok"].to_numpy(bool) if "mask_ok" in table else np.ones(len(table), bool)
    for i in range(len(table)):
        r = [n for n, bad in (("missing_features", not found[i]), ("mask_failure", not mask_ok[i]),
                              ("no_model_for_finding", no_model[i])) if bad]
        reasons.append(";".join(r) if r else None)
    ind = np.array([r is not None for r in reasons])
    dec[ind] = "indeterminate"
    stratum = table["v0"].astype(str) + ">" + table["v1"].astype(str)
    out = pd.DataFrame({"pair_id": table["pair_id"].to_numpy(), "finding": table["finding"].to_numpy(),
                        "zone": table["zone"].to_numpy(), "delta_s": table["delta_s"].to_numpy(float),
                        "q_lo": np.nan, "q_hi": np.nan, "Q_k": np.nan, "p_plus": np.nan, "p_minus": np.nan,
                        "decision": dec, "reason": reasons, "stratum": stratum.to_numpy(), "run_id": run_id})
    for j, cl in enumerate(CLASSES):
        out[f"p_{cl}"] = P[:, j]
    return out
