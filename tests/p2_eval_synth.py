"""Invented Paper 2 evaluation inputs (C03, C05, C11, C13, change labels, prereg.yaml).

Score differences on stable rows are N(shift, 1) with shift = 1.2 in mismatched view transitions
and 0 otherwise. "ours" knows the shift (acquisition-conditioned), "B2.0" and "B2.1" do not, so
B2.0/B2.1 have a high false-change rate in mismatched strata and ours stays near alpha.
Benchmark pairs carry finding-level labels: worse -> delta +3, improved -> delta -3.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cxr.shared.io import split_hash, write_table

Z = {0.1: 1.6449, 0.05: 1.96}
SHIFT = {"PA>PA": 0.0, "AP>AP": 0.0, "PA>AP": 1.2, "AP>PA": -1.2, "LATERAL>PA": 0.0}
FINDINGS = ["pleural_effusion", "consolidation"]
ZONES = ["RLZ", "LLZ"]
METHODS = [("ours", "margin"), ("B2.0", "delta_s"), ("B2.1", "margin"), ("B2.2", "margin"),
           ("B2.3", "margin"), ("B2.4", "none")]


def prereg_dict(commit: str, h: str, **over) -> dict:
    d = {
        "code_commit": commit, "split_hash": h,
        "paper1": {"owned_by": "other code"},
        "paper2": {
            "seed": 0, "alphas": [0.1, 0.05], "primary_alpha": 0.1,
            "methods": [{"id": m, "score": s} for m, s in METHODS],
            "strata": ["PA>PA", "AP>AP", "PA>AP", "AP>PA"], "cross_posture": False, "fcr_denominator": "all",
            "e2_2": {"populations": ["C1", "C2", "C1+C2"], "cp_confidence": 0.95,
                     "bounds": [{"alpha": 0.1, "max_upper_bound": 0.12}, {"alpha": 0.05, "max_upper_bound": 0.07}]},
            "e2_3": {"benchmarks": ["ms_cxr_t", "imagenome_gold"], "primary_benchmark": "ms_cxr_t",
                     "reference_method": "ours", "comparators": ["B2.0", "B2.3"], "ni_margin": 0.03,
                     "familywise_alpha": 0.05, "bootstrap_n": 200, "ci_level": 0.95, "risk_coverage_points": 10},
            "e2_4": {"method": "ours", "strata": ["PA>PA", "AP_erect>AP_erect", "AP_supine>AP_supine", "PA>AP_supine"],
                     "tolerance_without_recal": 0.05, "criterion": "point", "cp_confidence": 0.95},
        },
    }
    d["paper2"].update(over)
    return d


def _decide(ds, lo, hi, qk, rng, p_ind=0.03):
    dec = np.where(ds > hi + qk, "worse", np.where(ds < lo - qk, "improved", "stable")).astype(object)
    ind = rng.random(len(ds)) < p_ind
    dec[ind] = "indeterminate"
    return dec, ind


def build(root: Path, seed: int = 0, n_subjects: int = 160, commit: str = "nogit") -> dict:
    rng = np.random.default_rng(seed)
    root = Path(root)
    subjects = [f"fx:q{i:03d}" for i in range(n_subjects)]
    split = pd.DataFrame({"subject_id": subjects,
                          "split": ["test" if i % 4 else "val" for i in range(n_subjects)],
                          "held_out_benchmark": [i % 8 == 1 for i in range(n_subjects)]})
    h = split_hash(split)
    trans = list(SHIFT)
    prows, srows, lrows = [], [], []
    for si, s in enumerate(subjects):
        for k in range(4):
            v0, v1 = trans[rng.choice(len(trans), p=[0.3, 0.3, 0.17, 0.17, 0.06])].split(">")
            pid = f"fx:t{si:03d}{k}>fx:t{si:03d}{k + 1}"
            prows.append({"pair_id": pid, "subject_id": s, "prior_study": f"fx:t{si:03d}{k}",
                          "current_study": f"fx:t{si:03d}{k + 1}", "prior_dicom": f"fx:i{si:03d}{k}",
                          "current_dicom": f"fx:i{si:03d}{k + 1}", "dt_days": 10.0, "v0": v0, "v1": v1,
                          "o0": "erect", "o1": "recumbent" if v1 == "AP" else "erect"})
            if k < 3:  # stable pairs
                pop = "C1" if (v0, v1) == ("AP", "AP") and k == 0 else "C2"
                for f in FINDINGS:
                    for z in ZONES:
                        srows.append({"pair_id": pid, "finding": f, "zone": z, "population": pop,
                                      "evidence_text_ids": ["fx:sent"]})
            else:  # benchmark pair with finding-level change labels
                bench = "ms_cxr_t" if si % 2 else "imagenome_gold"
                for f in FINDINGS:
                    lrows.append({"benchmark": bench, "pair_id": pid, "finding": f,
                                  "label": ["improved", "stable", "worse"][rng.integers(3)], "zone": None})
    pairs = pd.DataFrame(prows)
    stable = pd.DataFrame(srows)
    labels = pd.DataFrame(lrows)
    # every pair gets a delta per (finding, zone)
    rows = []
    lab = labels.set_index(["pair_id", "finding"])["label"]
    for p in pairs.itertuples():
        sh = SHIFT[f"{p.v0}>{p.v1}"]
        for f in FINDINGS:
            eff = {"worse": 3.0, "improved": -3.0}.get(lab.get((p.pair_id, f), "stable"), 0.0)
            for zi, z in enumerate(ZONES):
                rows.append({"pair_id": p.pair_id, "finding": f, "zone": z, "shift": sh,
                             "delta_s": float(rng.normal(sh, 1.0) + (eff if zi == 0 else 0.0)),
                             "stratum": f"{p.v0}>{p.v1}"})
    base = pd.DataFrame(rows)
    out = {"split_hash": h, "decisions": []}
    root.mkdir(parents=True, exist_ok=True)
    write_table("split", split, root / "split.parquet")
    (root / "split.sha256").write_text(h + "\n")
    write_table("pairs", pairs, root / "pairs.parquet")
    write_table("stable_pairs", stable, root / "stable.parquet", split_hash=h)
    labels.to_parquet(root / "labels.parquet", index=False)
    ds = base["delta_s"].to_numpy()
    for m, _score in METHODS:
        for a in ([None] if m == "B2.4" else [0.1, 0.05]):
            z = Z[a or 0.1]
            centre = base["shift"].to_numpy() if m in ("ours", "B2.3", "B2.2") else np.zeros(len(base))
            qk = np.full(len(base), 0.0 if m in ("B2.0",) else 0.05)
            lo, hi = centre - z, centre + z
            dec, ind = _decide(ds, lo, hi, qk, rng, p_ind=0.03 if m == "ours" else 0.0)
            d = base[["pair_id", "finding", "zone", "delta_s", "stratum"]].copy()
            if m == "B2.4":
                d["q_lo"] = d["q_hi"] = d["Q_k"] = np.nan
            else:
                d["q_lo"], d["q_hi"], d["Q_k"] = lo, hi, qk
            d["p_plus"] = d["p_minus"] = np.nan
            d["decision"] = dec
            d["reason"] = np.where(ind, "descriptor out of range", None)
            d["run_id"] = f"fx-{m}-{a}"
            d = d[["pair_id", "finding", "zone", "delta_s", "q_lo", "q_hi", "Q_k", "p_plus", "p_minus",
                   "decision", "reason", "stratum", "run_id"]]
            path = root / f"dec_{m}_{a}.parquet"
            write_table("p2_decisions", d, path, split_hash=h)
            out["decisions"].append({"method": m, "alpha": a, "path": str(path)})
    (root / "prereg.yaml").write_text(yaml.safe_dump(prereg_dict(commit, h)))
    out.update(prereg=str(root / "prereg.yaml"), split=str(root / "split.parquet"),
               split_hash_file=str(root / "split.sha256"), pairs=str(root / "pairs.parquet"),
               stable_pairs=str(root / "stable.parquet"), labels=str(root / "labels.parquet"))
    return out


def e22_config(paths: dict, root: Path) -> dict:
    return {"prereg": paths["prereg"], "split": paths["split"], "split_hash": paths["split_hash_file"],
            "pairs": paths["pairs"], "stable_pairs": paths["stable_pairs"], "decisions": paths["decisions"],
            "out_table": str(root / "reports/tables/e2_2.tex"), "out_figure": str(root / "reports/figures/e2_2.pdf"),
            "numbers": str(root / "NUMBERS.md"), "runs_dir": str(root / "runs")}
