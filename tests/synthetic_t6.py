"""Invented T6.A1 inputs on top of tests/p2_eval_synth.py: C02 studies with made-up report texts,
C01 frontal images and C10 descriptors. Nothing here comes from a real record.

* Technique cues: a study's film is "rotated" when |g_rot| > 0.1 and has "low lung volumes" when
  g_insp < 0.9; the report says so with 85% probability (and 5% false mentions), so the descriptor
  AUROC for the cue is well above 0.7. Some reports negate the cue ("No rotation.").
* Change claims: benchmark pairs (labels file) get a claim "increased/decreased <finding>" with no
  zone; stable pairs sometimes get a spurious "Worsening <finding>." claim. A worse label shifts
  Delta s in RLZ only, so zone_rule "all" leaves true-change claims unflagged and spurious claims
  on stable pairs mostly flagged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cxr.shared.io import write_table
from tests.p2_eval_synth import build

TERM = {"pleural_effusion": "pleural effusion", "consolidation": "consolidation"}


def build_t6(root: Path, seed: int = 1) -> dict:
    paths = build(Path(root) / "in")
    root = Path(root)
    rng = np.random.default_rng(seed)
    pairs = pd.read_parquet(paths["pairs"])
    labels = pd.read_parquet(paths["labels"])
    lab = {(r.pair_id, r.finding): r.label for r in labels.itertuples()}
    studies, images, acq = [], [], []
    cur_of = {r.current_study: r for r in pairs.itertuples()}
    all_studies = sorted(set(pairs["prior_study"]) | set(pairs["current_study"]))
    subj = {**dict(zip(pairs["prior_study"], pairs["subject_id"], strict=True)),
            **dict(zip(pairs["current_study"], pairs["subject_id"], strict=True))}
    rep_dir = root / "reports_raw"
    for i, st in enumerate(all_studies):
        g_rot = float(rng.normal(0, 0.1))
        g_insp = float(rng.normal(1.0, 0.12))
        rot = abs(g_rot) > 0.1
        low = g_insp < 0.9
        tech = []
        if (rot and rng.random() < 0.85) or (not rot and rng.random() < 0.05):
            tech.append("Patient is rotated.")
        elif rng.random() < 0.2:
            tech.append("No rotation.")
        if (low and rng.random() < 0.85) or (not low and rng.random() < 0.05):
            tech.append("Low lung volumes.")
        tech.append("Portable AP view." if rng.random() < 0.5 else "PA and lateral views.")
        findings = []
        p = cur_of.get(st)
        if p is not None:
            for f, term in TERM.items():
                lbl = lab.get((p.pair_id, f))
                if lbl == "worse":
                    findings.append(f"Increased {term}.")
                elif lbl == "improved":
                    findings.append(f"Decreased {term}.")
                elif lbl == "stable":
                    findings.append(f"Worsening {term}." if rng.random() < 0.5 else f"Unchanged {term}.")
                elif rng.random() < 0.15:
                    findings.append(f"Worsening {term}.")
        findings.append("No new pneumothorax.")
        text = "TECHNIQUE: " + " ".join(tech) + "\nFINDINGS: " + " ".join(findings) + "\nIMPRESSION: See above.\n"
        rel = f"{st.replace(':', '_')}.txt"
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / rel).write_text(text)
        studies.append({"study_id": st, "subject_id": subj[st], "study_datetime": pd.Timestamp("2020-01-01")
                        + pd.Timedelta(days=i), "order_in_patient": int(st[-1]) + 1, "n_frontal": 1,
                        "report_path": rel})
        did = f"fx:img{i:05d}"
        images.append({"dicom_id": did, "subject_id": subj[st], "study_id": st, "source": "fx", "view": "PA",
                       "posture": "erect", "study_date": pd.Timestamp("2020-01-01"), "study_time": "08:00:00",
                       "rows": 2048, "cols": 2048, "path": f"fx/{did}.jpg", "is_frontal": True})
        acq.append({"dicom_id": did, "view": "PA", "posture": "erect", "g_insp": g_insp, "g_rot": g_rot,
                    "lung_ratio": 0.5, "lung_area": 0.25, "rca": 0.5, "ood_flag": False})
    write_table("studies", pd.DataFrame(studies), root / "studies.parquet")
    write_table("images", pd.DataFrame(images), root / "images.parquet")
    write_table("acq", pd.DataFrame(acq), root / "acq.parquet")
    pre = yaml.safe_load(Path(paths["prereg"]).read_text())
    pre["paper2"]["e2_5"] = {"method": "ours", "auroc_threshold": 0.7, "auroc_criterion": "point",
                             "zone_rule": "all", "benchmark": "ms_cxr_t", "bootstrap_n": 200, "ci_level": 0.95}
    Path(paths["prereg"]).write_text(yaml.safe_dump(pre))
    paths.update(studies=str(root / "studies.parquet"), images=str(root / "images.parquet"),
                 acq=str(root / "acq.parquet"), report_root=str(rep_dir))
    return paths


def e25_config(paths: dict, root: Path, repo: Path) -> dict:
    cfg = yaml.safe_load((repo / "configs/paper2/t6a1_e25.yaml").read_text())
    ours = next(d for d in paths["decisions"] if d["method"] == "ours" and d["alpha"] == 0.1)
    cfg.update(prereg=paths["prereg"], split=paths["split"], split_hash=paths["split_hash_file"],
               pairs=paths["pairs"], studies=paths["studies"], images=paths["images"], acq=paths["acq"],
               report_root=paths["report_root"], n2_config=str(repo / "configs/paper2/n2.yaml"),
               decisions=ours, labels=paths["labels"],
               out_table=str(root / "reports/tables/e2_5.tex"), out_claims=str(root / "reports/tables/e2_5_claims.csv"),
               out_audit_sheet=str(root / "reports/tables/n5_audit.csv"),
               out_audit_metrics=str(root / "reports/tables/n5_audit_metrics.csv"),
               numbers=str(root / "NUMBERS.md"), runs_dir=str(root / "runs"))
    return cfg
