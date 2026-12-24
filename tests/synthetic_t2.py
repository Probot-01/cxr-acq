"""Invented inputs for the T2.A1 and T2.A2 tests: rectangular lung and heart masks with known
geometry as C07 rows, C01 images, C05 split, C03 pairs, C04 retakes, C06 labels and made-up report
texts. Nothing here comes from a real record; identifiers are prefixed ``syn:``.

These stand in for the outputs of T2.B1 (zones) and T1.B1 (report reader N1) until those exist.
They follow the contracts in contracts/ (C06, C07) and the zone rule of T2.B1 (each lung split by
height into thirds, CP = lowest 15% of the lung in its lateral half, removed from the lower third).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cxr.shared.acquisition import rle_from_mask


@dataclass(frozen=True)
class Film:
    """Rectangles in pixel edges: columns [x0, x1), rows [y0, y1). Patient right lung on image left."""

    height: int = 200
    width: int = 220
    right: tuple[int, int, int, int] = (20, 80, 30, 190)     # x0, x1, y0, y1
    left: tuple[int, int, int, int] = (120, 180, 30, 190)
    heart: tuple[int, int, int, int] = (75, 125, 100, 170)   # centred on x = 100, the medial midpoint

    @property
    def thoracic_width(self) -> float:
        return float(self.left[1] - self.right[0])

    @property
    def medial_mid(self) -> float:
        return (self.right[1] + self.left[0]) / 2.0

    @property
    def g_insp(self) -> float:
        h = ((self.right[3] - self.right[2]) + (self.left[3] - self.left[2])) / 2.0
        return h / self.thoracic_width

    @property
    def g_rot(self) -> float:
        return ((self.heart[0] + self.heart[1]) / 2.0 - self.medial_mid) / self.thoracic_width


def _rect(h: int, w: int, x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def zone_masks(film: Film) -> dict[str, np.ndarray]:
    """The nine zones of one film, following the T2.B1 rule on rectangular lungs."""
    h, w = film.height, film.width
    out = {}
    for side, (x0, x1, y0, y1), lateral_low in (("R", film.right, True), ("L", film.left, False)):
        lung = _rect(h, w, x0, x1, y0, y1)
        third = (y1 - y0) / 3.0
        cuts = [y0, int(round(y0 + third)), int(round(y0 + 2 * third)), y1]
        cp_top = y1 - int(round(0.15 * (y1 - y0)))
        xm = (x0 + x1) // 2
        cp = _rect(h, w, x0, xm, cp_top, y1) if lateral_low else _rect(h, w, xm, x1, cp_top, y1)
        for name, a, b in (("UZ", cuts[0], cuts[1]), ("MZ", cuts[1], cuts[2]), ("LZ", cuts[2], cuts[3])):
            z = lung & _rect(h, w, 0, w, a, b)
            if name == "LZ":
                z &= ~cp
            out[side + name] = z
        out[side + "CP"] = cp
    out["CS"] = _rect(h, w, *film.heart)
    return out


def c07_rows(dicom_id: str, film: Film, rca: float = 0.85, quality_ok: bool = True) -> list[dict]:
    rows = []
    for z, m in zone_masks(film).items():
        ys, xs = np.nonzero(m)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else [0, 0, 0, 0]
        rows.append({"dicom_id": dicom_id, "zone": z, "area_px": int(m.sum()), "bbox": bbox, "rca_dice": rca,
                     "quality_ok": quality_ok, "mask_rle": rle_from_mask(m)})
    return rows


def image_row(dicom_id: str, subject: str, study: str, view: str, posture: str, film: Film) -> dict:
    return {"dicom_id": dicom_id, "subject_id": subject, "study_id": study, "source": "syn", "view": view,
            "posture": posture, "study_date": pd.Timestamp("2020-01-01"), "study_time": "08:00:00",
            "rows": film.height, "cols": film.width, "path": f"syn/{dicom_id}.jpg", "is_frontal": True}


def acquisition_world(n_subjects: int = 160, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Images, zones and split for an end-to-end T2.A1 run. AP films are taken with shallower
    inspiration (shorter lungs) and more rotation spread than PA films, as expected in practice.
    Splits: 70% fit, 10% val, 10% cal_p2, 10% test."""
    rng = np.random.default_rng(seed)
    img, zon, split = [], [], []
    for i in range(n_subjects):
        s = f"syn:p{i:03d}"
        k = i % 10
        split.append({"subject_id": s, "split": "fit" if k < 7 else ("val" if k == 7 else
                      ("cal_p2" if k == 8 else "test")), "held_out_benchmark": False})
        for j in range(2):
            view = "AP" if (i + j) % 2 else "PA"
            posture = "recumbent" if view == "AP" else "erect"
            top = int(rng.integers(55, 75)) if view == "AP" else int(rng.integers(20, 40))
            shift = int(rng.integers(-8, 9)) if view == "AP" else int(rng.integers(-3, 4))
            film = Film(right=(20, 80, top, 190), left=(120, 180, top, 190),
                        heart=(75 + shift, 125 + shift, 110, 170))
            d = f"syn:d{i:03d}{j}"
            img.append(image_row(d, s, f"syn:s{i:03d}{j}", view, posture, film))
            zon += c07_rows(d, film, rca=float(rng.uniform(0.75, 0.95)))
    # one image with failed mask quality and one without zones
    zon = [{**r, "quality_ok": False, "rca_dice": 0.5} if r["dicom_id"] == "syn:d0000" else r for r in zon]
    zon = [r for r in zon if r["dicom_id"] != "syn:d0010"]
    return {"images": pd.DataFrame(img), "zones": pd.DataFrame(zon), "split": pd.DataFrame(split)}


# ------------------------------------------------------------------------------------------------
# T2.A2: pairs, labels and made-up reports
# ------------------------------------------------------------------------------------------------

REPORTS = {
    # current report text by case; {prior} reports are irrelevant to N2 (only the current report counts)
    "stable_finding": "FINDINGS: Small right pleural effusion is unchanged. Heart size is normal.\n"
                      "IMPRESSION: Unchanged small right effusion.",
    "study_wide": "FINDINGS: Mild cardiomegaly. Small left pleural effusion.\nIMPRESSION: No interval change.",
    "silent": "FINDINGS: Small right pleural effusion. No pneumothorax.\nIMPRESSION: Small right effusion.",
    "changed": "FINDINGS: Right pleural effusion has increased. Lungs otherwise unchanged.\n"
               "IMPRESSION: Increased right effusion.",
    "negated_change": "FINDINGS: No new consolidation. Right pleural effusion is stable.\n"
                      "IMPRESSION: Stable right effusion, no new consolidation.",
    "negated_stable": "FINDINGS: Right pleural effusion is no longer stable and appears larger.\n"
                      "IMPRESSION: Larger right effusion.",
    "other_subject": "FINDINGS: Mediastinal contours are unchanged. Small right pleural effusion.\n"
                     "IMPRESSION: Small right effusion.",
    "imagenome_worse": "FINDINGS: Right pleural effusion is unchanged.\nIMPRESSION: No interval change.",
}


def n2_world() -> dict[str, object]:
    """One pair per REPORTS case (patient i, studies a -> b), C06 labels for the current studies,
    one accepted retake, an ImaGenome relation table, and the split (all fit except one test patient)."""
    cases = list(REPORTS)
    pairs, studies, labels, split, texts = [], [], [], [], {}
    for i, case in enumerate(cases):
        s, a, b = f"syn:p{i}", f"syn:s{i}a", f"syn:s{i}b"
        split.append({"subject_id": s, "split": "fit", "held_out_benchmark": False})
        v0, v1 = ("PA", "AP") if i % 2 else ("AP", "AP")
        pairs.append({"pair_id": f"{a}>{b}", "subject_id": s, "prior_study": a, "current_study": b,
                      "prior_dicom": f"syn:d{i}a", "current_dicom": f"syn:d{i}b", "dt_days": 3.0,
                      "v0": v0, "v1": v1, "o0": "erect", "o1": "recumbent"})
        for k, st in enumerate((a, b)):
            studies.append({"study_id": st, "subject_id": s, "study_datetime": pd.Timestamp("2020-01-01")
                            + pd.Timedelta(days=3 * k), "order_in_patient": k + 1, "n_frontal": 1,
                            "report_path": f"reports/{st.replace(':', '_')}.txt"})
        texts[f"reports/{b.replace(':', '_')}.txt"] = REPORTS[case]
        texts[f"reports/{a.replace(':', '_')}.txt"] = "FINDINGS: Small right pleural effusion."
        # N1 stand-in: effusion mentioned on the right (RLZ, RCP); cardiac silhouette per case
        for z in ("RUZ", "RMZ", "RLZ", "RCP", "LUZ", "LMZ", "LLZ", "LCP"):
            mentioned = z in ("RLZ", "RCP") or (case == "study_wide" and z in ("LLZ", "LCP"))
            labels.append({"study_id": b, "finding": "pleural_effusion", "zone": z,
                           "state": "POS" if mentioned else "UNM", "zone_inferred": False, "source": "text",
                           "sentence_ids": [0] if mentioned else []})
        cs_state = "POS" if case == "study_wide" else ("NEG" if case == "stable_finding" else "UNM")
        labels.append({"study_id": b, "finding": "enlarged_cardiac_silhouette", "zone": "CS", "state": cs_state,
                       "zone_inferred": False, "source": "text", "sentence_ids": [] if cs_state == "UNM" else [1]})
        if case == "negated_change":
            for z in ("RUZ", "RMZ", "RLZ", "LUZ", "LMZ", "LLZ"):
                labels.append({"study_id": b, "finding": "consolidation", "zone": z, "state": "NEG",
                               "zone_inferred": True, "source": "text", "sentence_ids": [0]})
    # a test patient whose pair must never be read
    split.append({"subject_id": "syn:pt", "split": "test", "held_out_benchmark": False})
    pairs.append({"pair_id": "syn:sTa>syn:sTb", "subject_id": "syn:pt", "prior_study": "syn:sTa",
                  "current_study": "syn:sTb", "prior_dicom": "syn:dTa", "current_dicom": "syn:dTb", "dt_days": 3.0,
                  "v0": "PA", "v1": "PA", "o0": "erect", "o1": "erect"})
    retakes = pd.DataFrame([
        {"retake_id": "syn:r0", "study_id": "syn:s0b", "dicom_a": "syn:d0b", "dicom_b": "syn:d0b2",
         "dt_minutes": 10.0, "accepted_c1": True},
        {"retake_id": "syn:r1", "study_id": "syn:s1b", "dicom_a": "syn:d1b", "dicom_b": "syn:d1b2",
         "dt_minutes": 200.0, "accepted_c1": False},
    ])
    ig = pd.DataFrame([{"prior_study": "syn:s7a", "current_study": "syn:s7b", "finding": "pleural_effusion",
                        "zone": "RCP", "relation": "worsened"}])
    assert cases[7] == "imagenome_worse"
    return {"pairs": pd.DataFrame(pairs), "studies": pd.DataFrame(studies), "labels": pd.DataFrame(labels),
            "split": pd.DataFrame(split), "retakes": retakes, "imagenome": ig, "texts": texts, "cases": cases}
