"""T2.A1 acquisition descriptors on synthetic masks with known geometry (tests/synthetic_t2.py)."""

import numpy as np
import pandas as pd
import pytest

from cxr.shared.acquisition import (
    AcqSettings,
    ap_vs_pa_inspiration,
    apply_ood,
    descriptors_from_zones,
    fit_ood_bounds,
    image_geometry,
    label_auroc,
    rle_from_mask,
    segments_from_mask,
    segments_from_rle,
    to_c10,
)
from cxr.shared.contracts import get_contract, validate
from tests.synthetic_t2 import Film, acquisition_world, c07_rows, image_row, zone_masks


def _geo(film: Film, **kw):
    z = zone_masks(film)
    right = segments_from_mask(z["RUZ"] | z["RMZ"] | z["RLZ"] | z["RCP"])
    left = segments_from_mask(z["LUZ"] | z["LMZ"] | z["LLZ"] | z["LCP"])
    return image_geometry(right, left, segments_from_mask(z["CS"]), film.height, film.width, **kw)


def test_rle_roundtrip_matches_chexmask_convention():
    rng = np.random.default_rng(0)
    m = rng.random((13, 17)) > 0.6
    rle = rle_from_mask(m)
    # CheXmask decoder: starts are 1-based in the flattened row-major image
    vals = np.array(rle.split(), dtype=int)
    dec = np.zeros(m.size, dtype=bool)
    for s, n in zip(vals[0::2], vals[1::2], strict=True):
        dec[s - 1:s - 1 + n] = True
    assert (dec.reshape(m.shape) == m).all()
    a = segments_from_rle(rle, *m.shape)
    b = segments_from_mask(m)
    assert (a == b).all()


def test_rle_runs_wrapping_rows_are_split():
    m = np.zeros((3, 4), dtype=bool)
    m.ravel()[2:9] = True  # row 0 cols 2-3, row 1 all, row 2 col 0
    seg = segments_from_rle(rle_from_mask(m), 3, 4)
    assert seg.tolist() == [[0, 2, 4], [1, 0, 4], [2, 0, 1]]


def test_rle_rejects_malformed():
    with pytest.raises(ValueError):
        segments_from_rle("1 2 3", 4, 4)
    with pytest.raises(ValueError):
        segments_from_rle("15 5", 4, 4)


def test_known_geometry_is_recovered_exactly():
    film = Film()
    g = _geo(film)
    assert g.reason is None
    assert g.g_insp == pytest.approx(film.g_insp)        # 160 / 160
    assert g.g_rot == pytest.approx(film.g_rot)          # centred heart: 0
    assert g.lung_ratio == pytest.approx(1.0)
    assert g.lung_area == pytest.approx(2 * 60 * 160 / (200 * 220))


@pytest.mark.parametrize("shift", [-12, -5, 7, 15])
def test_shifted_heart_offset_within_2_percent(shift):
    film = Film(heart=(75 + shift, 125 + shift, 100, 170))
    g = _geo(film)
    assert g.g_rot == pytest.approx(shift / film.thoracic_width, rel=0.02)
    assert np.sign(g.g_rot) == np.sign(shift)


@pytest.mark.parametrize("top", [30, 60, 90])
def test_shortened_lungs_within_2_percent(top):
    film = Film(right=(20, 80, top, 190), left=(120, 180, top, 190))
    g = _geo(film)
    assert g.g_insp == pytest.approx(film.g_insp, rel=0.02)


def test_shorter_lungs_give_lower_g_insp():
    assert _geo(Film(right=(20, 80, 70, 190), left=(120, 180, 70, 190))).g_insp < _geo(Film()).g_insp


def test_pixel_aspect_scales_only_g_insp():
    base, wide = _geo(Film()), _geo(Film(), pixel_aspect=0.8)
    assert wide.g_insp == pytest.approx(0.8 * base.g_insp)
    assert (wide.g_rot, wide.lung_ratio, wide.lung_area) == (base.g_rot, base.lung_ratio, base.lung_area)


def test_lung_ratio_and_flip():
    film = Film(right=(20, 70, 30, 190), left=(120, 180, 30, 190))  # right lung 50 wide, left 60
    g = _geo(film)
    assert g.lung_ratio == pytest.approx(50 / 60)
    # horizontally flipped film: same values, rotation sign reversed
    shifted = Film(right=(20, 70, 30, 190), left=(120, 180, 30, 190), heart=(90, 140, 100, 170))
    z = zone_masks(shifted)
    flip = {k: v[:, ::-1] for k, v in z.items()}
    gr = image_geometry(segments_from_mask(flip["RUZ"] | flip["RMZ"] | flip["RLZ"] | flip["RCP"]),
                        segments_from_mask(flip["LUZ"] | flip["LMZ"] | flip["LLZ"] | flip["LCP"]),
                        segments_from_mask(flip["CS"]), shifted.height, shifted.width)
    g0 = _geo(shifted)
    assert gr.g_insp == pytest.approx(g0.g_insp)
    assert gr.lung_ratio == pytest.approx(g0.lung_ratio)
    assert gr.g_rot == pytest.approx(-g0.g_rot)


def test_missing_structures_give_nan_and_reason():
    film = Film()
    z = zone_masks(film)
    empty = np.zeros((0, 3), dtype=np.int64)
    right = segments_from_mask(z["RUZ"] | z["RMZ"] | z["RLZ"] | z["RCP"])
    left = segments_from_mask(z["LUZ"] | z["LMZ"] | z["LLZ"] | z["LCP"])
    g = image_geometry(right, empty, segments_from_mask(z["CS"]), film.height, film.width)
    assert np.isnan(g.g_insp) and g.reason
    g = image_geometry(right, left, empty, film.height, film.width)
    assert np.isnan(g.g_rot) and not np.isnan(g.g_insp) and "heart" in g.reason


def test_descriptors_from_c07_rows_and_c10_contract():
    films = {"syn:a": Film(), "syn:b": Film(heart=(85, 135, 100, 170))}
    zones = pd.DataFrame([r for d, f in films.items() for r in c07_rows(d, f)])
    validate(zones, get_contract("zones"))
    images = pd.DataFrame([image_row(d, "syn:p", "syn:s", "PA", "erect", f) for d, f in films.items()]
                          + [image_row("syn:none", "syn:p", "syn:s", "AP", "unknown", Film())])
    desc = descriptors_from_zones(zones, images)
    d = desc.set_index("dicom_id")
    assert d.loc["syn:a", "g_rot"] == pytest.approx(0.0)
    assert d.loc["syn:b", "g_rot"] == pytest.approx(10 / 160)
    assert d.loc["syn:a", "rca"] == pytest.approx(0.85)
    assert d.loc["syn:none", "reason"] == "no zones" and np.isnan(d.loc["syn:none", "g_insp"])
    acq = to_c10(apply_ood(desc, {"g_insp": (0.5, 2.0)}))
    validate(acq, get_contract("acq"))
    assert acq.set_index("dicom_id").loc["syn:none", "ood_flag"]  # missing descriptor -> OOD


def test_quality_failure_gives_no_descriptors():
    zones = pd.DataFrame(c07_rows("syn:q", Film(), rca=0.5, quality_ok=False))
    images = pd.DataFrame([image_row("syn:q", "syn:p", "syn:s", "PA", "erect", Film())])
    d = descriptors_from_zones(zones, images).iloc[0]
    assert d["reason"] == "mask quality" and np.isnan(d["g_insp"]) and d["rca"] == pytest.approx(0.5)
    d = descriptors_from_zones(zones, images, AcqSettings(require_quality_ok=False)).iloc[0]
    assert d["reason"] is None and not np.isnan(d["g_insp"])


def test_ood_bounds_use_fit_only():
    desc = pd.DataFrame({"dicom_id": [f"d{i}" for i in range(300)],
                         "g_insp": np.r_[np.linspace(0, 1, 200), np.linspace(5, 6, 100)]})
    st = AcqSettings(ood_columns=["g_insp"], min_fit_images=100)
    b = fit_ood_bounds(desc, [f"d{i}" for i in range(200)], st)
    assert b["g_insp"][0] == pytest.approx(0.01) and b["g_insp"][1] == pytest.approx(0.99)
    flagged = apply_ood(desc, b)
    assert flagged["ood_flag"].iloc[200:].all()            # non-fit values far outside fit range
    assert flagged["ood_flag"].iloc[:200].mean() == pytest.approx(0.02, abs=0.011)
    with pytest.raises(ValueError):
        fit_ood_bounds(desc, ["d0"], st)


def test_ap_lower_than_pa_on_synthetic_world():
    w = acquisition_world()
    desc = descriptors_from_zones(w["zones"], w["images"])
    check = ap_vs_pa_inspiration(desc)
    assert check["ap_lower"] is True


def test_label_auroc_is_half_for_unrelated_and_one_for_leaking_descriptor():
    n = 200
    rng = np.random.default_rng(1)
    y = np.arange(n) % 2
    acq = pd.DataFrame({"dicom_id": [f"d{i}" for i in range(n)], "g_insp": rng.normal(size=n),
                        "g_rot": y + 0.01 * rng.normal(size=n)})
    images = pd.DataFrame({"dicom_id": acq["dicom_id"], "study_id": [f"s{i}" for i in range(n)]})
    labels = pd.DataFrame({"study_id": images["study_id"], "finding": "pleural_effusion", "zone": "RCP",
                           "state": np.where(y == 1, "POS", "NEG")})
    # an extra UNM-only study must be left out, never counted as NEG
    labels = pd.concat([labels, pd.DataFrame([{"study_id": "s0", "finding": "consolidation", "zone": "RUZ",
                                               "state": "UNM"}])])
    auc = label_auroc(acq, images, labels, columns=["g_insp", "g_rot"]).set_index("descriptor")
    assert abs(auc.loc["g_insp", "auroc"] - 0.5) < 0.12
    assert auc.loc["g_rot", "auroc"] == pytest.approx(1.0)
    assert set(auc["finding"]) == {"pleural_effusion"}
