"""Scores of N1 against the gold sets (T1.B2, unit 2): every rule of D-T1B2-2 worked out by hand. Invented data only."""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

import cxr.shared.n1_validation as v
import cxr.shared.reports_n1 as n1
from cxr.stats.resampling import cluster_weights
from tests.synthetic_n1 import ATE, CON, EFF, HEART, NOD, OED, OPA, PTX
from tests.synthetic_n1_gold import SYNTHETIC_CONFIG

FIXED = [5101, 5102, 5103]
SEEDS = list(dict.fromkeys(FIXED + [int(s) for s in os.environ.get("N1_TEST_SEEDS", "").replace(",", " ").split()]))
BAR = ["POS", "NEG", "UNM"]
WORKED = {"POS>POS": 2, "POS>UNM": 1, "NEG>NEG": 3, "NEG>UNM": 1, "UNM>NEG": 1, "UNM>UNM": 2}
ALL_RIGHT = {"POS>POS": 40, "NEG>NEG": 40, "UNM>UNM": 40}


def cases(counts, finding=EFF, start=0, aside="", marked=False, **more):
    """{"gold>n1": how many studies} -> cases, one patient for each study."""
    rows = [(f"syn:{start + i:08d}", f"syn:{900000 + start + i:08d}", *pair.split(">"))
            for i, pair in enumerate(p for p, n in counts.items() for _ in range(n))]
    t = pd.DataFrame(rows, columns=["study_id", "subject_id", "gold", "n1"])
    return t.assign(finding=finding, aside=aside, marked=marked, **more)


def join(*parts):
    return pd.concat(parts, ignore_index=True)


def table(gold_set, c, zones=None, **changes):
    """The metric table with small bootstrap settings, indexed by (level, rules, finding)."""
    settings = {"unc_is_pos": True, "min_gold": 1, "bar": 0.8, "ci": 0.95} | changes
    patients = sorted(set(c["subject_id"]))
    weights = cluster_weights(np.array(patients), settings.pop("n_boot", 50), 0)
    z = c.iloc[:0].assign(zone="", zone_inferred=False) if zones is None else zones
    return v.metric_table(gold_set, c, z, patients, weights, **settings).set_index(["level", "rules", "finding"])


def one(counts):
    c = cases(counts)
    return {k: float(x) for k, x in v.scores(v.count_tables(c, sorted(c["subject_id"])).sum(axis=0)).items()}


# --- 2.1 scores ----------------------------------------------------------------------------------------------------

def test_worked_example_of_the_plan():
    s = one(WORKED)
    assert (s["f1_pos"], s["f1_neg"], s["f1_unm"]) == pytest.approx((4 / 5, 6 / 8, 4 / 7))
    assert s["macro_f1"] == pytest.approx((4 / 5 + 6 / 8 + 4 / 7) / 3) and round(s["macro_f1"], 3) == 0.707
    assert (s["neg_as_unm"], s["unm_as_neg"]) == pytest.approx((1 / 4, 1 / 3))
    assert (s["precision_pos"], s["recall_pos"]) == pytest.approx((1, 2 / 3))


@pytest.mark.parametrize("seed", SEEDS)
def test_scores_equal_scikit_learn(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(60, 300))
    c = pd.DataFrame({"study_id": range(n), "subject_id": rng.integers(0, n // 3, n).astype(str),
                      "gold": rng.choice(n1.STATE_ORDER, n), "n1": rng.choice(n1.STATE_ORDER, n)})
    s = v.scores(v.count_tables(c, sorted(set(c["subject_id"]))).sum(axis=0))
    c = c[c["gold"] != "UNC"]                                 # UNC of N1 stays, and is wrong
    how = {"labels": BAR, "average": None, "zero_division": np.nan}
    for name, f in (("precision", precision_score), ("recall", recall_score), ("f1", f1_score)):
        assert [s[f"{name}_{x.lower()}"] for x in BAR] == pytest.approx(list(f(c["gold"], c["n1"], **how)))


def test_gold_unc_is_left_out_of_the_bar_and_reported():
    c = cases(ALL_RIGHT | {"UNC>POS": 5, "UNC>NEG": 2, "UNC>UNM": 1})
    r = table("lunguage", c).loc[("study", "bar", EFF)]
    assert r["macro_f1"] == 1 and (r["unc"], r["unc_as_pos"], r["unc_as_neg"], r["unc_as_unm"]) == (8, 5, 2, 1)
    assert (r["n1_pos"], r["n1_neg"], r["n1_unm"]) == (40, 40, 40)


def test_unc_of_n1_is_wrong_in_lunguage_and_pos_in_imagenome():
    c = cases({"POS>POS": 6, "POS>UNC": 4, "NEG>NEG": 9, "NEG>UNC": 1, "UNM>UNM": 10})
    lung, ima = table("lunguage", c), table("imagenome", c)
    want = 2 * 6 / (10 + 6)
    assert lung.loc[("study", "bar", EFF), "f1_pos"] == pytest.approx(want)
    assert ima.loc[("study", "strict_unc", EFF), "f1_pos"] == pytest.approx(want)
    assert ima.loc[("study", "bar", EFF), "f1_pos"] == pytest.approx(2 * 10 / (10 + 11))
    assert "strict_unc" not in lung.index.get_level_values("rules")
    off = table("imagenome", c, unc_is_pos=False)
    assert off.loc[("study", "bar", EFF), "f1_pos"] == pytest.approx(want)


def test_a_state_that_n1_never_gives():
    s = one({"POS>UNM": 3, "NEG>NEG": 3, "UNM>UNM": 3})
    assert np.isnan(s["precision_pos"]) and (s["recall_pos"], s["f1_pos"]) == (0, 0)
    assert s["macro_f1"] == pytest.approx((0 + 1 + 6 / 9) / 3)


def test_a_state_without_gold_has_no_value():
    s = one({"POS>POS": 3, "UNM>NEG": 1, "UNM>UNM": 3})
    assert np.isnan(s["f1_neg"]) and np.isnan(s["macro_f1"]) and np.isnan(s["neg_as_unm"])


def test_swapped_neg_and_unm_score_lower():
    swap = {"NEG": "UNM", "UNM": "NEG"}
    c = cases(ALL_RIGHT)
    c["n1"] = c["n1"].replace(swap)
    r = table("lunguage", c).loc[("study", "bar", EFF)]
    assert r["macro_f1"] == pytest.approx(1 / 3) and (r["neg_as_unm"], r["unm_as_neg"]) == (1, 1)
    assert r["result"] == "below the bar"


def test_overall_is_the_mean_of_the_findings_with_enough_gold():
    c = join(cases(ALL_RIGHT), cases({"POS>UNM": 40, "NEG>NEG": 40, "UNM>UNM": 40}, PTX, 200),
             cases({"POS>POS": 29, "NEG>NEG": 40, "UNM>UNM": 40}, NOD, 400))
    t = table("lunguage", c, min_gold=30)
    weak = (0 + 1 + 80 / 120) / 3
    assert t.loc[("study", "bar", "all"), "macro_f1"] == pytest.approx((1 + weak) / 2)
    assert t.loc[("study", "bar", "all"), "n_findings"] == 2
    assert t.loc[("study", "bar", NOD), "result"] == "not enough gold"


def test_overall_without_any_finding_is_empty():
    t = table("lunguage", cases(WORKED), min_gold=30)
    assert np.isnan(t.loc[("study", "bar", "all"), "macro_f1"]) and t.loc[("study", "bar", "all"), "n_findings"] == 0


# --- 2.2 intervals -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", SEEDS)
def test_intervals_equal_a_slow_direct_calculation(seed):
    rng = np.random.default_rng(seed)
    c = pd.DataFrame({"study_id": range(90), "subject_id": [f"p{i:02d}" for i in rng.integers(0, 30, 90)],
                      "gold": rng.choice(BAR, 90), "n1": rng.choice(n1.STATE_ORDER, 90)})
    patients = sorted(set(c["subject_id"]))
    weights = cluster_weights(np.array(patients), 40, seed)
    fast = v.scores(v.resample(v.count_tables(c, patients), weights))
    for b, w in enumerate(weights):
        times = c["subject_id"].map(dict(zip(patients, w, strict=True)))
        rows = c.loc[c.index.repeat(times)]                   # the patients drawn, copied row by row
        slow = f1_score(rows["gold"], rows["n1"], labels=BAR, average=None, zero_division=np.nan)
        assert fast["macro_f1"][b] == pytest.approx(slow.mean(), nan_ok=True)
    lo, hi, n = v.interval(fast["macro_f1"], 0.95)
    assert (lo, hi) == pytest.approx(tuple(np.quantile(fast["macro_f1"], [0.025, 0.975]))) and n == 40


def test_shared_errors_of_a_patient_make_the_interval_wider():
    alone = cases({"POS>POS": 60, "POS>UNM": 20, "NEG>NEG": 80, "UNM>UNM": 80})
    together = alone.sort_values(["gold", "n1"]).reset_index(drop=True)
    together["subject_id"] = [f"syn:{i // 10:08d}" for i in range(len(together))]      # ten studies for each patient
    a, b = (table("lunguage", c, n_boot=2000).loc[("study", "bar", EFF)] for c in (alone, together))
    assert a["f1_pos"] == b["f1_pos"]
    assert b["f1_pos_high"] - b["f1_pos_low"] > 2 * (a["f1_pos_high"] - a["f1_pos_low"])


def test_same_seed_same_intervals():
    c = cases({"POS>POS": 30, "POS>UNM": 9, "NEG>NEG": 31, "UNM>UNM": 33, "UNM>NEG": 4})
    pd.testing.assert_frame_equal(table("lunguage", c), table("lunguage", c))


def test_a_resample_without_a_state_is_not_usable():
    c = cases({"POS>POS": 1, "NEG>NEG": 9, "UNM>UNM": 9})
    r = table("lunguage", c, n_boot=500).loc[("study", "bar", EFF)]
    assert 200 < r["macro_f1_resamples"] < 450                # about 64% of the resamples hold the only positive one
    assert (r["macro_f1_low"], r["macro_f1_high"]) == (1, 1)
    assert v.interval(np.array([np.nan, 0.5]), 0.95)[2] == 1 and np.isnan(v.interval(np.array([0.5]), 0.95)[0])


# --- 2.3 rules and enough gold ---------------------------------------------------------------------------------------

def test_resolved_findings_are_shown_with_and_without_the_rule():
    c = join(cases(ALL_RIGHT, PTX), cases({"POS>NEG": 10}, PTX, 500, aside="resolved"))
    t = table("lunguage", c, min_gold=30)
    assert t.loc[("study", "bar", PTX), ["macro_f1", "set_aside"]].tolist() == [1, 10]
    with_them = (2 * 40 / (50 + 40) + 2 * 40 / (40 + 50) + 1) / 3
    assert t.loc[("study", "with_resolved", PTX), "macro_f1"] == pytest.approx(with_them)
    assert t.loc[("study", "with_resolved", PTX), "set_aside"] == 0


def test_lung_opacity_is_shown_with_and_without_the_rule_and_has_its_note():
    c = join(cases(ALL_RIGHT | {"NEG>POS": 10}, OPA), cases({"POS>POS": 20}, OPA, 500, aside="opacity"),
             cases(ALL_RIGHT, CON, 900))
    t = table("imagenome", c)
    assert t.loc[("study", "bar", OPA), "precision_pos"] == pytest.approx(40 / 50)
    assert t.loc[("study", "with_opacity", OPA), "precision_pos"] == pytest.approx(60 / 70)
    assert "only lower" in t.loc[("study", "bar", OPA), "note"] and t.loc[("study", "bar", CON), "note"] == ""
    assert ("study", "with_opacity", CON) not in t.index                   # the rule concerns lung opacity only


def test_marked_cases_get_a_second_score_without_them():
    c = join(cases(ALL_RIGHT, ATE), cases({"POS>UNM": 10}, ATE, 500, marked=True))
    t = table("lunguage", c)
    assert t.loc[("study", "bar", ATE), "recall_pos"] == pytest.approx(0.8)
    assert t.loc[("study", "without_marked", ATE), "recall_pos"] == 1
    assert t.loc[("study", "bar", ATE), "marked"] == 10
    assert "without_marked" not in table("imagenome", c).index.get_level_values("rules")


@pytest.mark.parametrize("n,result", [(29, "not enough gold"), (30, "reaches the bar"), (31, "reaches the bar")])
@pytest.mark.parametrize("state", BAR)
def test_enough_gold_is_counted_after_setting_aside(state, n, result):
    c = join(cases(ALL_RIGHT | {f"{state}>{state}": n}, OED),
             cases({f"{state}>{state}": 50}, OED, 500, aside="resolved"))
    r = table("lunguage", c, min_gold=30).loc[("study", "bar", OED)]
    assert r["result"] == result and np.isnan(r["macro_f1"]) == (n < 30)
    assert (r[state.lower()], r[f"patients_{state.lower()}"]) == (n, n)


@pytest.mark.parametrize("right,result", [(80, "reaches the bar"), (79, "below the bar")])
def test_exactly_the_bar_is_enough(right, result):
    wrong = 100 - right                                       # each state has the same number of errors, in a circle
    c = cases({"POS>POS": right, "POS>NEG": wrong, "NEG>NEG": right, "NEG>UNM": wrong, "UNM>UNM": right,
               "UNM>POS": wrong})
    r = table("lunguage", c).loc[("study", "bar", EFF)]
    assert r["macro_f1"] == pytest.approx(right / 100) and r["result"] == result


# --- 2.4 N1 on the gold studies --------------------------------------------------------------------------------------

@pytest.fixture
def reader():
    n1.configure(SYNTHETIC_CONFIG)
    return n1


def _label(texts):
    """{study: raw text, or (None, reason)} -> labels; ``asked`` holds the paths that were read."""
    asked = []

    def read(path):
        asked.append(path)
        x = texts[path.removesuffix(".txt")]
        return x if isinstance(x, tuple) else (x, None)
    return v.label_gold_studies(pd.DataFrame({"study_id": list(texts), "report_path": [f"{s}.txt" for s in texts]}),
                                read), asked


def test_lost_mentions_are_counted_per_finding_and_add_up(reader):
    texts = {"syn:1": "FINDINGS: Small effusion in the right upper lung.",
             "syn:2": "IMPRESSION: Nodule at the left costophrenic angle. No pneumothorax.",
             "syn:3": "FINDINGS: No effusion in the left apex. Small effusion in the right upper lung. Clear bases."}
    out, asked = _label(texts)
    assert sorted(asked) == ["syn:1.txt", "syn:2.txt", "syn:3.txt"]
    assert out.lost == {("syn:1", EFF): 1, ("syn:2", NOD): 1, ("syn:3", EFF): 2}
    theirs = sum(n1.read_study(s, raw).counts["invalid_zone"] for s, raw in texts.items())
    assert sum(out.lost.values()) == theirs == 4
    c = v.study_cases(pd.DataFrame({"study_id": ["syn:1"], "subject_id": ["syn:9"], "finding": [EFF], "state": ["POS"],
                                    "aside": [""], "marked": [False]}), out.rows)
    assert c[["gold", "n1"]].values.tolist() == [["POS", "UNM"]]              # scored as in C06


def test_labels_come_from_the_text_and_missing_reports_have_a_reason(reader):
    out, _ = _label({"syn:1": "FINDINGS: Large right pneumothorax.", "syn:2": (None, "missing_file"),
                     "syn:3": (None, "unreadable"), "syn:4": (None, "empty_file"), "syn:5": "FINDINGS: ___."})
    assert set(out.rows["source"]) == {"text"} and set(out.rows["study_id"]) == {"syn:1"}
    assert out.no_report == {"syn:2": "missing_file", "syn:3": "unreadable", "syn:4": "empty_file",
                             "syn:5": "no usable text"}


def test_nothing_readable_stops(reader):
    with pytest.raises(v.NothingReadError):
        _label({"syn:1": (None, "missing_file")})


def test_an_error_of_n1_does_not_show_the_study(reader, monkeypatch):
    def broken(study, *a, **k):
        raise n1.UnmentionedError(f"study {study}: row has state POS")
    monkeypatch.setattr(n1, "label_study", broken)
    with pytest.raises(n1.UnmentionedError) as e:
        _label({"syn:00001234": "FINDINGS: Mild oedema."})
    assert "00001234" not in str(e.value) and e.value.__suppress_context__


def test_study_state_is_the_strongest_zone(reader):
    out, _ = _label({"syn:1": "FINDINGS: Possible right basal consolidation. No consolidation on the left. No nodule."})
    gold = pd.DataFrame([("syn:1", "syn:9", f, "UNM", "", False) for f in (CON, NOD, HEART)],
                        columns=["study_id", "subject_id", "finding", "state", "aside", "marked"])
    assert v.study_cases(gold, out.rows).set_index("finding")["n1"].to_dict() == {CON: "UNC", NOD: "NEG", HEART: "UNM"}


# --- 2.5 zone level --------------------------------------------------------------------------------------------------

def _zones(*rows):
    """(gold or None, n1, zone_inferred, how many)."""
    out = [(f"syn:{i}{k}", f"syn:p{i}{k}", EFF, "RLZ", gold, state, "", False, inferred)
           for i, (gold, state, inferred, n) in enumerate(rows) for k in range(n)]
    return pd.DataFrame(out, columns=["study_id", "subject_id", "finding", "zone", "gold", "n1", "aside", "marked",
                                      "zone_inferred"])


def test_zone_level_and_its_split_by_hand():
    z = _zones(("POS", "POS", False, 6), ("NEG", "POS", False, 2), ("POS", "POS", True, 3), ("UNM", "POS", True, 3),
               ("NEG", "NEG", False, 5), ("UNM", "NEG", True, 4), ("NEG", "NEG", True, 1), ("POS", "UNM", False, 1),
               ("UNM", "UNM", False, 9), (None, "POS", True, 50), (None, "NEG", False, 50), ("UNC", "POS", True, 7))
    aside = _zones(("POS", "NEG", True, 30)).assign(gold=None, aside="resolved", study_id="syn:x", subject_id="syn:x")
    c = z.drop_duplicates("study_id").assign(gold="UNM", n1="UNM")
    t = table("lunguage", c, join(z, aside)[lambda d: d["subject_id"].isin(c["subject_id"]) | (d["aside"] != "")])
    whole, stated, inferred = (t.loc[("zone", r, EFF)] for r in ("bar", "place stated", "place inferred"))
    assert whole["precision_pos"] == pytest.approx(9 / 14) and whole["recall_pos"] == pytest.approx(9 / 10)
    assert whole["precision_neg"] == pytest.approx(6 / 10) and (whole["unc"], whole["not_scored"]) == (7, 100)
    assert whole["set_aside"] == 30
    assert (stated["precision_pos"], stated["precision_neg"]) == pytest.approx((6 / 8, 5 / 5))
    assert (inferred["precision_pos"], inferred["precision_neg"]) == pytest.approx((3 / 6, 1 / 5))
    assert (stated["n1_pos"], inferred["n1_pos"], stated["n1_neg"], inferred["n1_neg"]) == (8, 6, 5, 5)
    for r in (stated, inferred):
        empty = [m for m in v.MEASURES if m not in ("precision_pos", "precision_neg")]
        assert r[empty].isna().all() and np.isnan(r["recall_pos_low"])
    assert (whole["result"], stated["result"]) == ("", "")                     # the zone level never decides the bar


def test_unc_of_n1_counts_as_pos_in_imagenome_zones_too():
    z = _zones(("POS", "UNC", True, 4), ("NEG", "NEG", False, 4), ("UNM", "UNM", False, 4))
    c = z.assign(gold="UNM", n1="UNM")
    assert table("imagenome", c, z).loc[("zone", "place inferred", EFF), "precision_pos"] == 1
    assert table("lunguage", c, z).loc[("zone", "bar", EFF), "recall_pos"] == 0


def test_enough_gold_at_zone_level_counts_studies_not_zones():
    z = join(*(_zones(("POS", "POS", False, 10), ("NEG", "NEG", False, 10), ("UNM", "UNM", False, 10)).assign(zone=x)
               for x in ("RLZ", "RCP", "LLZ", "LCP")))
    c = z.drop_duplicates("study_id").assign(gold="UNM", n1="UNM")
    assert np.isnan(table("lunguage", c, z, min_gold=11).loc[("zone", "bar", EFF), "macro_f1"])
    r = table("lunguage", c, z, min_gold=10).loc[("zone", "bar", EFF)]
    assert (r["macro_f1"], r["pos"], r["studies_pos"]) == (1, 40, 10)


# --- 2.6 disagreements and proposal ----------------------------------------------------------------------------------

def _listed(per_set, size=50, k=25):
    """{gold set: cases} -> the list, with one wrong zone for each case unless the cases say more."""
    zones, rows = {}, []
    for name, c in per_set.items():
        z = []
        for r in c.itertuples():
            for zone in ("RUZ", "RMZ", "RLZ")[: int(np.nan_to_num(getattr(r, "wrong", 1), nan=1))]:
                z.append((r.study_id, r.subject_id, r.finding, zone, r.gold, r.n1, "", False, False))
        zones[name] = pd.DataFrame(z, columns=["study_id", "subject_id", "finding", "zone", "gold", "n1", "aside",
                                               "marked", "zone_inferred"])
        rows += [(r.study_id, r.finding, r.zone, r.n1, [2, 5] if r.n1 != "UNM" else []) for r in
                 zones[name].itertuples()]
    n1_rows = pd.DataFrame(rows, columns=["study_id", "finding", "zone", "state", "sentence_ids"])
    return v.disagreements(per_set, zones, n1_rows, unc_is_pos=True, size=size, per_set=k)


def test_order_of_the_disagreements():
    c = join(cases({"UNM>NEG": 1}, start=1, wrong=3), cases({"POS>UNM": 1}, start=2, wrong=3),
             cases({"NEG>POS": 1}, start=3, wrong=1), cases({"POS>NEG": 1}, start=4, wrong=2),
             cases({"NEG>UNM": 1}, start=6, wrong=1), cases({"NEG>UNM": 1}, start=5, wrong=1),
             cases({"POS>POS": 1}, start=7), cases({"UNC>POS": 1}, start=8),
             cases({"POS>NEG": 1}, start=9, aside="resolved"), cases({"NEG>UNC": 1}, start=10, wrong=3))
    t = _listed({"lunguage": c})
    assert [int(s[-2:]) for s in t["study_id"]] == [4, 3, 1, 5, 6, 2, 10]
    assert t["rank"].tolist() == list(range(1, 8))
    first = t.iloc[0]
    assert (first["gold"], first["n1"], first["n_wrong_zones"], first["zones"]) == ("POS", "NEG", 2,
                                                                                   "RUZ POS/NEG; RMZ POS/NEG")
    assert first["sentence_ids"] == "2 5" and t.loc[t["n1"] == "UNM", "sentence_ids"].eq("").all()


def test_ties_are_broken_by_ids_and_the_order_of_the_input_does_not_matter():
    c = join(*(cases({"POS>NEG": 12}, f, 40) for f in (PTX, ATE)))
    a, b = _listed({"lunguage": c}), _listed({"lunguage": c.sample(frac=1, random_state=3)})
    pd.testing.assert_frame_equal(a, b)
    assert a["study_id"].is_monotonic_increasing and a["finding"].tolist()[:2] == [ATE, PTX]


@pytest.mark.parametrize("n_lung,n_ima,want", [(40, 60, (25, 25)), (40, 10, (40, 10)), (7, 80, (7, 43)), (3, 4, (3, 4)),
                                               (70, 0, (50, 0))])
def test_25_for_each_gold_set_and_the_other_fills_up(n_lung, n_ima, want):
    t = _listed({"imagenome": cases({"POS>NEG": n_ima}, start=5000), "lunguage": cases({"NEG>UNM": n_lung})})
    n = t["gold_set"].value_counts()
    assert (n.get("lunguage", 0), n.get("imagenome", 0)) == want and len(t) <= 50


def test_unc_in_the_list_keeps_its_name():
    t = _listed({"imagenome": cases({"POS>UNC": 1, "NEG>UNC": 1})})
    assert t[["gold", "n1"]].values.tolist() == [["NEG", "UNC"]]      # POS against UNC is right in ImaGenome


def test_the_list_holds_no_text():
    t = _listed({"lunguage": cases({"POS>NEG": 2})})
    assert list(t.columns) == ["gold_set", "rank", "study_id", "subject_id", "finding", "gold", "n1", "n_wrong_zones",
                               "zones", "sentence_ids"]


@pytest.mark.parametrize("lung,ima,want", [
    ("reaches the bar", "reaches the bar", "keep"), ("reaches the bar", "not enough gold", "keep"),
    ("not enough gold", "below the bar", "remove"), ("below the bar", "reaches the bar", "remove"),
    ("not enough gold", "not enough gold", "keep, not validated")])
def test_proposal(lung, ima, want):
    t = pd.DataFrame([(s, "study", "bar", PTX, r) for s, r in (("lunguage", lung), ("imagenome", ima))]
                     + [("lunguage", "study", "with_resolved", PTX, ""), ("lunguage", "study", "bar", "all", "")],
                     columns=["gold_set", "level", "rules", "finding", "result"])
    assert v.propose(t) == {PTX: want}


@pytest.mark.parametrize("a,b,want", [(0.9, 0.7, (True, "imagenome")), (0.69, 0.9, (False, "lunguage")),
                                      (0.9, np.nan, (True, "lunguage")), (np.nan, np.nan, (False, None))])
def test_the_gate_looks_at_the_lower_gold_set(a, b, want):
    t = pd.DataFrame([("lunguage", "study", "bar", "all", a), ("imagenome", "study", "bar", "all", b)],
                     columns=["gold_set", "level", "rules", "finding", "macro_f1"])
    got = v.gate(t, 0.7)
    assert (got["reached"], got["gold_set"]) == want
    assert got["without_enough_gold"] == [s for s, x in (("lunguage", a), ("imagenome", b)) if np.isnan(x)]


def test_the_text_for_the_decision_names_what_was_measured():
    c = join(cases(ALL_RIGHT), cases(ALL_RIGHT | {"POS>UNM": 60}, PTX, 300))
    t = join(*(table(s, c, min_gold=30).reset_index() for s in ("lunguage", "imagenome")))
    text = v.decision_text(t, {"round": 1, "run_type": "synthetic", "backend": {"name": "patterns", "version": "1"},
                               "sha256": {"reports_n1.py": "aa11"}, "split_hash": "bb22", "bar": 0.8, "gate": 0.7,
                               "ci": 0.95,
                               "map_status": "NOT VERIFIED", "statement": v.STATEMENT})
    assert v.STATEMENT in text and "PROPOSED" in text and "patterns" in text and "aa11" in text and "bb22" in text
    assert re.search(rf"{EFF}\W+keep", text) and re.search(rf"{PTX}\W+remove", text)
    assert "Sign-off" in text and "not yet" in text and not re.search(r"\d{8}", text)
    assert text.isascii() and "synthetic" in text


def test_the_text_for_the_decision_when_gold_is_missing():
    """D-T1B2-2: too little gold in both sets keeps the finding, "not validated"; one gold set can decide G-P1."""
    few = {"POS>POS": 7, "NEG>NEG": 41, "UNM>UNM": 33}
    info = {"round": 1, "run_type": "synthetic", "backend": {"name": "patterns", "version": "1"}, "sha256": {},
            "split_hash": "bb22", "bar": 0.8, "gate": 0.7, "ci": 0.95, "map_status": "NOT VERIFIED",
            "statement": v.STATEMENT}
    lung = table("lunguage", join(cases(ALL_RIGHT, ATE), cases(few, NOD, 700)), min_gold=30).reset_index()
    ima = table("imagenome", join(cases(few, ATE), cases(few, NOD, 700)), min_gold=30).reset_index()
    text = v.decision_text(join(lung, ima), info)
    assert re.search(rf"{NOD} \| keep, not validated \|", text) and re.search(rf"{ATE} \| keep \|", text)
    assert "imagenome. The other gold set decides alone." in text
    text = v.decision_text(join(*(table(s, cases(few, NOD, 700), min_gold=30).reset_index()
                                  for s in ("lunguage", "imagenome"))), info)
    assert "no value, KVS and Saad decide" in text and "decides alone" not in text


def test_one_small_example_from_the_report_to_the_scores(reader):
    """Success criterion 4 in one table, worked out by hand. Eight studies, one patient each; 2 for each state."""
    small = {  # study: (report, gold state of effusion)                                          N1 reads
        "syn:1": ("FINDINGS: Small right pleural effusion. Tiny left apical pneumothorax.", "POS"),    # POS
        "syn:2": ("FINDINGS: Small effusion in the right upper lung.", "POS"),                   # UNM, zone not valid
        "syn:3": ("FINDINGS: No pleural effusion.", "NEG"),                                      # NEG
        "syn:4": ("FINDINGS: An invented tube is in place.", "NEG"),                             # UNM
        "syn:5": ("FINDINGS: No pleural effusion.", "UNM"),                                      # NEG
        "syn:6": ("FINDINGS: An invented tube is in place.", "UNM"),                             # UNM
        "syn:7": ("FINDINGS: Possible small right effusion.", "UNC"),                            # UNC, left out
        "syn:8": ("FINDINGS: Possible small left effusion.", "NEG")}                             # UNC, wrong
    out, _ = _label({s: raw for s, (raw, _) in small.items()})
    gold = pd.DataFrame([(s, s.replace("syn:", "syn:p"), f, x, "", False) for s, (_, effusion) in small.items()
                         for f, x in ((EFF, effusion), (PTX, "POS" if s == "syn:1" else "UNM"))],
                        columns=["study_id", "subject_id", "finding", "state", "aside", "marked"])
    t = table("lunguage", v.study_cases(gold, out.rows), min_gold=2)
    r = t.loc[("study", "bar", EFF)]
    assert (r["pos"], r["neg"], r["unm"], r["unc"], r["unc_as_unc"]) == (2, 3, 2, 1, 1)
    assert (r["n1_pos"], r["n1_neg"], r["n1_unm"], r["n1_unc"]) == (1, 2, 3, 1)
    assert (r["f1_pos"], r["f1_neg"], r["f1_unm"]) == pytest.approx((2 / (2 + 1), 2 / (3 + 2), 2 / (2 + 3)))
    assert r["macro_f1"] == pytest.approx((2 / 3 + 2 / 5 + 2 / 5) / 3) and r["result"] == "below the bar"
    assert (r["neg_as_unm"], r["unm_as_neg"]) == pytest.approx((1 / 3, 1 / 2))
    assert out.lost == {("syn:2", EFF): 1}
    few = t.loc[("study", "bar", PTX)]
    assert few["result"] == "not enough gold" and np.isnan(few["macro_f1"]) and few["pos"] == 1
    assert t.loc[("study", "bar", "all"), "macro_f1"] == pytest.approx(r["macro_f1"])


def test_module_reads_no_file_itself():
    code = Path(v.__file__).read_text(encoding="utf8")
    assert "read_report" not in code and "open(" not in code
