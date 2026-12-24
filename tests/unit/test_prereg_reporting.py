"""prereg.yaml reader (C15, Paper 2 section) and the confirmatory-run guard / NUMBERS.md writer."""

import copy
import json
import sys

import pytest
import yaml
from pydantic import ValidationError

import cxr.reporting as rep
from cxr.paper2.prereg import load_prereg
from tests.p2_eval_synth import prereg_dict


def _write(tmp_path, d):
    p = tmp_path / "prereg.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


def test_prereg_loads_and_hashes(tmp_path):
    pre, sha = load_prereg(_write(tmp_path, prereg_dict("abc1234", "f" * 64)))
    assert pre.paper2.bound_for(0.1) == 0.12 and pre.paper2.method("B2.4").score == "none"
    assert len(sha) == 64
    assert pre.model_extra["paper1"] == {"owned_by": "other code"}  # other sections pass through


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["paper2"].update(new_threshold=0.2), "new_threshold"),
    (lambda d: d["paper2"]["e2_2"]["bounds"].pop(), "one bound per alpha"),
    (lambda d: d["paper2"]["e2_3"].update(comparators=["B9"]), "not in methods"),
    (lambda d: d["paper2"].update(primary_alpha=0.2), "primary_alpha"),
    (lambda d: d["paper2"].update(fcr_denominator="some"), "fcr_denominator"),
])
def test_prereg_rejects_bad_files(tmp_path, mutate, match):
    d = copy.deepcopy(prereg_dict("abc1234", "f" * 64))
    mutate(d)
    with pytest.raises(ValidationError, match=match):
        load_prereg(_write(tmp_path, d))


def test_script_configs_refuse_thresholds():
    """Rule: thresholds only in prereg.yaml; a script config carrying one is rejected."""
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for script, cls in (("t5a1_e22.py", "E22Config"), ("t5a2_e23.py", "E23Config"), ("t5a2_e24.py", "E24Config")):
        spec = importlib.util.spec_from_file_location(script[:-3], root / "scripts" / script)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # pydantic resolves annotations through sys.modules
        spec.loader.exec_module(mod)
        with pytest.raises(ValidationError, match="alpha"):
            getattr(mod, cls).model_validate({"alpha": 0.1})


def test_confirmatory_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "git_commit", lambda: "abc1234")
    kw = dict(runs_dir=tmp_path / "runs", deviations=tmp_path / "dev.md")
    assert rep.confirmatory_mode("E2.2", "val", "zzz", "h", "other", **kw) == "rehearsal"
    assert rep.confirmatory_mode("E2.2", "test", "abc1234ffff", "h", "h", **kw) == "confirmatory"
    with pytest.raises(rep.ConfirmatoryError, match="pre-registered commit"):
        rep.confirmatory_mode("E2.2", "test", "def5678", "h", "h", **kw)
    with pytest.raises(rep.ConfirmatoryError, match="split hash"):
        rep.confirmatory_mode("E2.2", "test", "abc1234", "h", "h2", **kw)
    rep.record_confirmatory("E2.2", "run-1", "sha", tmp_path / "runs")
    with pytest.raises(rep.ConfirmatoryError, match="already has a confirmatory run"):
        rep.confirmatory_mode("E2.2", "test", "abc1234", "h", "h", **kw)
    assert rep.confirmatory_mode("E2.2", "test", "abc1234", "h", "h", rerun_reason="bug fix #3", **kw) == "confirmatory"
    assert "bug fix #3" in (tmp_path / "dev.md").read_text()
    rep.record_confirmatory("E2.2", "run-2", "sha", tmp_path / "runs")
    lock = json.loads((tmp_path / "runs/confirmatory/E2.2.json").read_text())
    assert lock["run_id"] == "run-2" and lock["history"] == ["run-1"]
    monkeypatch.setattr(rep, "git_commit", lambda: "abc1234-dirty")
    with pytest.raises(rep.ConfirmatoryError, match="dirty"):
        rep.confirmatory_mode("E2.3", "test", "abc1234", "h", "h", **kw)


def test_update_numbers_replaces_block(tmp_path):
    p = tmp_path / "NUMBERS.md"
    p.write_text("# Numbers\n\nheader\nNone yet.\n")
    rep.update_numbers(p, "E2.2", {"a": 0.123456, "b": True}, "run-1", "s.py", "sha")
    rep.update_numbers(p, "E2.3", {"c": 1}, "run-2", "t.py", "sha")
    rep.update_numbers(p, "E2.2", {"a": 0.5}, "run-3", "s.py", "sha")
    t = p.read_text()
    assert t.count("<!-- BEGIN E2.2 -->") == 1 and "| a | 0.5000 |" in t and "run-1" not in t
    assert "| c | 1 |" in t and "None yet." not in t and "header" in t


def test_latex_table_and_output_path(tmp_path):
    import pandas as pd

    p = rep.write_latex_table(pd.DataFrame({"method": ["B2.0"], "stratum": ["PA>AP"], "fcr": [0.1234]}),
                              tmp_path / "t.tex", "cap_tion 10%", "tab:x")
    t = p.read_text()
    assert r"PA$\to$AP" in t and "0.123" in t and r"cap\_tion 10\%" in t and r"\toprule" in t
    assert rep.output_path("r/e2_2.tex", "rehearsal", "val").name == "e2_2_rehearsal_val.tex"
    assert rep.output_path("r/e2_2.tex", "confirmatory", "test").name == "e2_2.tex"


def test_shipped_configs_and_prereg_template_validate():
    import importlib.util
    from pathlib import Path

    from cxr.paper2.prereg import Prereg

    root = Path(__file__).resolve().parents[2]
    d = yaml.safe_load((root / "configs/paper2/prereg_paper2.template.yaml").read_text())
    d.update(code_commit="abcd123", split_hash="0" * 64)
    Prereg.model_validate(d)
    for script, cls, cfg in (("t5a1_e22", "E22Config", "t5a1_e22"), ("t5a2_e23", "E23Config", "t5a2_e23"),
                             ("t5a2_e24", "E24Config", "t5a2_e24"),
                             ("t5a2_prepare_padchest", "PadChestConfig", "t5a2_padchest")):
        spec = importlib.util.spec_from_file_location(script, root / "scripts" / f"{script}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[script] = mod
        spec.loader.exec_module(mod)
        getattr(mod, cls).model_validate(yaml.safe_load((root / "configs/paper2" / f"{cfg}.yaml").read_text()))
