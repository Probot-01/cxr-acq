"""Reproducibility package and number audit (T7.A1, both papers).

* ``Pipeline``: the ordered steps that regenerate a paper's tables and figures from raw data
  (configs/reproduce/<paper>.yaml); ``reproduce.py`` runs them.
* ``parse_numbers``: NUMBERS.md blocks written by ``cxr.reporting.update_numbers``.
* ``audit_registry``: every NUMBERS.md block points at an ``ok`` run of the same experiment in the run
  registry (C14), and its values equal the run's metrics.json where the run recorded them.
* ``compare_numbers``: an independent rerun's NUMBERS.md against the original (exact, or within a
  documented tolerance for GPU non-determinism).
* ``audit_manuscript``: numbers in a manuscript written as ``\\nb{key}{shown}`` must match NUMBERS.md
  at the shown precision; other decimal numbers are listed for a manual check.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

# ----------------------------------------------------------------------------------- pipeline

class Step(BaseModel):
    """One command of the reproduction. ``test``: needs the test lock (CXR_UNLOCK_TEST), set only
    when reproduce.py is given --unlock-test. ``status: pending`` marks a step whose script does not
    exist yet (listed, never run)."""

    model_config = ConfigDict(extra="forbid")
    id: str
    script: str
    config: str | None = None
    args: list[str] = []
    test: bool = False
    gpu: bool = False
    outputs: list[str] = []
    status: str = Field("ready", pattern="^(ready|pending)$")
    note: str = ""

    def command(self, python: str = "python") -> list[str]:
        cmd = [python, self.script]
        if self.config:
            cmd += ["--config", self.config]
        return cmd + list(self.args)


class Pipeline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper: str = Field(pattern="^(p1|p2)$")
    description: str = ""
    steps: list[Step] = Field(min_length=1)
    numbers: str = "NUMBERS.md"
    tolerance: dict[str, float] = {}    # glob on number keys -> absolute tolerance (GPU non-determinism)

    @model_validator(mode="after")
    def _unique(self):
        ids = [s.id for s in self.steps]
        if len(set(ids)) != len(ids):
            raise ValueError("step ids must be unique")
        for s in self.steps:
            if any(a in ("--record",) for a in s.args):
                raise ValueError(f"step {s.id}: --record writes DECISIONS.md; a reproduction never records decisions")
        return self

    def select(self, start: str | None = None, only: list[str] | None = None) -> list[Step]:
        steps = self.steps
        if start:
            ids = [s.id for s in steps]
            if start not in ids:
                raise KeyError(f"no step {start!r}")
            steps = steps[ids.index(start):]
        if only:
            unknown = set(only) - {s.id for s in self.steps}
            if unknown:
                raise KeyError(f"unknown steps {sorted(unknown)}")
            steps = [s for s in steps if s.id in only]
        return steps


def check_scripts(p: Pipeline, root: str | Path = ".") -> list[str]:
    """Problems with the pipeline file: ready steps whose script or config is missing."""
    root = Path(root)
    out = []
    for s in p.steps:
        if s.status != "ready":
            continue
        if not (root / s.script).exists():
            out.append(f"{s.id}: script {s.script} not found")
        if s.config and not (root / s.config).exists():
            out.append(f"{s.id}: config {s.config} not found")
    return out


# ----------------------------------------------------------------------------------- NUMBERS.md

_BLOCK = re.compile(r"<!-- BEGIN (?P<exp>[^ ]+) -->(?P<body>.*?)<!-- END (?P=exp) -->", re.S)
_META = re.compile(r"Script `(?P<script>[^`]*)`, run `(?P<run>[^`]*)`, prereg sha256 `(?P<sha>[^`]*)`")
_ROW = re.compile(r"^\|\s*(?P<k>[^|]+?)\s*\|\s*(?P<v>[^|]*?)\s*\|\s*$")


def parse_value(v: str):
    """Values as written by cxr.reporting.fmt: '--' = missing, yes/no = bool, else float or text."""
    v = v.strip()
    if v in ("--", ""):
        return None
    if v in ("yes", "no"):
        return v == "yes"
    try:
        return float(v)
    except ValueError:
        return v


def parse_numbers(path: str | Path) -> pd.DataFrame:
    """One row per number: experiment, key, value (parsed), raw, script, run_id, prereg_sha256."""
    text = Path(path).read_text()
    rows = []
    for b in _BLOCK.finditer(text):
        meta = _META.search(b.group("body"))
        for line in b.group("body").splitlines():
            m = _ROW.match(line)
            if not m or m.group("k") in ("number", "---"):
                continue
            rows.append({"experiment": b.group("exp"), "key": m.group("k"), "raw": m.group("v"),
                         "value": parse_value(m.group("v")), "script": meta.group("script") if meta else None,
                         "run_id": meta.group("run") if meta else None,
                         "prereg_sha256": meta.group("sha") if meta else None})
    df = pd.DataFrame(rows, columns=["experiment", "key", "raw", "value", "script", "run_id", "prereg_sha256"])
    dup = df["key"].duplicated(keep=False)
    if dup.any():
        raise ValueError(f"number keys repeated in {path}: {sorted(set(df.loc[dup, 'key']))[:5]}")
    return df


def _same(a, b, tol: float = 0.0, digits: int = 4) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b) if isinstance(a, bool) and isinstance(b, bool) else False
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        # NUMBERS.md shows `digits` decimals: equal at that precision, or within tolerance
        return abs(a - b) <= max(tol, 0.5 * 10 ** -digits + 1e-12)
    return str(a) == str(b)


def audit_registry(numbers: pd.DataFrame, runs_dir: str | Path = "runs") -> pd.DataFrame:
    """Check each NUMBERS.md block against runs/registry.csv and runs/<run_id>/metrics.json.

    Output: one row per number with ``ok`` and ``problem`` (empty when ok)."""
    runs_dir = Path(runs_dir)
    reg_path = runs_dir / "registry.csv"
    reg = pd.read_csv(reg_path, dtype=str) if reg_path.exists() else pd.DataFrame(columns=["run_id"])
    reg = reg.drop_duplicates("run_id", keep="last").set_index("run_id")
    metrics: dict[str, dict] = {}
    out = []
    for r in numbers.itertuples(index=False):
        prob = []
        if not r.run_id or r.run_id not in reg.index:
            prob.append("run not in registry")
        else:
            row = reg.loc[r.run_id]
            if "status" in row and row["status"] != "ok":
                prob.append(f"run status {row['status']}")
            if "experiment" in row and str(row["experiment"]) != r.experiment:
                prob.append(f"run is for {row['experiment']}")
            if r.run_id not in metrics:
                mp = runs_dir / r.run_id / "metrics.json"
                metrics[r.run_id] = json.loads(mp.read_text()) if mp.exists() else {}
            mt = metrics[r.run_id]
            if r.key in mt:
                v = mt[r.key]
                v = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
                if not _same(r.value, v):
                    prob.append(f"metrics.json has {v}")
        out.append({"experiment": r.experiment, "key": r.key, "value": r.raw, "run_id": r.run_id,
                    "ok": not prob, "problem": "; ".join(prob)})
    return pd.DataFrame(out, columns=["experiment", "key", "value", "run_id", "ok", "problem"])


def tolerance_for(key: str, tol: dict[str, float]) -> float:
    best = 0.0
    for pat, t in tol.items():
        if fnmatch.fnmatch(key, pat):
            best = max(best, float(t))
    return best


def compare_numbers(original: pd.DataFrame, rerun: pd.DataFrame, tol: dict[str, float] | None = None) -> pd.DataFrame:
    """Original vs rerun NUMBERS.md: status per key in {same, within_tolerance, different, missing_in_rerun,
    new_in_rerun}."""
    tol = tol or {}
    a = original.set_index("key")
    b = rerun.set_index("key")
    rows = []
    for k in list(a.index) + [k for k in b.index if k not in a.index]:
        if k not in b.index:
            rows.append({"key": k, "original": a.at[k, "raw"], "rerun": None, "status": "missing_in_rerun"})
            continue
        if k not in a.index:
            rows.append({"key": k, "original": None, "rerun": b.at[k, "raw"], "status": "new_in_rerun"})
            continue
        va, vb = a.at[k, "value"], b.at[k, "value"]
        t = tolerance_for(k, tol)
        if _same(va, vb):
            st = "same"
        elif t and _same(va, vb, t):
            st = "within_tolerance"
        else:
            st = "different"
        rows.append({"key": k, "original": a.at[k, "raw"], "rerun": b.at[k, "raw"], "tolerance": t, "status": st})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- manuscript

_NB = re.compile(r"\\nb\{(?P<key>[^}]+)\}\{(?P<shown>[^}]*)\}")
_BARE = re.compile(r"(?<![\w.\\{])(\d+(?:\.\d+)?\s?\\?%|\d+\.\d+)(?![\w}])")


def _shown_matches(shown: str, value) -> tuple[bool, str]:
    s = shown.strip().replace("\\%", "%")
    if value is None:
        return False, "NUMBERS.md value is missing"
    if isinstance(value, bool):
        return s.lower() in (("yes", "true") if value else ("no", "false")), ""
    if not isinstance(value, float):
        return s == str(value), ""
    pct = s.endswith("%")
    s = s.rstrip("%").strip()
    try:
        x = float(s)
    except ValueError:
        return False, f"cannot read {shown!r} as a number"
    v = value * 100 if pct else value
    dec = len(s.split(".")[1]) if "." in s else 0
    return round(v, dec) == round(x, dec) or abs(v - x) <= 0.5 * 10 ** -dec + 1e-9, ""


def audit_manuscript(files: list[str | Path], numbers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(checked, unchecked). ``checked``: every \\nb{key}{shown} with ok/problem. ``unchecked``: other
    decimal numbers and percentages in the text (file, line, text) for a manual check against NUMBERS.md."""
    val = dict(zip(numbers["key"], numbers["value"], strict=True))
    checked, unchecked = [], []
    for f in files:
        for i, line in enumerate(Path(f).read_text().splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue
            for m in _NB.finditer(line):
                k, shown = m.group("key"), m.group("shown")
                if k not in val:
                    checked.append({"file": str(f), "line": i, "key": k, "shown": shown, "ok": False,
                                    "problem": "key not in NUMBERS.md"})
                    continue
                ok, why = _shown_matches(shown, val[k])
                checked.append({"file": str(f), "line": i, "key": k, "shown": shown, "ok": ok,
                                "problem": "" if ok else (why or f"NUMBERS.md has {val[k]}")})
            rest = _NB.sub(" ", line)
            for m in _BARE.finditer(rest):
                unchecked.append({"file": str(f), "line": i, "text": m.group(0)})
    return (pd.DataFrame(checked, columns=["file", "line", "key", "shown", "ok", "problem"]),
            pd.DataFrame(unchecked, columns=["file", "line", "text"]))
