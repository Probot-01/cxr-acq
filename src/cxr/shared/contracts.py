"""Interface contracts C01-C14 and C16: loading the JSON schemas and validating DataFrames.

Each schema in ``contracts/`` lists columns with a dtype (string, int, float, bool,
date, datetime, list[int], list[string]), a nullable flag and optionally a list of
allowed values. A schema also states its primary key and whether the table depends
on the master split (then its Parquet metadata must carry the split hash).
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

CONTRACTS_DIR = Path(__file__).resolve().parents[3] / "contracts"


class SchemaError(ValueError):
    """A table does not match its contract."""


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str
    nullable: bool
    allowed: tuple | None


@dataclass(frozen=True)
class Contract:
    cid: str
    name: str
    version: str
    split_dependent: bool
    primary_key: tuple[str, ...]
    columns: tuple[Column, ...]
    header: dict | None = None

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


def _parse(d: dict) -> Contract:
    cols = tuple(
        Column(c["name"], c["dtype"], bool(c["nullable"]), tuple(c["allowed"]) if c.get("allowed") else None)
        for c in d["columns"]
    )
    return Contract(d["contract"], d["name"], d["version"], bool(d["split_dependent"]),
                    tuple(d["primary_key"]), cols, d.get("header"))


@cache
def all_contracts(contracts_dir: str | None = None) -> dict[str, Contract]:
    """Return {table name: Contract} for every schema file."""
    root = Path(contracts_dir) if contracts_dir else CONTRACTS_DIR
    out = {}
    for f in sorted(root.glob("C*.schema.json")):
        c = _parse(json.loads(f.read_text()))
        out[c.name] = c
    if not out:
        raise FileNotFoundError(f"no contract schemas found in {root}")
    return out


def get_contract(name: str) -> Contract:
    contracts = all_contracts()
    if name not in contracts:
        raise KeyError(f"unknown contract {name!r}; known: {sorted(contracts)}")
    return contracts[name]


def _check_values(col: Column, s: pd.Series) -> str | None:
    """Return an error message if the non-null values of ``s`` do not fit ``col.dtype``."""
    v = s.dropna()
    if col.dtype == "int":
        if not (pd.api.types.is_integer_dtype(s) or (len(v) and all(float(x).is_integer() for x in v))):
            return "expected integers"
    elif col.dtype == "float":
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            return "expected floats"
    elif col.dtype == "bool":
        if not pd.api.types.is_bool_dtype(s) and not all(isinstance(x, bool | np.bool_) for x in v):
            return "expected booleans"
    elif col.dtype == "string":
        if not all(isinstance(x, str) for x in v):
            return "expected strings"
    elif col.dtype == "date":
        if not (pd.api.types.is_datetime64_any_dtype(s) or all(isinstance(x, dt.date) for x in v)):
            return "expected dates"
    elif col.dtype == "datetime":
        if not (pd.api.types.is_datetime64_any_dtype(s) or all(isinstance(x, dt.datetime) for x in v)):
            return "expected datetimes"
    elif col.dtype.startswith("list["):
        if not all(isinstance(x, list | tuple | np.ndarray) for x in v):
            return "expected lists"
    else:
        return f"unknown dtype in schema: {col.dtype}"
    return None


def validate(df: pd.DataFrame, contract: Contract) -> None:
    """Raise SchemaError if ``df`` breaks ``contract``. Extra columns are allowed (minor versions add columns)."""
    missing = [c for c in contract.column_names if c not in df.columns]
    if missing:
        raise SchemaError(f"{contract.cid} {contract.name}: missing columns {missing}")
    errors = []
    for col in contract.columns:
        s = df[col.name]
        if not col.nullable and s.isna().any():
            errors.append(f"{col.name}: {int(s.isna().sum())} null values in a non-nullable column")
        msg = _check_values(col, s)
        if msg:
            errors.append(f"{col.name}: {msg}")
        if col.allowed is not None:
            bad = sorted(set(s.dropna()) - set(col.allowed))
            if bad:
                errors.append(f"{col.name}: values not allowed {bad[:5]}")
    if contract.primary_key and len(df):
        dup = df.duplicated(list(contract.primary_key)).sum()
        if dup:
            errors.append(f"primary key {list(contract.primary_key)}: {int(dup)} duplicate rows")
    rule = _RULES.get(contract.name)
    if rule and len(df):
        errors.extend(rule(df))
    if errors:
        raise SchemaError(f"{contract.cid} {contract.name}: " + "; ".join(errors))


def _rule_pairs(df: pd.DataFrame) -> list[str]:
    n = int((df["prior_study"] == df["current_study"]).sum())
    return [f"{n} pairs with prior_study == current_study (retakes belong in retakes)"] if n else []


def _rule_decisions(df: pd.DataFrame) -> list[str]:
    n = int(((df["decision"] == "indeterminate") & df["reason"].isna()).sum())
    return [f"{n} indeterminate decisions without a reason"] if n else []


def _rule_labels(df: pd.DataFrame) -> list[str]:
    n = int(((df["state"] == "UNM") & df["sentence_ids"].map(lambda x: len(x) > 0)).sum())
    return [f"{n} UNM rows cite sentences (a mention cannot be 'not mentioned')"] if n else []


def _rule_graph_edges(df: pd.DataFrame) -> list[str]:
    n = int((df["src"] == df["dst"]).sum())
    return [f"{n} self-loops (src == dst)"] if n else []


def _rule_graph_nodes(df: pd.DataFrame) -> list[str]:
    n = int((df["label"].notna() & df["label_source"].isna()).sum())
    return [f"{n} labelled nodes without a label_source"] if n else []


_RULES = {"pairs": _rule_pairs, "p2_decisions": _rule_decisions, "labels_n1": _rule_labels,
          "change_graph_edges": _rule_graph_edges, "change_graph_nodes": _rule_graph_nodes}
