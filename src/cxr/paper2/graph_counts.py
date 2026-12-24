"""Change-graph feasibility counts and graph gate G0 (task T3.A3).

Inputs: C03 pairs, C05 split, C11 stable pairs, C07 zones (optional) and the Chest ImaGenome
comparison relations already mapped to zones. The relations have no contract: they arrive as a
CSV made on the approved machine with columns ``prior_study, current_study, finding, zone,
relation``; ``zone`` is empty when the ImaGenome region does not map to one of our zones, and
``relation`` is one of ``worsened, improved, no change``.

G0 rule (Document 3, T3.A3): graph work proceeds only if fit has at least ``min_worsened``
worsened and ``min_improved`` improved zone-level labels; otherwise the graph is reduced to
model B or dropped.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from cxr.paper2.pairs import mask_ok, pair_frame

RELATIONS = ("worsened", "improved", "no change")
REL_COLUMNS = ("prior_study", "current_study", "finding", "zone", "relation")
OUT_COLUMNS = ["table", "split", "class", "finding", "zone", "transition", "n_labels", "n_pairs",
               "n_valid_mask", "frac_valid_mask"]


class G0Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    split: str = "fit"
    min_worsened: int = Field(ge=0)
    min_improved: int = Field(ge=0)


class GraphCountsConfig(BaseModel):
    """configs/paper2/graph_counts.yaml (T3.A3)."""

    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    paper: str = Field("p2", pattern="^p2$")
    experiment: str = "G0"
    splits: list[str]
    pairs: str
    split: str
    stable_pairs: str
    zones: str | None = None
    relations: str
    e2_0_counts: str | None = None
    g0: G0Thresholds
    out_counts: str
    out_paragraph: str


def relation_frame(rel: pd.DataFrame, pairs: pd.DataFrame, split_df: pd.DataFrame,
                   splits: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """ImaGenome relations joined to C03 pairs (transition, split, dicoms).

    Output: (rows with a mapped zone in ``splits``, dropped counts {unmapped_zone, no_c03_pair}).
    """
    missing = [c for c in REL_COLUMNS if c not in rel.columns]
    if missing:
        raise ValueError(f"relations table lacks columns {missing}")
    bad = set(rel["relation"]) - set(RELATIONS)
    if bad:
        raise ValueError(f"unknown relation value(s) {sorted(bad)}; expected {RELATIONS}")
    pf = pair_frame(pairs, split_df, splits)
    unmapped = rel["zone"].isna() | rel["zone"].astype(str).str.strip().eq("")
    m = rel[~unmapped].merge(pf, on=["prior_study", "current_study"], how="left", indicator=True)
    in_c03 = m["_merge"] == "both"
    all_pairs = set(zip(pairs["prior_study"], pairs["current_study"], strict=True))
    no_pair = ~pd.Series([k in all_pairs for k in zip(m["prior_study"], m["current_study"], strict=True)],
                         index=m.index)
    dropped = {"unmapped_zone": int(unmapped.sum()), "no_c03_pair": int(no_pair.sum())}
    return m[in_c03].drop(columns="_merge").reset_index(drop=True), dropped


def _agg(df: pd.DataFrame, table: str, cls_col: str | None, cls: str | None, by: list[str]) -> pd.DataFrame:
    keys = ["split"] + ([cls_col] if cls_col else []) + by
    g = df.groupby(keys, sort=True).agg(n_labels=("pair_id", "size"), n_pairs=("pair_id", "nunique")).reset_index()
    if cls_col:
        g = g.rename(columns={cls_col: "class"})
    else:
        g["class"] = cls
    g["table"] = table
    for c in ("finding", "zone", "transition"):
        if c not in g:
            g[c] = "ALL"
    return g


def graph_counts(rel: pd.DataFrame, c2: pd.DataFrame, zones: pd.DataFrame | None) -> pd.DataFrame:
    """graph_counts.csv: relation labels per class x finding x transition (and totals), C2 stable
    labels per node (finding, zone), and the fraction of nodes whose two films both have a valid mask."""
    parts = []
    for by in ([], ["finding"], ["transition"], ["finding", "transition"]):
        parts.append(_agg(rel, "relations", "relation", None, by))
    parts.append(_agg(c2, "stable_nodes", None, "stable", ["finding", "zone"]))
    parts.append(_agg(c2, "stable_nodes", None, "stable", []))
    nodes = pd.concat([rel.assign(_cls=rel["relation"]), c2.assign(_cls="stable")], ignore_index=True)
    if zones is not None and len(nodes):
        nodes["_ok"] = mask_ok(nodes, zones)
        mk = nodes.groupby(["split", "_cls"]).agg(n_labels=("pair_id", "size"), n_pairs=("pair_id", "nunique"),
                                                  n_valid_mask=("_ok", "sum")).reset_index()
        mk = mk.rename(columns={"_cls": "class"}).assign(table="mask", finding="ALL", zone="ALL", transition="ALL")
        mk["frac_valid_mask"] = mk["n_valid_mask"] / mk["n_labels"]
        parts.append(mk)
    out = pd.concat(parts, ignore_index=True)
    for c in ("n_valid_mask", "frac_valid_mask"):
        if c not in out:
            out[c] = pd.NA
    return out[OUT_COLUMNS].sort_values(["table", "split", "class", "finding", "zone", "transition"],
                                        ignore_index=True)


def g0_decision(counts: pd.DataFrame, th: G0Thresholds) -> tuple[str, dict[str, int]]:
    """("proceed" | "reduce_to_model_B_or_drop", {worsened: n, improved: n}) from the counts table."""
    tot = counts[(counts["table"] == "relations") & (counts["split"] == th.split) & (counts["finding"] == "ALL")
                 & (counts["transition"] == "ALL")].set_index("class")["n_labels"]
    n = {c: int(tot.get(c, 0)) for c in ("worsened", "improved")}
    ok = n["worsened"] >= th.min_worsened and n["improved"] >= th.min_improved
    return ("proceed" if ok else "reduce_to_model_B_or_drop"), n


def paragraph(outcome: str, n: dict[str, int], th: G0Thresholds, counts: pd.DataFrame, dropped: dict[str, int],
              run_id: str, c2_pairs_e2_0: int | None) -> str:
    """One paragraph for P3.md stating the counts and the G0 outcome."""
    st = counts[(counts["table"] == "stable_nodes") & (counts["split"] == th.split) & (counts["finding"] == "ALL")]
    mk = counts[(counts["table"] == "mask") & (counts["split"] == th.split)]
    frac = (mk["n_valid_mask"].sum() / mk["n_labels"].sum()) if len(mk) and mk["n_labels"].sum() else None
    nc = counts[(counts["table"] == "relations") & (counts["split"] == th.split) & (counts["class"] == "no change")
                & (counts["finding"] == "ALL") & (counts["transition"] == "ALL")]["n_labels"].sum()
    s = (f"Graph gate G0 (run `{run_id}`): on {th.split}, Chest ImaGenome comparison relations mapped to zones give "
         f"{n['worsened']} worsened, {n['improved']} improved and {int(nc)} no-change zone-level labels "
         f"({dropped['unmapped_zone']} relations had no zone mapping and {dropped['no_c03_pair']} no C03 pair), "
         f"and C2 adds {int(st['n_labels'].sum())} stable node labels")
    if c2_pairs_e2_0 is not None:
        s += f" (E2.0 counted {c2_pairs_e2_0} C2 pairs on fit, val and cal)"
    s += "; " + ("mask validity was not available" if frac is None
                 else f"{frac:.1%} of nodes have a valid mask on both films")
    s += (f". The pre-stated rule needs at least {th.min_worsened} worsened and {th.min_improved} improved labels "
          f"in {th.split}; outcome: **{outcome}**.")
    return s + "\n"
