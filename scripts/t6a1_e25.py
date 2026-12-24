"""T6.A1 / E2.5 (H2.5): N3 positioning cues against the descriptors, and the N5 change-claim check.

N3: AUROC of |g_rot| for "rotated" and of -g_insp for low lung volumes / poor inspiration, per study
of the evaluation split, patient-cluster bootstrap CI; H2.5 expects AUROC > threshold (prereg).
N5: change claims of the current reports of evaluation-split pairs, checked against C13 C(x) of the
pre-registered method; flag rate with CI (held-out MIMIC), and the odds ratio of expert-stable labels
among flagged MS-CXR-T claims.

Report text is read from ``report_root`` on the approved machine and never written: the claims file
keeps study id, sentence index and character span only.

Usage: CXR_UNLOCK_TEST=1 python scripts/t6a1_e25.py --config configs/paper2/t6a1_e25.yaml
       python scripts/t6a1_e25.py --config ... --split val               # rehearsal
       python scripts/t6a1_e25.py --config ... --audit-sheet             # 100-claim extraction audit sheet
       python scripts/t6a1_e25.py --config ... --audit-score             # precision from the marked sheet
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from cxr.paper2.eval_io import DecisionInput, eval_pairs, load_decisions, load_split
from cxr.paper2.evaluation import EvaluationInputError
from cxr.paper2.n3 import CueTest, N3Lexicon, cue_aurocs, study_cues, study_descriptors
from cxr.paper2.n5 import ClaimExtractor, N5Lexicon, audit_sheet, check_claims, enrichment, extract_claims, flag_rate
from cxr.paper2.prereg import load_prereg
from cxr.paper2.stable_n2 import AuditSettings, N2Config, audit_metrics, make_reader, read_report_from
from cxr.reporting import confirmatory_mode, output_path, record_confirmatory, update_numbers, write_latex_table
from cxr.runs import end_run, start_run
from cxr.shared.io import read_table, subjects_in
from cxr.utils import set_seed

EXPERIMENT = "E2.5"
log = logging.getLogger(__name__)


class N3Config(N3Lexicon):
    tests: list[CueTest] = Field(min_length=1)


class N5AuditSettings(AuditSettings):
    split: str = Field("val", pattern="^(fit|val)$")   # never test: the audit sheet is not a confirmatory output


class E25Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prereg: str
    split: str
    split_hash: str
    pairs: str
    studies: str
    images: str
    acq: str
    report_root: str
    n2_config: str
    decisions: DecisionInput
    labels: str
    n3: N3Config
    n5: N5Lexicon
    audit: N5AuditSettings = N5AuditSettings(n=100)
    out_table: str = "reports/tables/e2_5.tex"
    out_claims: str = "reports/tables/e2_5_claims.csv"
    out_audit_sheet: str = "reports/tables/n5_audit.csv"
    out_audit_metrics: str = "reports/tables/n5_audit_metrics.csv"
    numbers: str = "NUMBERS.md"
    runs_dir: str = "runs"


def _load(config: str) -> tuple[E25Config, ClaimExtractor]:
    cfg = E25Config.model_validate(yaml.safe_load(Path(config).read_text()))
    n2 = N2Config.model_validate(yaml.safe_load(Path(cfg.n2_config).read_text()))
    return cfg, ClaimExtractor(cfg.n5, make_reader(n2.settings))


def _studies_of(cfg: E25Config, subjects: set[str]) -> pd.DataFrame:
    st = read_table("studies", cfg.studies)
    return st[st["subject_id"].isin(subjects)].reset_index(drop=True)


def run_n3(cfg: E25Config, spec, studies: pd.DataFrame, read, seed: int) -> pd.DataFrame:
    cues = study_cues(studies, read, cfg.n3)
    images = read_table("images", cfg.images)
    acq = read_table("acq", cfg.acq)
    desc = study_descriptors(images, acq, sorted({t.descriptor for t in cfg.n3.tests}))
    return cue_aurocs(cues, desc, cfg.n3.tests, spec.bootstrap_n, seed, spec.ci_level, spec.auroc_threshold)


def run_n5(cfg: E25Config, spec, ex: ClaimExtractor, pairs: pd.DataFrame, studies: pd.DataFrame, read,
           split_hash: str, seed: int) -> dict:
    if cfg.decisions.method != spec.method:
        raise EvaluationInputError(f"decisions are for {cfg.decisions.method}; prereg e2_5.method is {spec.method}")
    cur = studies[studies["study_id"].isin(set(pairs["current_study"]))]
    claims = extract_claims(cur, read, ex)
    c13 = load_decisions(cfg.decisions, split_hash, set(pairs["pair_id"]))
    checked = check_claims(claims, pairs, c13, spec.zone_rule)
    rates = flag_rate(checked, spec.bootstrap_n, seed, spec.ci_level, by="direction")
    labels = pd.read_parquet(cfg.labels)
    labels = labels[labels["pair_id"].isin(set(pairs["pair_id"]))]
    enr = enrichment(checked, labels, spec.benchmark, spec.ci_level)
    return {"claims": claims, "checked": checked, "rates": rates, "enrichment": enr}


def numbers_from(n3: pd.DataFrame, n5: dict) -> dict[str, object]:
    out: dict[str, object] = {}
    for r in n3.itertuples(index=False):
        k = f"e2_5.n3.{r.cue}.{r.descriptor}"
        for f in ("n_studies", "n_cue", "auroc", "ci_low", "ci_high", "passes"):
            out[f"{k}.{f}"] = getattr(r, f)
    for r in n5["rates"].itertuples(index=False):
        k = f"e2_5.n5.flag_rate.{r.group}"
        for f in ("n_claims", "n_flagged", "flag_rate", "ci_low", "ci_high"):
            out[f"{k}.{f}"] = getattr(r, f)
    e = n5["enrichment"]
    for f in ("n_units", "flagged_stable", "flagged_change", "unflagged_stable", "unflagged_change", "odds_ratio",
              "ci_low", "ci_high", "p_fisher"):
        out[f"e2_5.n5.enrichment.{e['benchmark']}.{f}"] = e[f]
    return out


def main(config: str, eval_split: str = "test", rerun_reason: str | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg, ex = _load(config)
    pre, pre_sha = load_prereg(cfg.prereg)
    spec = pre.paper2.e2_5
    if spec is None:
        raise EvaluationInputError("prereg.yaml has no paper2.e2_5 section (T4.J1 must add it before E2.5)")
    seed = pre.paper2.seed
    set_seed(seed)
    split, h = load_split(cfg.split, cfg.split_hash)
    mode = confirmatory_mode(EXPERIMENT, eval_split, pre.code_commit, pre.split_hash, h, cfg.runs_dir, rerun_reason)
    run = start_run({**cfg.model_dump(), "eval_split": eval_split, "mode": mode, "prereg_sha256": pre_sha},
                    "p2", EXPERIMENT, seed, split_hash=h, runs_dir=cfg.runs_dir)
    try:
        pairs = eval_pairs(cfg.pairs, split, eval_split)          # test goes through the lock
        studies = _studies_of(cfg, subjects_in(split, eval_split))
        read = read_report_from(cfg.report_root)
        n3 = run_n3(cfg, spec, studies, read, seed)
        n5 = run_n5(cfg, spec, ex, pairs, studies, read, h, seed)
        crit = "ci_low" if spec.auroc_criterion == "ci" else "auroc"
        n3["h2_5_holds"] = n3[crit] > spec.auroc_threshold
        tex = output_path(cfg.out_table, mode, eval_split)
        tex.parent.mkdir(parents=True, exist_ok=True)
        n3.to_csv(tex.with_name(tex.stem + "_n3.csv"), index=False)
        n5["rates"].to_csv(tex.with_name(tex.stem + "_n5_flag_rate.csv"), index=False)
        pd.DataFrame([n5["enrichment"]]).to_csv(tex.with_name(tex.stem + "_n5_enrichment.csv"), index=False)
        n5["checked"].drop(columns=["subject_id"]).to_csv(output_path(cfg.out_claims, mode, eval_split), index=False)
        rows = [{"part": "N3", "item": f"{r.cue} ~ {r.descriptor} ({r.transform})", "n": r.n_studies,
                 "estimate": r.auroc, "ci_low": r.ci_low, "ci_high": r.ci_high, "holds": r.h2_5_holds}
                for r in n3.itertuples(index=False)]
        rows += [{"part": "N5 flag rate", "item": r.group, "n": r.n_claims, "estimate": r.flag_rate,
                  "ci_low": r.ci_low, "ci_high": r.ci_high, "holds": None} for r in n5["rates"].itertuples(index=False)]
        e = n5["enrichment"]
        rows.append({"part": "N5 odds ratio", "item": f"expert-stable | flagged ({e['benchmark']})", "n": e["n_units"],
                     "estimate": e["odds_ratio"], "ci_low": e["ci_low"], "ci_high": e["ci_high"],
                     "holds": (e["ci_low"] > 1) if e["n_units"] else None})
        write_latex_table(pd.DataFrame(rows), tex,
                          f"E2.5: N3 cue AUROC (threshold {spec.auroc_threshold}, {spec.auroc_criterion}) and N5 "
                          f"claims inside C(x) of {spec.method} on {eval_split} pairs; zone rule {spec.zone_rule} "
                          f"({mode}).", "tab:e2_5")
        nums = numbers_from(n3, n5)
        if mode == "confirmatory":
            update_numbers(cfg.numbers, EXPERIMENT, nums, run.run_id, "scripts/t6a1_e25.py", pre_sha)
            record_confirmatory(EXPERIMENT, run.run_id, pre_sha, cfg.runs_dir)
        status = n5["rates"].attrs.get("status_counts", {})
        end_run(run, {"mode": mode, "eval_split": eval_split, "prereg_sha256": pre_sha, "table": str(tex),
                      **{f"status.{k}": v for k, v in status.items()}, **nums})
        print(pd.DataFrame(rows).to_string(index=False))
        return {"mode": mode, "run_id": run.run_id, "n3": n3, **n5}
    except Exception:
        end_run(run, {}, status="failed")
        raise


def make_audit_sheet(config: str) -> Path:
    """Sample the extraction audit from claims of the audit split (fit or val, never test)."""
    cfg, ex = _load(config)
    out = Path(cfg.out_audit_sheet)
    if out.exists():
        raise FileExistsError(f"{out} exists; the audit sheet is never overwritten")
    split = read_table("split", cfg.split)
    pairs = read_table("pairs", cfg.pairs)
    subj = subjects_in(split, cfg.audit.split)
    pairs = pairs[pairs["subject_id"].isin(subj)]
    studies = _studies_of(cfg, subj)
    studies = studies[studies["study_id"].isin(set(pairs["current_study"]))]
    claims = extract_claims(studies, read_report_from(cfg.report_root), ex)
    sheet = audit_sheet(claims, cfg.audit.n, cfg.audit.seed, cfg.audit.readers)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out, index=False)
    log.info("wrote %d claims to %s for marking", len(sheet), out)
    return out


def score_audit(config: str) -> dict:
    cfg, _ = _load(config)
    sheet = pd.read_csv(cfg.out_audit_sheet, dtype=str, keep_default_na=False)
    a = cfg.audit
    summary, per = audit_metrics(sheet, a.readers, a.confidence, a.precision_min)
    summary.pop("stop_rule", None)   # N2's STOP rule does not apply to N5
    out = Path(cfg.out_audit_metrics)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(out, index=False)
    per.rename(columns={"transition": "direction"}).to_csv(out.with_name(out.stem + "_by_direction.csv"), index=False)
    print(pd.DataFrame([summary]).T.to_string(header=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper2/t6a1_e25.yaml")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--rerun-reason", default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--audit-sheet", action="store_true")
    g.add_argument("--audit-score", action="store_true")
    a = ap.parse_args()
    if a.audit_sheet:
        make_audit_sheet(a.config)
    elif a.audit_score:
        score_audit(a.config)
    else:
        main(a.config, a.split, a.rerun_reason)
