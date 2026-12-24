"""Regenerate contracts/*.schema.json (v1.0). Usage: python scripts/gen_contracts.py contracts

The JSON files are the source of truth once committed; edit this script only for a new
contract version, with both developers' sign-off and a DECISIONS.md entry.
"""
import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
VIEWS = ["PA", "AP", "LATERAL", "LL", "OTHER", "UNKNOWN"]
POST = ["erect", "recumbent", "unknown"]
F = ["pleural_effusion", "consolidation", "atelectasis", "lung_opacity", "pulmonary_oedema",
     "pneumothorax", "nodule_mass", "enlarged_cardiac_silhouette"]
R = ["RUZ", "RMZ", "RLZ", "RCP", "LUZ", "LMZ", "LLZ", "LCP", "CS"]
SPLITS = ["fit", "val", "cal_p1", "cal_p2", "test"]
def c(name, dtype, nullable=False, allowed=None, desc=""):
    d = {"name": name, "dtype": dtype, "nullable": nullable, "description": desc}
    if allowed: d["allowed"] = allowed
    return d
S = lambda n, **k: c(n, "string", **k)
I = lambda n, **k: c(n, "int", **k)
FL = lambda n, **k: c(n, "float", **k)
B = lambda n, **k: c(n, "bool", **k)
tables = {
 "C01": ("images", "A", False, ["dicom_id"], [
   S("dicom_id", desc="source-prefixed image id, e.g. mimic:abc"), S("subject_id"), S("study_id"),
   S("source", desc="dataset prefix without colon"), S("view", allowed=VIEWS), S("posture", allowed=POST),
   c("study_date", "date", nullable=True, desc="null where the dataset has no dates (NIH)"),
   S("study_time", nullable=True, desc="HH:MM:SS local time, null if unknown"),
   I("rows"), I("cols"), S("path", desc="path relative to data/raw"), B("is_frontal")], False),
 "C02": ("studies", "A", False, ["study_id"], [
   S("study_id"), S("subject_id"), c("study_datetime", "datetime", nullable=True),
   I("order_in_patient", desc="1-based order of the study within the patient"), I("n_frontal"),
   S("report_path", nullable=True)], False),
 "C03": ("pairs", "A", False, ["pair_id"], [
   S("pair_id"), S("subject_id"), S("prior_study"), S("current_study"), S("prior_dicom"), S("current_dicom"),
   FL("dt_days", nullable=True, desc="days between studies; null without dates (NIH)"),
   S("v0", allowed=VIEWS), S("v1", allowed=VIEWS), S("o0", allowed=POST), S("o1", allowed=POST)], True),
 "C04": ("retakes", "A", False, ["retake_id"], [
   S("retake_id"), S("study_id"), S("dicom_a"), S("dicom_b"), FL("dt_minutes", nullable=True), B("accepted_c1")], True),
 "C05": ("split", "A", False, ["subject_id"], [
   S("subject_id"), S("split", allowed=SPLITS), B("held_out_benchmark")], False),
 "C06": ("labels_n1", "B", True, ["study_id", "finding", "zone"], [
   S("study_id"), S("finding", allowed=F), S("zone", allowed=R), S("state", allowed=["POS", "NEG", "UNC", "UNM"]),
   B("zone_inferred"), S("source", allowed=["imagenome", "text"]),
   c("sentence_ids", "list[int]", desc="sentence indices in the report; empty for UNM")], False),
 "C07": ("zones", "B", False, ["dicom_id", "zone"], [
   S("dicom_id"), S("zone", allowed=R), I("area_px"), c("bbox", "list[int]", desc="x0,y0,x1,y1 in pixels"),
   FL("rca_dice", nullable=True), B("quality_ok"), S("mask_rle", desc="CheXmask-style RLE")], False),
 "C08": ("features_index", "B", False, ["dicom_id", "zone"], [
   S("dicom_id"), S("zone", allowed=R), S("shard", desc="shard file name (.npy, float16[n,1536])"), I("row")], False),
 "C09": ("scores", "B", True, ["dicom_id", "finding", "zone"], [
   S("dicom_id"), S("finding", allowed=F), S("zone", allowed=R), FL("logit"), FL("prob"), S("scorer_version")], False),
 "C10": ("acq", "A", False, ["dicom_id"], [
   S("dicom_id"), S("view", allowed=VIEWS), S("posture", allowed=POST), FL("g_insp", nullable=True), FL("g_rot", nullable=True),
   FL("lung_ratio", nullable=True), FL("lung_area", nullable=True), FL("rca", nullable=True), B("ood_flag")], False),
 "C11": ("stable_pairs", "A", True, ["pair_id", "finding", "zone"], [
   S("pair_id"), S("finding", allowed=F), S("zone", allowed=R), S("population", allowed=["C1", "C2"]),
   c("evidence_text_ids", "list[string]")], False),
 "C12": ("p1_predictions", "B", True, ["dicom_id", "finding", "zone", "run_id"], [
   S("dicom_id"), S("finding", allowed=F), S("zone", allowed=R), FL("p0"), FL("p_nn", nullable=True), FL("gamma"),
   FL("p_star"), S("state", allowed=["present", "absent", "uncertain"]), FL("n_eff"), FL("coverage"),
   c("top5_neighbours", "list[string]"), S("run_id")], False),
 "C13": ("p2_decisions", "A", True, ["pair_id", "finding", "zone", "run_id"], [
   S("pair_id"), S("finding", allowed=F), S("zone", allowed=R), FL("delta_s"), FL("q_lo", nullable=True), FL("q_hi", nullable=True),
   FL("Q_k", nullable=True), FL("p_plus", nullable=True), FL("p_minus", nullable=True),
   S("decision", allowed=["stable", "worse", "new", "improved", "resolved", "indeterminate"]),
   S("reason", nullable=True, desc="required when decision is indeterminate"), S("stratum"), S("run_id")], False),
}
for cid, (name, owner, splitdep, pk, cols, _) in tables.items():
    d = {"contract": cid, "name": name, "version": "1.0", "owner": owner, "format": "parquet",
         "split_dependent": splitdep, "primary_key": pk, "columns": cols}
    if cid == "C08":
        d["header"] = {"dim": 1536, "dtype": "float16", "required_fields": ["encoder_id", "checkpoint_hash", "preprocessing_config"]}
    (out / f"{cid}_{name}.schema.json").write_text(json.dumps(d, indent=2) + "\n")
# C14 run registry (CSV)
reg = {"contract": "C14", "name": "run_registry", "version": "1.0", "owner": "both", "format": "csv",
  "split_dependent": False, "primary_key": ["run_id"],
  "columns": [S("run_id"), S("paper", allowed=["p1", "p2", "shared"]), S("experiment"), S("started_utc"), S("ended_utc", nullable=True),
              FL("wall_seconds", nullable=True), S("git_commit"), I("seed"), S("split_hash", nullable=True),
              S("scorer_version", nullable=True), S("feature_cache_hash", nullable=True), S("status", allowed=["running", "ok", "failed"]),
              S("config_path"), S("metrics_path", nullable=True)]}
(out / "C14_run_registry.schema.json").write_text(json.dumps(reg, indent=2) + "\n")

# C16 change graph (T4.A4), two Parquet tables; added 2026-12-17 from the implementation plan, Section 4
LABELS = ["worsened", "improved", "no_change", "stable"]
c16 = {
 "change_graph_nodes": (["pair_id", "node_id"], [
   S("pair_id"), I("node_id", desc="0-based index of the node within its pair's graph"), S("finding", allowed=F),
   S("zone", allowed=R), FL("s0"), FL("s1"), FL("delta_s"), FL("q_lo", nullable=True), FL("q_hi", nullable=True),
   FL("E", nullable=True, desc="conformity score max(q_lo - delta_s, delta_s - q_hi)"),
   FL("p_plus", nullable=True), FL("p_minus", nullable=True),
   S("prior_state", allowed=["POS", "NEG", "UNC", "UNM"]), B("quality_ok"),
   S("label", nullable=True, allowed=LABELS, desc="training/eval label; null = unlabelled node"),
   S("label_source", nullable=True, allowed=["imagenome", "c2_stable", "expert"])]),
 "change_graph_edges": (["pair_id", "src", "dst", "edge_type"], [
   S("pair_id"), I("src", desc="node_id of the source node"), I("dst", desc="node_id of the target node"),
   S("edge_type", allowed=["bilateral", "neighbour", "finding", "temporal"])]),
}
for name, (pk, cols) in c16.items():
    d = {"contract": "C16", "name": name, "version": "1.0", "owner": "A", "format": "parquet",
         "split_dependent": True, "primary_key": pk, "columns": cols}
    (out / f"C16_{name}.schema.json").write_text(json.dumps(d, indent=2) + "\n")
