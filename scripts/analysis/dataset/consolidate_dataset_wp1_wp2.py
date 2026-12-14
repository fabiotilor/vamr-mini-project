#!/usr/bin/env python3
"""Build dataset-wide WP1/WP2 status, method, query, runtime and validation tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEQUENCES = [
    "00_peanuts_dark", "01_peanuts_light", "02_rocket_earth_light", "03_rocket_earth_dark",
    "04_floor_loop", "05_rpg_building", "06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr",
    "08_peanuts_running", "09_ziggy_flying_pieces", "10_office", "11_all_characters",
    "12_floor_eight_loop", "13_airplane", "14_ziggy_in_the_arena", "15_apartment_day",
]
METHODS = ["WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID"]
METHOD_ALIASES = {"WP2_event_count": "WP2_count"}
DATA_ROOT_DEFAULT = Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def val(row: dict, *keys, default=""):
    for key in keys:
        x = row.get(key)
        if x not in (None, ""):
            return x
    return default


def truth(x) -> bool:
    return str(x).strip().lower() in {"true", "1", "yes"}


def pct(values, q):
    return float(np.percentile(values, q)) if values else ""


def write_csv(path: Path, data: list[dict]) -> None:
    if not data:
        raise ValueError(f"Refusing to write empty table {path}")
    fields = list(dict.fromkeys(k for row in data for k in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def normalize_rows(sequence: str, scope: str, source: Path) -> list[dict]:
    if not source.is_file():
        return []
    output = []
    for row in read_csv(source):
        method = val(row, "method")
        if method not in METHODS:
            raise ValueError(f"Unexpected method {method} in {source}")
        runtime_scope = val(row, "runtime_type", default="per-query end-to-end (features + matching + localization + diagnostics)")
        output.append({
            "sequence": sequence,
            "evaluation_scope": scope,
            "query_timestamp_us": val(row, "timestamp_us", "query_timestamp_us"),
            "query_frame": val(row, "frame"),
            "query_image": val(row, "query_image"),
            "method": method,
            "pose_returned": truth(val(row, "localization_returned", "pose_returned", default="false")),
            "pnp_inliers": val(row, "pnp_inliers", "inliers"),
            "pnp_candidates": val(row, "pnp_candidates"),
            "raw_matches": val(row, "raw_lightglue_matches", "matches"),
            "matched_references": val(row, "matched_references", "references"),
            "feature_seconds_per_query": val(row, "feature_seconds"),
            "matching_seconds_per_query": val(row, "matching_seconds"),
            "localization_seconds_per_query": val(row, "localization_seconds"),
            "diagnostic_seconds_per_query": val(row, "diagnostic_seconds"),
            "runtime_seconds": val(row, "runtime_seconds"),
            "runtime_scope": runtime_scope,
            "failure_reason": val(row, "failure_reason"),
        })
    return output


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT_DEFAULT)
    ap.add_argument("--workspace", type=Path, default=ROOT)
    ap.add_argument("--output-dir", type=Path,
                    help="Versioned report destination (defaults to --data-root for compatibility).")
    args = ap.parse_args()
    data_root, workspace = args.data_root.resolve(), args.workspace.resolve()
    output_dir = (args.output_dir or data_root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_rows = {}
    sequence_meta = {}
    validation_refs = {}
    orchestrator_state = read_json(data_root / "orchestrator/dataset_status.json", {}) or {}
    orchestrator_results = orchestrator_state.get("sequence_results", {})

    # Historical pilot: include it as pilot-only, never in the complete-sequence aggregate.
    dark = data_root / "runs/00_peanuts_dark/pilot_v1"
    dark_integrity = read_json(dark / "sequence_integrity_report.json", {})
    dark_audit = read_json(dark / "deliverables_v2/audit_validation.json", {})
    pilot_meta = {"status": "PARTIAL_PILOT", "queries": 12,
                  "selected_references": 207, "registered_references": 207,
                  "points3D": 3590, "validation": dark_audit.get("status", "passed"),
                  "run_root": str(dark)}
    for method in METHODS:
        source_rows["00_peanuts_dark", method] = normalize_rows(
            "00_peanuts_dark", "12-query pilot", dark / f"localization/{method}/localization_per_query.csv")
    sequence_meta["00_peanuts_dark"] = {
        "status": "NOT_STARTED", "scope": "full 22-query matched evaluation not started", "queries": "",
        "pilot_scope": "12-query pilot preserved separately",
        "selected_references": "", "registered_references": "", "points3D": "",
        "integrity": "not inspected for full run", "validation": "not run",
        "integrity_report": "", "protocol_report": "", "run_root": "",
        "events": "", "rgb": "", "gt": "", "event_eligible": "",
        "registration_failures": "",
    }
    validation_refs["00_peanuts_dark"] = {"status": dark_audit.get("status", "passed"),
        "report": str(dark / "deliverables_v2/audit_validation.json"),
        "pose_errors_withheld": True}
    validation_refs["00_peanuts_dark_12_query_pilot"] = dict(validation_refs["00_peanuts_dark"])

    # Completed matched 01 results remain in their original workspace paths.
    light = workspace / "data/01_peanuts_light/matched_wp1_wp2_consolidated_v3/matched_per_query_results.csv"
    light_rows = read_csv(light)
    if len(light_rows) != 88:
        raise ValueError(f"Expected the preserved 88-row 01_peanuts_light matched table; found {len(light_rows)}")
    normalized = []
    for row in light_rows:
        method = METHOD_ALIASES.get(row["method"], row["method"])
        if method not in METHODS:
            raise ValueError(f"Unexpected method in 01_peanuts_light source: {method}")
        normalized.append({
            "sequence": "01_peanuts_light", "evaluation_scope": "matched 22-query run",
            "query_timestamp_us": row["query_timestamp_us"], "query_frame": row["frame"],
            "query_image": row["query_image"], "method": method,
            "pose_returned": truth(row["pose_returned"]), "pnp_inliers": row["inliers"],
            "pnp_candidates": row["pnp_candidates"], "raw_matches": row["matches"],
            "matched_references": row["matched_references"],
            "feature_seconds_per_query": "", "matching_seconds_per_query": "",
            "localization_seconds_per_query": row["runtime_seconds"] if "per-query" in row["runtime_type"] else "",
            "diagnostic_seconds_per_query": "", "runtime_seconds": row["runtime_seconds"],
            "runtime_scope": row["runtime_type"], "failure_reason": "",
        })
    for method in METHODS:
        source_rows["01_peanuts_light", method] = [r for r in normalized if r["method"] == method]
    light_validation = workspace / "data/01_peanuts_light/matched_wp1_wp2_consolidated_v3/matched_protocol_validation.json"
    validation_refs["01_peanuts_light"] = {"status": "passed", "report": str(light_validation),
        "pose_errors_withheld": True}
    sequence_meta["01_peanuts_light"] = {
        "status": "FULLY_EVALUATED", "scope": "matched 22-query run", "queries": 22,
        "selected_references": 293, "registered_references": 293, "points3D": 7350,
        "integrity": "historically validated", "validation": "passed",
        "integrity_report": "", "protocol_report": str(light_validation),
        "run_root": str(workspace / "data/01_peanuts_light/matched_wp1_wp2_consolidated_v3"),
        "events": "", "rgb": "", "gt": "", "event_eligible": "", "registration_failures": 0,
    }

    # New matched sequence runs are discovered from versioned DATA outputs.
    matched_dirs = list((data_root / "runs").glob("*/matched_v*"))
    matched_dirs.sort(key=lambda p: (p.parent.name,
        int(p.name.rsplit("v", 1)[1]) if p.name.rsplit("v", 1)[1].isdigit() else -1))
    for seq_dir in matched_dirs:
        sequence = seq_dir.parent.name
        if sequence == "01_peanuts_light":
            continue
        storage_key = f"{sequence}_FULL_MATCHED" if sequence == "00_peanuts_dark" else sequence
        integrity_paths = list((data_root / "runs" / sequence).glob("integrity_v*/sequence_integrity_report.json"))
        integrity = read_json(integrity_paths[-1], {}) if integrity_paths else {}
        protocol_path = seq_dir / "protocol_validation.json"
        if not protocol_path.is_file():
            protocol_path = seq_dir / "report/protocol_validation.json"
        if not protocol_path.is_file():
            audit_hint = orchestrator_results.get(sequence, {}).get("protocol_audit")
            if audit_hint and Path(audit_hint).is_file():
                protocol_path = Path(audit_hint)
        audit = read_json(protocol_path, {})
        map_stats = read_json(seq_dir / "map/map_statistics.json", {})
        for method in METHODS:
            source_rows[storage_key, method] = normalize_rows(
                sequence, "matched 22-query run", seq_dir / f"localization/{method}/localization_per_query.csv")
        method_counts = [len(source_rows.get((storage_key, m), [])) for m in METHODS]
        prepared = read_json(seq_dir / "prepared_sequence.json", {})
        planned_queries = len(prepared.get("query_windows", []))
        complete = (audit.get("status") == "passed" and planned_queries > 0
                    and method_counts == [planned_queries] * 4)
        manager_status = read_json(seq_dir / "status.json", {})
        stage_state = manager_status.get("stages", {})
        for stage_file in (seq_dir / "stage_state").glob("*.json") if (seq_dir / "stage_state").is_dir() else []:
            stage_state[stage_file.stem] = "completed"
        actual_scope = f"matched {planned_queries}-query run" if planned_queries else "matched run (query split unavailable)"
        status_value = ("FULLY_EVALUATED" if complete else
                        "FAILED" if manager_status.get("state") == "failed" else "PARTIAL")
        sequence_meta[sequence] = {
            "status": status_value,
            "stages": stage_state,
            "scope": actual_scope, "queries": planned_queries or (min(method_counts) if any(method_counts) else ""),
            "selected_references": map_stats.get("input_reference_images", ""),
            "registered_references": map_stats.get("registered_reference_images", ""),
            "points3D": map_stats.get("points3D", ""),
            "integrity": "passed" if integrity.get("archive_sha256") else "missing report",
            "validation": audit.get("status", "not run"),
            "integrity_report": str(integrity_paths[-1]) if integrity_paths else "",
            "protocol_report": str(protocol_path) if protocol_path.exists() else "",
            "run_root": str(seq_dir), "events": integrity.get("events_count", ""),
            "rgb": integrity.get("rgb_count", ""), "gt": integrity.get("groundtruth_count", ""),
            "event_eligible": integrity.get("joint_gt_and_full_event_window_count", ""),
            "registration_failures": len(map_stats.get("failed_reference_images", []))
                if isinstance(map_stats.get("failed_reference_images"), list)
                else int(map_stats.get("input_reference_images", 0) or 0) - int(map_stats.get("registered_reference_images", 0) or 0),
        }
        validation_refs[sequence if sequence != "00_peanuts_dark" else "00_peanuts_dark_full_matched"] = {"status": audit.get("status", "not run"),
            "report": str(protocol_path) if protocol_path.exists() else "", "pose_errors_withheld": True}

    per_query = [r for method_rows in source_rows.values() for r in method_rows]
    method_summary = []
    for seq in SEQUENCES:
        meta = sequence_meta.get(seq, {"status": "NOT_STARTED", "scope": "not evaluated"})
        source_seq = f"{seq}_FULL_MATCHED" if seq == "00_peanuts_dark" and meta.get("status") != "PARTIAL_PILOT" else seq
        for method in METHODS:
            qr = source_rows.get((source_seq, method), [])
            returned = [r for r in qr if r["pose_returned"]]
            counts = [int(r["pnp_inliers"]) for r in returned if str(r["pnp_inliers"]).isdigit()]
            per_query_times = []
            scopes = {r["runtime_scope"] for r in qr if r["runtime_seconds"] != ""}
            for r in qr:
                try:
                    if r["runtime_seconds"] != "" and "per-query" in r["runtime_scope"]:
                        per_query_times.append(float(r["runtime_seconds"]))
                except ValueError:
                    pass
            method_summary.append({
                "sequence": seq, "evaluation_status": meta["status"], "evaluation_scope": meta["scope"],
                "method": method, "planned_queries": len(qr) if qr else "", "poses_returned": len(returned) if qr else "",
                "pose_return_rate": len(returned) / len(qr) if qr else "",
                "pnp_inliers_min": min(counts) if counts else "",
                "pnp_inliers_median": float(np.median(counts)) if counts else "",
                "pnp_inliers_mean": float(np.mean(counts)) if counts else "",
                "pnp_inliers_max": max(counts) if counts else "",
                "per_query_runtime_median_seconds": pct(per_query_times, 50),
                "per_query_runtime_p95_seconds": pct(per_query_times, 95),
                "per_query_runtime_scope": next(iter(scopes)) if len(scopes) == 1 else "mixed/unavailable",
            })
    # Keep the historical 12-query pilot visible as its own scope while the
    # 22-query full matched run becomes the sequence-level evaluation.
    for method in METHODS:
        qr = source_rows.get(("00_peanuts_dark", method), [])
        returned = [r for r in qr if r["pose_returned"]]
        counts = [int(r["pnp_inliers"]) for r in returned if str(r["pnp_inliers"]).isdigit()]
        method_summary.append({"sequence": "00_peanuts_dark", "evaluation_status": "PARTIAL_PILOT",
            "evaluation_scope": "12-query pilot (separate; excluded from matched aggregate)",
            "method": method, "planned_queries": len(qr) if qr else "",
            "poses_returned": len(returned) if qr else "",
            "pose_return_rate": len(returned) / len(qr) if qr else "",
            "pnp_inliers_min": min(counts) if counts else "",
            "pnp_inliers_median": float(np.median(counts)) if counts else "",
            "pnp_inliers_mean": float(np.mean(counts)) if counts else "",
            "pnp_inliers_max": max(counts) if counts else "",
            "per_query_runtime_median_seconds": "", "per_query_runtime_p95_seconds": "",
            "per_query_runtime_scope": "historical pilot timing scope"})

    full_seqs = [s for s in SEQUENCES if sequence_meta.get(s, {}).get("status") == "FULLY_EVALUATED"]
    for method in METHODS:
        qr = [r for seq in full_seqs for r in source_rows.get((f"{seq}_FULL_MATCHED" if seq == "00_peanuts_dark" else seq, method), [])]
        returned = [r for r in qr if r["pose_returned"]]
        counts = [int(r["pnp_inliers"]) for r in returned if str(r["pnp_inliers"]).isdigit()]
        method_summary.append({
            "sequence": "AGGREGATE_FULL_SEQUENCES", "evaluation_status": f"{len(full_seqs)} full sequences",
            "evaluation_scope": ";".join(full_seqs), "method": method,
            "planned_queries": len(qr), "poses_returned": len(returned),
            "pose_return_rate": len(returned) / len(qr) if qr else "",
            "pnp_inliers_min": min(counts) if counts else "",
            "pnp_inliers_median": float(np.median(counts)) if counts else "",
            "pnp_inliers_mean": float(np.mean(counts)) if counts else "",
            "pnp_inliers_max": max(counts) if counts else "",
            "per_query_runtime_median_seconds": "", "per_query_runtime_p95_seconds": "",
            "per_query_runtime_scope": "not aggregated across mixed timing scopes",
        })

    status_rows = []
    for seq in SEQUENCES:
        meta = sequence_meta.get(seq)
        if meta is None:
            meta = {"status": "NOT_STARTED", "scope": "not evaluated", "queries": "",
                    "selected_references": "", "registered_references": "", "points3D": "",
                    "integrity": "not inspected", "validation": "not run", "integrity_report": "",
                    "protocol_report": "", "run_root": "", "events": "", "rgb": "", "gt": "",
                    "event_eligible": "", "registration_failures": ""}
        query_key = f"{seq}_FULL_MATCHED" if seq == "00_peanuts_dark" and meta.get("status") != "PARTIAL_PILOT" else seq
        all_methods = [r for m in METHODS for r in source_rows.get((query_key, m), [])]
        status_rows.append({"sequence": seq, "evaluation_status": meta["status"],
            "orchestrator_status": orchestrator_results.get(seq, {}).get("status", "pending"),
            "historical_pilot_status": "PARTIAL_PILOT (separate)" if seq == "00_peanuts_dark" else "",
            "historical_pilot_queries": pilot_meta["queries"] if seq == "00_peanuts_dark" else "",
            "historical_pilot_registered_references": pilot_meta["registered_references"] if seq == "00_peanuts_dark" else "",
            "historical_pilot_points3D": pilot_meta["points3D"] if seq == "00_peanuts_dark" else "",
            "evaluation_scope": meta["scope"], "query_count": meta.get("queries", ""),
            "selected_references": meta.get("selected_references", ""),
            "registered_references": meta.get("registered_references", ""), "points3D": meta.get("points3D", ""),
            "wp1_pose_returns": sum(r["pose_returned"] for r in source_rows.get((query_key, "WP1_RGB"), [])) if source_rows.get((query_key, "WP1_RGB")) else "",
            "wp2_count_pose_returns": sum(r["pose_returned"] for r in source_rows.get((query_key, "WP2_count"), [])) if source_rows.get((query_key, "WP2_count")) else "",
            "wp2_time_surface_pose_returns": sum(r["pose_returned"] for r in source_rows.get((query_key, "WP2_time_surface"), [])) if source_rows.get((query_key, "WP2_time_surface")) else "",
            "wp2_e2vid_pose_returns": sum(r["pose_returned"] for r in source_rows.get((query_key, "WP2_E2VID"), [])) if source_rows.get((query_key, "WP2_E2VID")) else "",
            "archive_integrity": meta.get("integrity", ""), "protocol_validation": meta.get("validation", ""),
            "rgb_count": meta.get("rgb", ""), "event_count": meta.get("events", ""),
            "gt_count": meta.get("gt", ""), "joint_gt_event_window_frames": meta.get("event_eligible", ""),
            "selected_but_unregistered_references": meta.get("registration_failures", ""),
            "completed_stages": ";".join(k for k, v in meta.get("stages", {}).items() if v == "completed"),
            "missing_stages": ";".join(k for k, v in meta.get("stages", {}).items() if v != "completed"),
            "gt_accuracy_status": "withheld: GT camera frame unresolved",
            "integrity_report": meta.get("integrity_report", ""), "protocol_report": meta.get("protocol_report", ""),
            "run_root": meta.get("run_root", "")})

    runtime_rows = []
    for seq in SEQUENCES:
        meta = sequence_meta.get(seq)
        if not meta or meta["status"] == "NOT_STARTED":
            continue
        run_root = Path(meta["run_root"])
        map_stats = read_json(run_root / "map/map_statistics.json", {})
        if map_stats.get("map_build_seconds") not in (None, ""):
            runtime_rows.append({"sequence": seq, "stage": "map_build", "scope": "whole stage wall time",
                "method": "shared map", "runtime_seconds": map_stats["map_build_seconds"]})
        for method in METHODS:
            stage = read_json(run_root / f"localization/{method}/localization_stage.json", {})
            if stage:
                runtime_rows.append({"sequence": seq, "stage": "localization", "scope": "whole method stage wall time",
                    "method": method, "runtime_seconds": stage.get("stage_runtime_seconds", "")})
        rep = read_json(run_root / "representations/event_image_metadata.json", {})
        if rep:
            runtime_rows.append({"sequence": seq, "stage": "event_count_and_time_surface_generation",
                "scope": "whole stage wall time", "method": "WP2 count + time surface",
                "runtime_seconds": rep.get("total_generation_seconds", "")})
        e2csv = run_root / "representations/e2vid/e2vid_reconstruction_per_query.csv"
        if e2csv.exists():
            e2 = read_csv(e2csv)
            times = [float(r["runtime_seconds"]) for r in e2 if r.get("runtime_seconds")]
            runtime_rows.append({"sequence": seq, "stage": "E2VID_reconstruction", "scope": "sum of per-query reconstructions",
                "method": "WP2 E2VID", "runtime_seconds": sum(times)})
            runtime_rows.append({"sequence": seq, "stage": "E2VID_reconstruction", "scope": "median per query",
                "method": "WP2 E2VID", "runtime_seconds": pct(times, 50)})
        for method in METHODS:
            qr = source_rows.get((f"{seq}_FULL_MATCHED" if seq == "00_peanuts_dark" else seq, method), [])
            for field, stage_name in (("feature_seconds_per_query", "feature extraction"),
                                      ("matching_seconds_per_query", "matching"),
                                      ("localization_seconds_per_query", "localization per query")):
                values = [float(r[field]) for r in qr if r.get(field, "") not in (None, "")]
                if values:
                    runtime_rows.append({"sequence": seq, "stage": stage_name, "scope": "median per query",
                        "method": method, "runtime_seconds": pct(values, 50)})

    output_paths = [output_dir / name for name in ("dataset_sequence_status.csv", "dataset_method_summary.csv",
        "dataset_per_query_results.csv", "dataset_runtime_summary.csv", "dataset_protocol_validation.json")]
    write_csv(output_paths[0], status_rows)
    write_csv(output_paths[1], method_summary)
    write_csv(output_paths[2], per_query)
    write_csv(output_paths[3], runtime_rows)
    report = {"dataset": "EDS", "sequence_count": len(SEQUENCES),
        "fully_evaluated": [s for s in SEQUENCES if sequence_meta.get(s, {}).get("status") == "FULLY_EVALUATED"],
        "partial_pilot": ["00_peanuts_dark"] if dark.exists() else [],
        "not_started": [s for s in SEQUENCES if sequence_meta.get(s, {}).get("status", "NOT_STARTED") == "NOT_STARTED"],
        "partial_or_failed": {s: sequence_meta[s]["status"] for s in SEQUENCES
                               if s in sequence_meta and sequence_meta[s]["status"] not in {"FULLY_EVALUATED", "PARTIAL_PILOT"}},
        "pose_errors_and_gt_recall": "withheld for all sequences while released GT camera-frame convention remains unresolved",
        "per_sequence": validation_refs}
    missing_artifacts = {}
    for seq in SEQUENCES:
        meta = sequence_meta.get(seq)
        if not meta or meta.get("status") == "NOT_STARTED":
            missing_artifacts[seq] = ["matched run root/stages not present"]
            continue
        root = Path(meta.get("run_root", ""))
        absent = []
        for method in METHODS:
            # The legacy 01 result bundle uses a consolidated table, while all
            # runner-layout experiments have one method CSV per directory.
            if seq == "01_peanuts_light":
                continue
            if not (root / f"localization/{method}/localization_per_query.csv").is_file():
                absent.append(f"localization/{method}/localization_per_query.csv")
        if meta.get("validation") != "passed":
            absent.append("passing matched protocol audit")
        if absent:
            missing_artifacts[seq] = absent
    report["missing_sequences"] = [s for s in SEQUENCES
        if sequence_meta.get(s, {}).get("status", "NOT_STARTED") in {"NOT_STARTED", "PARTIAL", "FAILED"}
        or (s in orchestrator_results and orchestrator_results[s].get("status") in {"failed", "partial", "pending"})]
    report["orchestrator_failed_or_incomplete"] = {
        s: orchestrator_results[s].get("status") for s in SEQUENCES
        if s in orchestrator_results and orchestrator_results[s].get("status") in {"failed", "partial", "pending"}}
    report["missing_artifacts"] = missing_artifacts
    orchestrator_counts = {}
    for row in status_rows:
        value = row.get("orchestrator_status", "pending")
        orchestrator_counts[value] = orchestrator_counts.get(value, 0) + 1
    report["orchestrator_status_counts"] = orchestrator_counts
    output_paths[4].write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    md = ["# Dataset-wide matched WP1/WP2 status", "",
          "This report is generated from saved machine-readable artifacts. Historical unmatched results are excluded.",
          "Pose accuracy and GT recall are withheld because the released GT camera-frame convention remains unresolved.", "",
          f"- Fully evaluated matched sequences: {len(report['fully_evaluated'])}",
          f"- Historical partial pilot sequences kept separate: {len(report['partial_pilot'])}",
          f"- Partial or failed matched sequences: {len(report['partial_or_failed'])}",
          f"- Not started: {len(report['not_started'])}",
          f"- Orchestrator outcomes: {json.dumps(orchestrator_counts, sort_keys=True)}",
          "- Missing/incomplete sequences: " + (", ".join(report["missing_sequences"]) or "none"), "",
          "| Sequence | Evaluation status | Orchestrator status | Queries | Selected refs | Registered refs | 3D points | Protocol audit |",
          "|---|---|---|---:|---:|---:|---:|---|"]
    status_by_seq = {r["sequence"]: r for r in status_rows}
    for seq in SEQUENCES:
        r = status_by_seq[seq]
        md.append("| {sequence} | {evaluation_status} | {orchestrator_status} | {query_count} | {selected_references} | {registered_references} | {points3D} | {protocol_validation} |".format(**{k: r.get(k, "") or "" for k in ("sequence", "evaluation_status", "orchestrator_status", "query_count", "selected_references", "registered_references", "points3D", "protocol_validation")}))
    md += ["", "## Method summaries", "", "Return counts and inlier statistics are blank where no per-query result exists. Pilot rows remain a separate evaluation scope.", "",
           "| Sequence | Scope | Method | Queries | Poses | Return rate | Inliers min / median / mean / max |", "|---|---|---|---:|---:|---:|---:|"]
    for row in method_summary:
        if row["sequence"] == "AGGREGATE_FULL_SEQUENCES":
            continue
        md.append(f"| {row['sequence']} | {row['evaluation_scope']} | {row['method']} | {row['planned_queries'] or ''} | {row['poses_returned'] if row['poses_returned'] != '' else ''} | {row['pose_return_rate'] if row['pose_return_rate'] != '' else ''} | {row['pnp_inliers_min'] or ''} / {row['pnp_inliers_median'] or ''} / {row['pnp_inliers_mean'] or ''} / {row['pnp_inliers_max'] or ''} |")
    runtime_groups = {}
    for row in runtime_rows:
        try:
            value = float(row["runtime_seconds"])
        except (TypeError, ValueError):
            continue
        key = (row["stage"], row["scope"], row["method"])
        runtime_groups.setdefault(key, []).append(value)
    md += ["", "## Runtime summaries", "", "Whole-stage, summed-query, and per-query scopes remain separate.", "",
           "| Stage | Scope | Method | Sequences/values | Median seconds | P95 seconds |", "|---|---|---|---:|---:|---:|"]
    for (stage, scope, method), values in sorted(runtime_groups.items()):
        md.append(f"| {stage} | {scope} | {method} | {len(values)} | {float(np.percentile(values, 50)):.3f} | {float(np.percentile(values, 95)):.3f} |")
    md += ["", "## Scope and limitations", "", "- Only the matched-map runs listed as fully evaluated are included in complete-sequence aggregates.",
           "- The `00_peanuts_dark` 12-query pilot is retained as a separate scope; its later 22-query full matched evaluation is aggregated independently.",
           "- Historical unmatched `01_peanuts_light` leaveout-map results are not merged into these tables.",
           "- Position/rotation errors and GT-based recall are unavailable until the GT camera frame is independently resolved.",
           "- Missing stage and method artifacts remain marked partial; extraction or map completion alone does not imply evaluation completion.", ""]
    (output_dir / "dataset_report.md").write_text("\n".join(md))
    output_paths.append(output_dir / "dataset_report.md")
    print(json.dumps({"tables": [str(p) for p in output_paths], "sequence_rows": len(status_rows),
        "method_rows": len(method_summary), "per_query_rows": len(per_query), "runtime_rows": len(runtime_rows),
        "fully_evaluated": report["fully_evaluated"], "partial_pilot": report["partial_pilot"],
        "not_started_count": len(report["not_started"])}, indent=2))


if __name__ == "__main__":
    main()
