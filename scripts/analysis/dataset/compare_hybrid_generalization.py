#!/usr/bin/env python3
"""Compare one automatic-hybrid subject with its matched exhaustive evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import statistics

import numpy as np
import pycolmap

SUITE_ROOTS = {
    "00_peanuts_dark": ("matched_v1", "hybrid_auto_v2", "00_peanuts_dark_hybrid_auto_v2.json"),
    "01_peanuts_light": (None, "hybrid_auto_v2", "01_peanuts_light_hybrid_auto_v2.json"),
    "02_rocket_earth_light": ("matched_v1", "hybrid_auto_v1", "02_rocket_earth_light_hybrid_auto_v1.json"),
    "03_rocket_earth_dark": ("matched_v1", "hybrid_auto_v1", "03_rocket_earth_dark_hybrid_auto_v1.json"),
    "04_floor_loop": ("matched_v1", "hybrid_auto_v1", "04_floor_loop_hybrid_auto_v1.json"),
}


def _map(root: Path, reconstruction_dir: Path | None = None,
         reference_count: int | None = None) -> dict:
    rec = pycolmap.Reconstruction(str(reconstruction_dir or root / "map/reconstruction"))
    count = reference_count
    ref_file = root / "reference_selection.csv"
    if count is None and ref_file.is_file():
        count = len(list(csv.DictReader(ref_file.open())))
    count = count or rec.num_reg_images()
    tracks = [int(p.track.length()) for p in rec.points3D.values()]
    return {"registered_references": rec.num_reg_images(),
        "selected_references": count,
        "registration_rate": rec.num_reg_images() / count if count else None,
        "points3D": rec.num_points3D(), "observations": rec.compute_num_observations(),
        "mean_track_length": rec.compute_mean_track_length(),
        "track_length_min_median_p95_max": ([min(tracks), statistics.median(tracks),
            float(np.percentile(tracks, 95)), max(tracks)] if tracks else []),
        "mean_reprojection_error_px": rec.compute_mean_reprojection_error(),
        "reconstruction_summary": str(rec.summary())}


def _hybrid_localization(root: Path) -> dict:
    methods = {}
    for method in ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID"):
        path = root / "localization" / method / "localization_per_query.csv"
        rows = list(csv.DictReader(path.open()))
        returned = [row for row in rows if row["localization_returned"].lower() == "true"]
        inliers = [int(row["pnp_inliers"]) for row in returned]
        times = [float(row["runtime_seconds"]) for row in rows]
        methods[method] = {"queries": len(rows), "poses_returned": len(returned),
            "return_rate": len(returned) / len(rows) if rows else None,
            "inlier_min_median_p95_mean_max": ([min(inliers), statistics.median(inliers),
                float(np.percentile(inliers, 95)), statistics.mean(inliers), max(inliers)] if inliers else []),
            "runtime_median_p95_seconds": ([statistics.median(times),
                float(np.percentile(times, 95))] if times else [])}
    return methods


def _legacy_01_localization(base: Path) -> dict:
    summary_path = base / "matched_wp1_wp2_consolidated_v3/matched_method_summary.csv"
    method_map = {"WP1_RGB": "WP1_RGB", "WP2_event_count": "WP2_count",
                  "WP2_time_surface": "WP2_time_surface", "WP2_E2VID": "WP2_E2VID"}
    rows = {row["method"]: row for row in csv.DictReader(summary_path.open())}
    methods = {}
    for old, new in method_map.items():
        if old not in rows:
            raise RuntimeError(f"Legacy 01 consolidated report lacks method {old}")
        row = rows[old]
        methods[new] = {"queries": int(row["queries"]), "poses_returned": int(row["poses_returned"]),
            "return_rate": float(row["pose_return_rate"]),
            "inlier_min_median_p95_mean_max": [int(float(row["minimum_pnp_inliers"])),
                float(row["median_pnp_inliers"]), None, None, None],
            "runtime_median_p95_seconds": ([float(row["median_per_query_localization_runtime_seconds"]),
                float(row["p95_per_query_localization_runtime_seconds"])]
                if row["median_per_query_localization_runtime_seconds"] else []),
            "runtime_scope": row["runtime_measurement_scope"]}
    return methods


def _legacy_split(base: Path) -> tuple[list[str], list[str]]:
    refs = [line.strip() for line in
        (base / "wp1_rgb_common_map_22query_v3/reference_images.txt").read_text().splitlines() if line.strip()]
    queries = [line.strip() for line in
        (base / "e2vid_wp2_heldout_22_queries.txt").read_text().splitlines() if line.strip()]
    return refs, queries


def compare(baseline: Path, hybrid: Path, *, write_reports: bool = True) -> dict:
    hybrid_meta = json.loads((hybrid / "run_metadata.json").read_text())
    sequence = hybrid_meta["sequence"]
    legacy01 = sequence == "01_peanuts_light"
    if legacy01:
        brefs, bqueries = _legacy_split(baseline)
        bref_count = len(brefs)
        bmap = _map(baseline, baseline / "reconstruction_superpoint_common", bref_count)
        bloc = _legacy_01_localization(baseline)
        audit_path = baseline / "matched_wp1_wp2_consolidated_v3/matched_protocol_validation.json"
        if json.loads(audit_path.read_text()).get("validation_passed") is not True:
            raise RuntimeError("Legacy 01 WP1/WP2 protocol validation did not pass")
        # This file is the 22 x 293 query-to-map matrix, not the map-building
        # candidate graph. The legacy map candidate input was not retained.
        bpair_count = None
        bpossible = len(brefs) * (len(brefs) - 1) // 2
        b_runtime = {"source": "legacy consolidated report; map build timing unavailable"}
        hrefs = [r["image"] for r in csv.DictReader((hybrid / "reference_selection.csv").open())]
        hqueries = [r["query"] for r in csv.DictReader((hybrid / "query_selection.csv").open())]
        if brefs != hrefs or bqueries != hqueries:
            raise RuntimeError("Legacy 01 query/reference split differs from the hybrid split")
    else:
        audit_path = baseline / "protocol_validation.json"
        if not audit_path.is_file():
            audit_override = hybrid_meta.get("config", {}).get("reuse_prepared_audit_output")
            if not audit_override or not Path(audit_override).is_file():
                raise RuntimeError(f"Exhaustive baseline lacks a completed protocol audit: {baseline}")
            audit_path = Path(audit_override)
        brefs = [r["image"] for r in csv.DictReader((baseline / "reference_selection.csv").open())]
        hrefs = [r["image"] for r in csv.DictReader((hybrid / "reference_selection.csv").open())]
        bqueries = [r["query"] for r in csv.DictReader((baseline / "query_selection.csv").open())]
        hqueries = [r["query"] for r in csv.DictReader((hybrid / "query_selection.csv").open())]
        if brefs != hrefs or bqueries != hqueries:
            raise RuntimeError("Exhaustive and hybrid query/reference splits differ")
        baseline_prepared = json.loads((baseline / "prepared_sequence.json").read_text())
        hybrid_prepared = json.loads((hybrid / "prepared_sequence.json").read_text())
        if (baseline_prepared.get("query_windows") != hybrid_prepared.get("query_windows")
                or baseline_prepared.get("source_integrity") != hybrid_prepared.get("source_integrity")):
            raise RuntimeError("Exhaustive and hybrid query timestamps or source input integrity differ")
        bmap = _map(baseline)
        bloc = _hybrid_localization(baseline)
        bpair_count = len(brefs) * (len(brefs) - 1) // 2
        bpossible = bpair_count
        b_runtime = json.loads((baseline / "map/map_statistics.json").read_text())
    hstats = json.loads((hybrid / "map/pair_generation_statistics.json").read_text())
    hmap = _map(hybrid)
    comparison_audit_paths = [hybrid / "protocol_validation.json"]
    if not legacy01:
        comparison_audit_paths.append(audit_path)
    for audit_file in comparison_audit_paths:
        if not audit_file.is_file() or json.loads(audit_file.read_text()).get("status") != "passed":
            raise RuntimeError(f"Comparison audit missing or failing: {audit_file}")
    report = {"sequence": sequence, "status": "completed_artifacts_compared",
        "reference_splits_identical": True, "query_splits_identical": True,
        "pair_generation": {"exhaustive_candidate_pairs": bpair_count,
            "exhaustive_possible_pairs": bpossible,
            "hybrid_candidate_pairs": hstats["final_unique_pairs"],
            "hybrid_candidate_reduction_percent": hstats["candidate_reduction_percent"],
            "temporal_pairs": hstats.get("temporal_pairs"),
            "retrieval_pairs": hstats.get("retrieval_pairs"),
            "overlapping_pairs": hstats.get("overlapping_pairs")},
        "map_quality": {"exhaustive": bmap, "hybrid": hmap},
        "localization": {"exhaustive": bloc, "hybrid": _hybrid_localization(hybrid)},
        "runtime": {"exhaustive": b_runtime,
                    "hybrid": json.loads((hybrid / "map/map_statistics.json").read_text())},
        "audit_status": {"baseline": "passed", "hybrid": "passed"},
        "deviations": (["Legacy subject 01 baseline did not retain map candidate count or map-build timing"]
                       if legacy01 else []),
        "baseline_protocol_audit": json.loads(audit_path.read_text()),
        "hybrid_protocol_audit": json.loads((hybrid / "protocol_validation.json").read_text()),
        "ground_truth_pose_accuracy": "withheld; GT camera-frame convention remains unresolved",
        "legacy_baseline_note": ("01_peanuts_light uses the existing legacy 22-query common-map artifacts; "
            "the exact legacy query and reference lists were imported. Baseline map build timing was not recorded."
            if legacy01 else None)}
    if not write_reports:
        return report
    out_json = hybrid / "comparison_report.json"
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = [f"# {sequence}: exhaustive vs automatic hybrid", "",
        "Ground-truth pose accuracy is withheld because the camera-frame convention remains unresolved.", "",
        "| Metric | Exhaustive | Automatic hybrid |", "|---|---:|---:|",
        f"| Candidate pairs | {bpair_count if bpair_count is not None else f'not recorded ({bpossible} possible)'} | {hstats['final_unique_pairs']} ({hstats['candidate_reduction_percent']:.2f}% reduction vs all possible) |",
        f"| Registered references | {bmap['registered_references']}/{bmap['selected_references']} | {hmap['registered_references']}/{hmap['selected_references']} |",
        f"| 3D points | {bmap['points3D']} | {hmap['points3D']} |",
        f"| Observations | {bmap['observations']} | {hmap['observations']} |",
        f"| Mean track length | {bmap['mean_track_length']:.3f} | {hmap['mean_track_length']:.3f} |",
        f"| Mean observations per image | {bmap['observations'] / bmap['registered_references']:.3f} | {hmap['observations'] / hmap['registered_references']:.3f} |",
        f"| Mean reprojection error (px) | {bmap['mean_reprojection_error_px']:.3f} | {hmap['mean_reprojection_error_px']:.3f} |", "",
        "Per-method localization return, inlier, and runtime statistics are in `comparison_report.json`.",
        "Inlier support is not a pose-accuracy measure."]
    (hybrid / "comparison_report.md").write_text("\n".join(lines) + "\n")
    return report


def compare_suite(data_root: Path) -> dict:
    """Collect definitive matched exhaustive vs automatic-hybrid results for 00–04."""
    sequences = ("00_peanuts_dark", "01_peanuts_light", "02_rocket_earth_light",
                "03_rocket_earth_dark", "04_floor_loop")
    roots = SUITE_ROOTS
    subjects = []
    included = []
    def complete(root: Path) -> bool:
        try:
            prepared = json.loads((root / "prepared_sequence.json").read_text())
            queries = prepared.get("query_windows", [])
            refs = list(csv.DictReader((root / "reference_selection.csv").open()))
            rec = pycolmap.Reconstruction(str(root / "map/reconstruction"))
            return (len(queries) == 22 and len(refs) >= 30 and rec.num_reg_images() >= 30
                    and rec.num_points3D() > 0 and all(
                        (root / "localization" / method / "localization_per_query.csv").is_file()
                        for method in ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")))
        except (OSError, ValueError, KeyError, RuntimeError):
            return False
    def legacy_baseline_complete(root: Path | None) -> bool:
        if root is None:
            return False
        try:
            audit = json.loads((root / "matched_wp1_wp2_consolidated_v3/matched_protocol_validation.json").read_text())
            queries = [line.strip() for line in (root / "e2vid_wp2_heldout_22_queries.txt").read_text().splitlines() if line.strip()]
            refs = [line.strip() for line in (root / "wp1_rgb_common_map_22query_v3/reference_images.txt").read_text().splitlines() if line.strip()]
            pycolmap.Reconstruction(str(root / "reconstruction_superpoint_common"))
            return (audit.get("validation_passed") is True and len(queries) == 22
                    and len(set(queries)) == 22 and len(refs) == 293
                    and len(set(refs)) == len(refs) and not (set(queries) & set(refs)))
        except (OSError, ValueError, KeyError, RuntimeError):
            return False
    for sequence in sequences:
        baseline_name, hybrid_name, config_name = roots[sequence]
        base = (data_root / "runs" / sequence / baseline_name) if baseline_name else None
        hybrid = data_root / "runs" / sequence / hybrid_name
        config_path = Path(__file__).resolve().parents[3] / "configs/dataset_evaluation" / config_name
        config = json.loads(config_path.read_text())
        if sequence == "01_peanuts_light":
            # Its retained 22-query comparison uses the legacy common map.
            base = Path(config["comparison_baseline"])
        hybrid_complete = complete(hybrid)
        baseline_complete = (legacy_baseline_complete(base) if sequence == "01_peanuts_light"
                             else complete(base))
        required = hybrid_complete and baseline_complete
        if required and base is not None and base.exists():
            saved_report = hybrid / "comparison_report.json"
            report = (json.loads(saved_report.read_text()) if saved_report.is_file()
                      else compare(base, hybrid, write_reports=False))
            subjects.append({"sequence": sequence, "status": "included", "comparison": report})
            included.append(report)
        else:
            subjects.append({"sequence": sequence, "status": "excluded_pending_complete_comparable_runs",
                             "baseline": str(base), "hybrid": str(hybrid),
                             "reason": "required complete 22-query exhaustive baseline or hybrid is unavailable"})
    aggregate = {"suite": "matched_exhaustive_vs_hybrid_auto_00_04", "subjects": subjects,
        "included_subjects": [r["sequence"] for r in included],
        "aggregate_status": "complete" if len(included) == len(sequences) else "partial_exclusions_reported",
        "diagnostic_02_hybrid_v2": {"included": False, "label": "manual baseline-derived initialization diagnostic"},
        "failed_hybrid_v1": {"included": False},
        "00_pilot_v1": {"included": False, "query_count": 12},
        "ground_truth_pose_accuracy": "withheld; GT camera-frame convention unresolved"}
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--hybrid", type=Path)
    parser.add_argument("--suite-root", type=Path,
                        help="Build the definitive subjects 00-04 aggregate from saved run artifacts")
    parser.add_argument("--output", type=Path,
                        help="Optional destination for the suite JSON (outside run directories is recommended)")
    args = parser.parse_args()
    if args.suite_root:
        result = compare_suite(args.suite_root.resolve())
        rendered = json.dumps(result, indent=2, sort_keys=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.output.with_name(args.output.name + f".{os.getpid()}.tmp")
            temporary.write_text(rendered + "\n")
            os.replace(temporary, args.output)
        print(rendered)
        return
    if args.baseline is None or args.hybrid is None:
        parser.error("provide --baseline and --hybrid, or use --suite-root")
    print(json.dumps(compare(args.baseline.resolve(), args.hybrid.resolve()), indent=2))


if __name__ == "__main__":
    main()
