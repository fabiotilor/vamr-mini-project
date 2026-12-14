#!/usr/bin/env python3
"""Aggregate run4 primary and supplementary per-query absolute pose errors."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

PRIMARY_SEQUENCES = [
    "00_peanuts_dark",
    "01_peanuts_light",
    "02_rocket_earth_light",
    "03_rocket_earth_dark",
    "06_ziggy_and_fuzz",
    "07_ziggy_and_fuzz_hdr",
    "08_peanuts_running",
    "09_ziggy_flying_pieces",
    "11_all_characters",
    "13_airplane",
    "14_ziggy_in_the_arena",
]

SUPPLEMENTARY_SEQUENCES = [
    "04_floor_loop",
    "05_rpg_building",
    "12_floor_eight_loop",
]

METHODS = ["WP1_RGB", "WP2_E2VID", "WP2_time_surface", "WP2_count"]

LABELS = {
    "WP1_RGB": "RGB",
    "WP2_E2VID": "E2VID",
    "WP2_time_surface": "Time surface",
    "WP2_count": "Event count",
}


def boolean(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def percentile(values, p):
    """Linear-interpolated percentile, matching NumPy's default method."""
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * p
    lo = math.floor(index)
    hi = math.ceil(index)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - index) + values[hi] * (index - lo)


def load_primary(root, sequence):
    path = (
        root / "runs" / sequence / "hybrid_auto_v1"
        / "absolute_pose_evaluation_v1" / "per_query_results.csv"
    )
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_supplementary(root, sequence):
    path = (
        root / "supplementary_queries_v1" / sequence
        / "absolute_pose_evaluation_v1" / "per_query_results.csv"
    )
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def normalize(row, supplementary=False):
    method = row["method"]
    valid = boolean(row["groundtruth_valid"])
    returned = boolean(
        row["localization_returned"] if not supplementary
        else row["localization_returned"]
    )

    position = number(row.get("position_error_m"))
    rotation = number(row.get("rotation_error_deg"))

    success_key = (
        "success_at_thresholds" if supplementary
        else "success_0p10m_5deg"
    )
    success = boolean(row.get(success_key, False))

    return {
        "method": method,
        "valid": valid,
        "returned": returned,
        "position": position,
        "rotation": rotation,
        "success": success,
    }


def summarize(rows, method):
    selected = [r for r in rows if r["method"] == method]
    valid = [r for r in selected if r["valid"]]
    returned = [
        r for r in valid
        if r["returned"] and r["position"] is not None
        and r["rotation"] is not None
    ]

    positions = [r["position"] for r in returned]
    rotations = [r["rotation"] for r in returned]
    successes = sum(r["success"] for r in valid)

    def stats(values):
        if not values:
            return {"median": None, "mean": None, "p95": None, "rmse": None}
        return {
            "median": percentile(values, 0.50),
            "mean": sum(values) / len(values),
            "p95": percentile(values, 0.95),
            "rmse": math.sqrt(sum(x * x for x in values) / len(values)),
        }

    return {
        "method": method,
        "planned": len(selected),
        "valid": len(valid),
        "rejected": len(selected) - len(valid),
        "returned": len(returned),
        "no_pose_or_missing_error": len(valid) - len(returned),
        "successes": successes,
        "success_rate": successes / len(selected) if selected else None,
        "position_cm": stats([x * 100 for x in positions]),
        "rotation_deg": stats(rotations),
    }


def fmt(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def make_markdown_section(title, summaries, denominator_note):
    lines = [
        f"## {title}",
        "",
        denominator_note,
        "",
        "| Representation | Planned | Valid GT | Rejected GT | Returned poses | Successes | Success rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for method in METHODS:
        s = summaries[method]
        lines.append(
            f"| {LABELS[method]} | {s['planned']} | {s['valid']} "
            f"| {s['rejected']} | {s['returned']} "
            f"| {s['successes']} | {100*s['success_rate']:.2f}% |"
        )

    lines += [
        "",
        "### Pose-error distributions",
        "",
        "Errors are calculated over valid-GT queries with a returned pose and finite position and rotation errors.",
        "",
        "| Representation | Returned | Position median (cm) | Mean (cm) | P95 (cm) | RMSE (cm) | Rotation median (°) | Mean (°) | P95 (°) | RMSE (°) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for method in METHODS:
        s = summaries[method]
        p = s["position_cm"]
        r = s["rotation_deg"]
        lines.append(
            f"| {LABELS[method]} | {s['returned']} "
            f"| {fmt(p['median'])} | {fmt(p['mean'])} | {fmt(p['p95'])} | {fmt(p['rmse'])} "
            f"| {fmt(r['median'])} | {fmt(r['mean'])} | {fmt(r['p95'])} | {fmt(r['rmse'])} |"
        )

    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    primary_by_sequence = {}
    supplementary_by_sequence = {}

    for sequence in PRIMARY_SEQUENCES:
        rows = [
            normalize(row)
            for row in load_primary(root, sequence)
        ]
        primary_by_sequence[sequence] = rows

    for sequence in SUPPLEMENTARY_SEQUENCES:
        rows = [
            normalize(row, supplementary=True)
            for row in load_supplementary(root, sequence)
        ]
        supplementary_by_sequence[sequence] = rows

    primary_all = [
        row for rows in primary_by_sequence.values() for row in rows
    ]
    supplementary_all = [
        row for rows in supplementary_by_sequence.values() for row in rows
    ]

    primary_summary = {
        method: summarize(primary_all, method) for method in METHODS
    }
    supplementary_summary = {
        method: summarize(supplementary_all, method) for method in METHODS
    }

    # Cross-check primary success counts against the canonical aggregate CSV.
    aggregate_path = (
        root / "orchestrator" / "hybrid_dataset_suite"
        / "pose_accuracy_all_sequences.csv"
    )
    with aggregate_path.open(newline="") as f:
        aggregate_rows = list(csv.DictReader(f))

    print("Primary success-count cross-check:")
    for method in METHODS:
        expected = sum(
            int(row["successes_0p10m_5deg"])
            for row in aggregate_rows
            if row["method"] == method
            and row["sequence"] in PRIMARY_SEQUENCES
            and row["evaluation_status"] == "completed"
        )
        actual = primary_summary[method]["successes"]
        print(f"  {method}: per-query={actual}, aggregate CSV={expected}")
        if actual != expected:
            raise SystemExit(
                f"ERROR: success-count mismatch for {method}: "
                f"{actual} != {expected}"
            )

    lines = [
        "# Run4 absolute pose accuracy",
        "",
        "Generated from the saved run4 per-query absolute-pose evaluation CSVs.",
        "",
        "## Evaluation convention",
        "",
        "- Released ground truth is provisionally assumed to represent RGB camera cam0.",
        "- Ground truth is converted once into event camera cam1 using "
        "`T_W_E = T_W_R @ inverse(T_E_R)`.",
        "- This camera-frame interpretation is an explicit assumption, "
        "not independently verified dataset provenance.",
        "- Map-to-world alignment uses a reference-only Sim(3). Its fitted "
        "scale means these results do not establish independent metric-scale recovery.",
        "- Success requires both position error <= 0.10 m and rotation error <= 5°.",
        "- Error distributions include returned poses with valid GT and finite errors. "
        "Missing poses and GT-rejected queries remain visible in the accounting tables.",
        "",
    ]

    lines += make_markdown_section(
        "Primary evaluation: 11 full-GT sequences",
        primary_summary,
        "The primary evaluation contains 11 sequences × 22 planned queries = 242 planned queries per representation. "
        "The three partial-GT sequences and two unavailable sequences are excluded.",
    )

    lines += ["", "## Primary per-sequence results", ""]

    for sequence in PRIMARY_SEQUENCES:
        summaries = {
            method: summarize(primary_by_sequence[sequence], method)
            for method in METHODS
        }
        lines += [
            f"### `{sequence}`",
            "",
            "| Representation | Valid GT | Rejected | Returned | Successes / planned | Success rate | Median position (cm) | P95 position (cm) | Median rotation (°) | P95 rotation (°) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for method in METHODS:
            s = summaries[method]
            lines.append(
                f"| {LABELS[method]} | {s['valid']} | {s['rejected']} "
                f"| {s['returned']} | {s['successes']}/{s['planned']} "
                f"| {100*s['success_rate']:.2f}% "
                f"| {fmt(s['position_cm']['median'])} "
                f"| {fmt(s['position_cm']['p95'])} "
                f"| {fmt(s['rotation_deg']['median'])} "
                f"| {fmt(s['rotation_deg']['p95'])} |"
            )
        lines.append("")

    lines += make_markdown_section(
        "Supplementary evaluation: partial-GT sequences",
        supplementary_summary,
        "The supplementary evaluation contains sequences 04, 05 and 12, with 12 selected queries per sequence = 36 planned queries per representation. These are separate from the primary 242-query evaluation.",
    )

    lines += ["", "## Supplementary per-sequence results", ""]

    for sequence in SUPPLEMENTARY_SEQUENCES:
        summaries = {
            method: summarize(supplementary_by_sequence[sequence], method)
            for method in METHODS
        }
        lines += [
            f"### `{sequence}`",
            "",
            "| Representation | Valid GT | Rejected | Returned | Successes / planned | Success rate | Median position (cm) | P95 position (cm) | Median rotation (°) | P95 rotation (°) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for method in METHODS:
            s = summaries[method]
            lines.append(
                f"| {LABELS[method]} | {s['valid']} | {s['rejected']} "
                f"| {s['returned']} | {s['successes']}/{s['planned']} "
                f"| {100*s['success_rate']:.2f}% "
                f"| {fmt(s['position_cm']['median'])} "
                f"| {fmt(s['position_cm']['p95'])} "
                f"| {fmt(s['rotation_deg']['median'])} "
                f"| {fmt(s['rotation_deg']['p95'])} |"
            )
        lines.append("")

    lines += [
        "## Interpretation and limitations",
        "",
        "- A success rate is calculated against all planned queries. GT-rejected queries and valid-GT queries without a returned pose are therefore not silently removed from the denominator.",
        "- Error percentiles and means are conditional on a returned pose with valid GT. They do not include missing poses, and must be read alongside the accounting tables.",
        "- Large outliers can make mean and RMSE much larger than median and P95. Do not describe high threshold recall as uniformly accurate localization.",
        "- Primary and supplementary results use different query selections and are not combined.",
        "- Sequences 10 and 15 are unavailable because their reference-only alignment failed its quality gate. They are not zero-error results.",
        "",
    ]

    output.write_text("\n".join(lines), encoding="utf-8")

    # Also save machine-readable summary rows.
    csv_path = output.with_suffix(".csv")
    fields = [
        "evaluation_set", "sequence", "method", "planned", "valid_gt",
        "rejected_gt", "returned_poses", "no_pose_or_missing_error",
        "successes", "success_rate",
        "position_median_cm", "position_mean_cm", "position_p95_cm",
        "position_rmse_cm", "rotation_median_deg", "rotation_mean_deg",
        "rotation_p95_deg", "rotation_rmse_deg",
    ]

    output_rows = []

    def append_summary(set_name, sequence, summary):
        for method, s in summary.items():
            output_rows.append({
                "evaluation_set": set_name,
                "sequence": sequence,
                "method": method,
                "planned": s["planned"],
                "valid_gt": s["valid"],
                "rejected_gt": s["rejected"],
                "returned_poses": s["returned"],
                "no_pose_or_missing_error": s["no_pose_or_missing_error"],
                "successes": s["successes"],
                "success_rate": s["success_rate"],
                "position_median_cm": s["position_cm"]["median"],
                "position_mean_cm": s["position_cm"]["mean"],
                "position_p95_cm": s["position_cm"]["p95"],
                "position_rmse_cm": s["position_cm"]["rmse"],
                "rotation_median_deg": s["rotation_deg"]["median"],
                "rotation_mean_deg": s["rotation_deg"]["mean"],
                "rotation_p95_deg": s["rotation_deg"]["p95"],
                "rotation_rmse_deg": s["rotation_deg"]["rmse"],
            })

    append_summary("primary_aggregate", "ALL_PRIMARY", primary_summary)
    for sequence in PRIMARY_SEQUENCES:
        append_summary(
            "primary_per_sequence", sequence,
            {
                method: summarize(primary_by_sequence[sequence], method)
                for method in METHODS
            },
        )

    append_summary(
        "supplementary_aggregate", "ALL_SUPPLEMENTARY",
        supplementary_summary,
    )
    for sequence in SUPPLEMENTARY_SEQUENCES:
        append_summary(
            "supplementary_per_sequence", sequence,
            {
                method: summarize(supplementary_by_sequence[sequence], method)
                for method in METHODS
            },
        )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"\nWrote Markdown report: {output}")
    print(f"Wrote summary CSV:    {csv_path}")


if __name__ == "__main__":
    main()
