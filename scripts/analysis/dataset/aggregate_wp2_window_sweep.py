#!/usr/bin/env python3
"""Build report-ready sequence and pooled aggregates from an immutable sweep."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

SWEEP_DEFAULT = Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/") / \
    "wp2_event_window_sweep_trailing_5_10_20_50_100ms_cam1"
SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "02_rocket_earth_light",
             "03_rocket_earth_dark", "06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr",
             "08_peanuts_running", "09_ziggy_flying_pieces", "11_all_characters",
             "13_airplane", "14_ziggy_in_the_arena")
METHODS = ("WP2_count", "WP2_time_surface", "WP2_E2VID")
DURATIONS = (5, 10, 20, 50, 100)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def bool_value(value) -> bool:
    return value is True or str(value).strip().lower() in {"true", "1", "yes"}


def finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def percentile(values: list[float], pct: float):
    """Linear percentile matching NumPy's default method without a dependency."""
    if not values:
        return ""
    data = sorted(values)
    pos = (len(data) - 1) * pct / 100.0
    low, high = int(pos), min(int(pos) + 1, len(data) - 1)
    return data[low] + (data[high] - data[low]) * (pos - low)


def summarize_group(rows: list[dict], *, subject: str, method: str,
                    alignment: str, duration_ms):
    valid_gt = [row for row in rows if bool_value(row.get("groundtruth_valid"))]
    returned_valid = [row for row in valid_gt if bool_value(row.get("localization_returned", row.get("pose_returned")))]
    errors = [(finite_number(row.get("position_error_m")), finite_number(row.get("rotation_error_deg")))
              for row in returned_valid]
    errors = [(p, r) for p, r in errors if p is not None and r is not None]
    successes = sum(bool_value(row.get("success_0p10m_5deg")) for row in valid_gt)
    p_errors = [p for p, _ in errors]
    r_errors = [r for _, r in errors]
    attempts = len(rows)
    failures = sum(not bool_value(row.get("localization_returned", row.get("pose_returned"))) for row in rows)
    return {"subject_unit": "sequence", "subject": subject, "method": method,
        "window_alignment": alignment, "window_duration_ms": duration_ms,
        "query_attempts": attempts, "evaluated_queries": len(valid_gt),
        "groundtruth_valid_queries": len(valid_gt), "groundtruth_invalid_queries": attempts-len(valid_gt),
        "localization_failures": failures, "poses_returned_with_valid_groundtruth": len(returned_valid),
        "error_evaluated_queries": len(errors), "successful_localizations": successes,
        "success_rate": successes / len(valid_gt) if valid_gt else "",
        "median_position_error_m": percentile(p_errors, 50), "p95_position_error_m": percentile(p_errors, 95),
        "median_rotation_error_deg": percentile(r_errors, 50), "p95_rotation_error_deg": percentile(r_errors, 95)}


def aggregate_rows(rows: list[dict], *, unit: str):
    """Aggregate rows pooled by method/config; invalid GT never enters success denominator."""
    valid_gt = [row for row in rows if bool_value(row.get("groundtruth_valid"))]
    returned_valid = [row for row in valid_gt if bool_value(row.get("localization_returned", row.get("pose_returned")))]
    errors = [(finite_number(row.get("position_error_m")), finite_number(row.get("rotation_error_deg")))
              for row in returned_valid]
    errors = [(p, r) for p, r in errors if p is not None and r is not None]
    successes = sum(bool_value(row.get("success_0p10m_5deg")) for row in valid_gt)
    p_errors, r_errors = [p for p, _ in errors], [r for _, r in errors]
    return {"aggregation_unit": unit, "query_attempts": len(rows),
        "evaluated_queries": len(valid_gt), "groundtruth_valid_queries": len(valid_gt),
        "groundtruth_invalid_queries": len(rows)-len(valid_gt),
        "localization_failures": sum(not bool_value(row.get("localization_returned", row.get("pose_returned"))) for row in rows),
        "poses_returned_with_valid_groundtruth": len(returned_valid), "error_evaluated_queries": len(errors),
        "successful_localizations": successes,
        "success_rate": successes / len(valid_gt) if valid_gt else "",
        "median_position_error_m": percentile(p_errors, 50), "p95_position_error_m": percentile(p_errors, 95),
        "median_rotation_error_deg": percentile(r_errors, 50), "p95_rotation_error_deg": percentile(r_errors, 95)}


def build_report(sweep: Path) -> dict[str, list[dict]]:
    manifest_path = sweep / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    per_query_path = sweep / "per_query_results.csv"
    historical_path = sweep / "historical_centered_10ms_reference.csv"
    historical_summary_path = sweep / "historical_centered_10ms_summary.csv"
    baseline_path = sweep / "wp1_rgb_fixed_baseline_summary.csv"
    duration_summary_path = sweep / "method_duration_summary.csv"
    paths = (per_query_path, duration_summary_path, historical_path, historical_summary_path,
             baseline_path, manifest_path)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required completed sweep input missing: {path}")
    per_query = read_csv(per_query_path)
    historical = read_csv(historical_path)
    manifest = json.loads(manifest_path.read_text())
    if tuple(manifest.get("sequences", ())) != SEQUENCES:
        raise ValueError("Manifest sequence list differs from the specified sweep cohort")
    if tuple(manifest.get("durations_ms", ())) != DURATIONS or tuple(manifest.get("methods", ())) != METHODS:
        raise ValueError("Manifest method/duration matrix differs from the requested report cohort")
    # The fixed WP1 rows are already in per_query_results.csv and are evaluated once.
    selected = [r for r in per_query if r.get("method") in METHODS
                and r.get("window_alignment") == "trailing"]
    wp1 = [r for r in per_query if r.get("method") == "WP1_RGB"]
    if {r.get("sequence") for r in selected + wp1} != set(SEQUENCES):
        raise ValueError("Completed sweep sequence coverage does not match the specified 11 sequences")
    if any(sum(r.get("sequence") == sequence for r in wp1) != 22 for sequence in SEQUENCES):
        raise ValueError("WP1 RGB must have exactly 22 baseline rows per sequence")
    subject_rows = []
    for sequence in SEQUENCES:
        for method in METHODS:
            for duration in DURATIONS:
                group = [r for r in selected if r.get("sequence") == sequence and r.get("method") == method
                         and int(r.get("window_duration_ms", -1)) == duration]
                if len(group) != 22:
                    raise ValueError(f"Expected 22 rows for {sequence}/{method}/{duration}ms; got {len(group)}")
                subject_rows.append(summarize_group(group, subject=sequence, method=method,
                    alignment="trailing", duration_ms=duration))
        group = [r for r in wp1 if r.get("sequence") == sequence]
        subject_rows.append(summarize_group(group, subject=sequence, method="WP1_RGB",
            alignment="not_applicable", duration_ms=""))
        for method in METHODS:
            group = [r for r in historical if r.get("sequence") == sequence and r.get("method") == method]
            if len(group) != 22:
                raise ValueError(f"Expected 22 historical centered rows for {sequence}/{method}; got {len(group)}")
            subject_rows.append(summarize_group(group, subject=sequence, method=method,
                alignment="centered_historical", duration_ms=10))
    overall_rows = []
    for method in METHODS:
        for duration in DURATIONS:
            group = [r for r in selected if r.get("method") == method and int(r.get("window_duration_ms", -1)) == duration]
            overall_rows.append({"method": method, "window_alignment": "trailing", "window_duration_ms": duration,
                                 **aggregate_rows(group, unit="pooled queries across 11 sequences")})
    overall_rows.append({"method": "WP1_RGB", "window_alignment": "fixed_baseline", "window_duration_ms": "",
                         **aggregate_rows(wp1, unit="pooled queries across 11 sequences")})
    for method in METHODS:
        group = [r for r in historical if r.get("method") == method]
        overall_rows.append({"method": method, "window_alignment": "centered_historical", "window_duration_ms": 10,
                             **aggregate_rows(group, unit="pooled queries across 11 sequences")})
    check_saved_summaries(overall_rows, read_csv(duration_summary_path),
                          read_csv(historical_summary_path), read_csv(baseline_path))
    report_rows = []
    for row in overall_rows:
        selected_flag = row["window_alignment"] == "trailing" and row["method"] in METHODS and row["window_duration_ms"] == 10
        report_rows.append({"configuration": "selected" if selected_flag else row["window_alignment"],
            "method": row["method"], "window_alignment": row["window_alignment"],
            "duration_ms": row["window_duration_ms"], "valid_queries": row["groundtruth_valid_queries"],
            "successes": row["successful_localizations"], "success_rate": row["success_rate"],
            "median_position_error_m": row["median_position_error_m"], "p95_position_error_m": row["p95_position_error_m"],
            "median_rotation_error_deg": row["median_rotation_error_deg"], "p95_rotation_error_deg": row["p95_rotation_error_deg"]})
    return {"subject": subject_rows, "overall": overall_rows, "report": report_rows}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_saved_summaries(overall: list[dict], duration_saved: list[dict],
                          historical_saved: list[dict], baseline_saved: list[dict]) -> None:
    def verify(derived, saved, label):
        if int(float(saved["queries"])) != int(derived["query_attempts"]):
            raise ValueError(f"{label} query count disagrees with per-query aggregation")
        if int(float(saved["groundtruth_valid"])) != int(derived["groundtruth_valid_queries"]):
            raise ValueError(f"{label} valid-GT count disagrees with per-query aggregation")
        if int(float(saved["successes_0p10m_5deg"])) != int(derived["successful_localizations"]):
            raise ValueError(f"{label} success count disagrees with per-query aggregation")
        rate = finite_number(saved.get("success_rate_among_valid_gt"))
        if rate is not None and abs(rate - float(derived["success_rate"])) > 1e-12:
            raise ValueError(f"{label} success rate disagrees with per-query aggregation")
    for saved in duration_saved:
        derived = next(row for row in overall if row["window_alignment"] == "trailing"
            and row["method"] == saved["method"] and int(row["window_duration_ms"]) == int(saved["duration_ms"]))
        verify(derived, saved, f"method_duration_summary {saved['method']}/{saved['duration_ms']} ms")
    for saved in historical_saved:
        derived = next(row for row in overall if row["window_alignment"] == "centered_historical"
                       and row["method"] == saved["method"])
        verify(derived, saved, f"historical_centered_10ms_summary {saved['method']}")
    if len(baseline_saved) != 1:
        raise ValueError("Expected exactly one fixed WP1 RGB baseline summary row")
    derived = next(row for row in overall if row["window_alignment"] == "fixed_baseline")
    verify(derived, baseline_saved[0], "wp1_rgb_fixed_baseline_summary")


def write_report(sweep: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite report directory: {output}")
    inputs = {name: sweep/name for name in ("per_query_results.csv", "method_duration_summary.csv",
        "historical_centered_10ms_reference.csv", "historical_centered_10ms_summary.csv",
        "wp1_rgb_fixed_baseline_summary.csv", "experiment_manifest.json")}
    tables = build_report(sweep)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/"wp2_window_sweep_subject_summary.csv", tables["subject"])
    write_csv(output/"wp2_window_sweep_overall_summary.csv", tables["overall"])
    write_csv(output/"wp2_window_sweep_report_table.csv", tables["report"])
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(),
        "selected_configuration": {"window_alignment": "trailing", "duration_ms": 10,
            "interval": "[t - 10 ms, t)", "upper_endpoint_exclusive": True,
            "methods": list(METHODS), "camera_frame": "cam1"},
        "dataset_coverage": {"sequence_count": len(SEQUENCES), "sequences": list(SEQUENCES),
            "unique_queries_per_sequence": 22, "valid_method_query_rows_per_sequence": 88},
        "aggregation_method": {"subject_unit": "individual sequence; project defines no defensible cross-sequence subject groups",
            "overall": "pooled query rows across all 11 sequences, weighted by actual valid-GT denominator",
            "success_rate": "successful localizations / rows with valid ground truth; invalid GT excluded",
            "errors": "valid-GT rows with returned poses and finite position/rotation errors; failures and invalid GT excluded",
            "percentile": "linear interpolation, NumPy default percentile method",
            "historical": "centered 10 ms rows remain separate from trailing rows"},
        "source_files": {name: {"path": str(path), "sha256": file_hash(path)} for name,path in inputs.items()},
        "subjects": tables["subject"], "overall": tables["overall"]}
    (output/"wp2_window_sweep_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    (output/"README.md").write_text(report_markdown(tables, inputs))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty report CSV: {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def report_markdown(tables: dict, inputs: dict[Path, Path]) -> str:
    chosen = next(r for r in tables["overall"] if r["method"] == "WP2_E2VID"
                  and r["window_alignment"] == "trailing" and r["window_duration_ms"] == 10)
    return f"""# WP2 event-window sweep summary

The selected configuration is trailing 10 ms, `[t - 10 ms, t)`, for count, time surface, and E2VID. It improved the reported success rate over historical centered 10 ms for all three WP2 methods. For example, E2VID achieved {chosen['successful_localizations']}/{chosen['groundtruth_valid_queries']} ({chosen['success_rate']:.2%}) on the pooled 11-sequence query set.

The project does not define a substantiated subject taxonomy for these sequences, so each sequence is the subject-level unit. Overall rows pool query records across the 11 sequences. Success rate uses valid-ground-truth rows as its denominator. Error medians and P95 values use only valid-ground-truth rows with returned poses and finite errors; failed localizations and invalid-GT rows do not enter error percentiles. Invalid GT and localization failures are reported separately.

Historical centered 10 ms rows come from the saved run5 evaluation and are labeled `centered_historical`. They are not pooled with trailing experiments. WP1 RGB is a fixed baseline evaluated once per sequence.

## 50/100 ms time-surface anomaly

Event counts differed for 231/242 query pairs between 50 and 100 ms, but generated time-surface PNGs, SuperPoint feature files, and LightGlue match files were byte-identical for all 242. The sweep uses distinct duration-specific localization directories and cache fingerprints. With tau=5 ms and uint8 rounding, the maximum contribution of an event at least 50 ms old is `255 × exp(-50/5) ≈ 0.012`, which rounds to zero. The added events therefore disappear from the quantized time surface. This explains the identical 50/100 ms downstream results as representation quantization rather than cache reuse.

For trailing 10 ms, representation PNGs, feature files, and match files differ from each of 5, 20, 50, and 100 ms for all 242 queries. This audit found no duration-cache collision affecting the selected 10 ms results. It is an artifact-level consistency check, not an independent rerun; retain the results as sweep evidence and avoid presenting the 50/100 ms equality as evidence that window duration is generally irrelevant.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=SWEEP_DEFAULT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    write_report(args.sweep_dir.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
