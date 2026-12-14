#!/usr/bin/env python3
"""Prepare, run, and report resumable matched WP1/WP2 sequence experiments.

This management layer does not alter the evaluation protocol. It wraps the
existing runner, preserves its progress output, and records independent run
status/logs beside its existing artifacts.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import platform
import pty
import re
import select
import signal
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "scripts/analysis/dataset/run_sequence_wp1_wp2.py"
AUDITOR = ROOT / "scripts/analysis/dataset/audit_matched_sequence_wp1_wp2.py"
METHODS = ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")
STAGES = ("prepare", "map", "event_images", "e2vid_images",
          *(f"localize_{m}" for m in METHODS))


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> tuple[dict, Path, Path]:
    cfg = json.loads(path.read_text())
    if cfg.get("schema_version") != 1:
        raise ValueError("Only schema_version 1 configs are supported")
    required = ("sequence", "data_root", "output_root", "camera_calibration_zip",
                "query_count", "map_stride", "event_window_ms", "ransac_threshold_px")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing config fields: {missing}")
    data, output = Path(cfg["data_root"]).expanduser().resolve(), Path(cfg["output_root"]).expanduser().resolve()
    calibration = Path(cfg["camera_calibration_zip"]).expanduser().resolve()
    if not data.is_dir():
        raise FileNotFoundError(f"Extracted sequence directory is missing: {data}")
    for rel in ("events.h5", "images_timestamps.txt", "stamped_groundtruth.txt", "images"):
        if not (data / rel).exists():
            raise FileNotFoundError(f"Missing dataset input: {data / rel}")
    if not calibration.is_file():
        raise FileNotFoundError(f"Calibration archive is missing: {calibration}")
    cfg["camera_calibration_zip"] = str(calibration)
    cfg["camera_calibration_sha256"] = sha256(calibration)
    return cfg, data, output


def environment() -> dict:
    try:
        import torch
        import pycolmap
        import h5py
    except Exception as exc:
        raise RuntimeError("Activate the existing vamr-project environment before prepare/run") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run or silently fall back to CPU")
    result = {
        "python": platform.python_version(), "executable": sys.executable,
        "torch": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "pycolmap": getattr(pycolmap, "__version__", "unknown"), "h5py": h5py.__version__,
        "platform": platform.platform(), "captured_utc": utc(),
    }
    result["pytorch_memory_measurement"] = "manager-process current allocation only; experiment child peak is not available"
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
        fields = [x.strip() for x in smi.stdout.splitlines()[0].split(",")]
        result["nvidia_smi_device_memory_snapshot_mib"] = {"gpu": fields[0], "used": int(fields[1]), "total": int(fields[2]),
                                                            "scope": "total device memory, all processes"}
    except Exception:
        result["nvidia_smi_device_memory_snapshot_mib"] = None
    return result


def stage_snapshot(root: Path, selected: str, total_queries: int | None) -> dict:
    states = {}
    for name in STAGES:
        marker = root / "stage_state" / f"{name}.json"
        states[name] = "completed" if marker.is_file() else "pending"
    if selected == "all":
        current = next((s for s in STAGES if states[s] != "completed"), "complete")
    else:
        current = selected if states.get(selected, "pending") != "completed" else "complete"
    query_markers = list(root.glob("localization/*/query_*/query_result.json"))
    e2vid_markers = list((root / "representations/e2vid").glob("e2vid_*.json"))
    event_rows = 0
    csv_path = root / "representations/count/count_reconstruction_per_query.csv"
    if csv_path.is_file():
        try:
            with csv_path.open(newline="") as f:
                event_rows = sum(1 for _ in csv.DictReader(f))
        except Exception:
            pass
    progress = {
        "localization_query_markers": len(query_markers),
        "e2vid_query_markers": len(e2vid_markers),
        "event_representation_query_rows": event_rows,
    }
    if total_queries is not None:
        progress["planned_queries_per_method"] = total_queries
    return {"stages": states, "current_stage": current, "progress": progress}


def append_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"timestamp_utc": utc(), **event}, sort_keys=True) + "\n")


def run_child(command: list[str], root: Path, status: dict, stage: str,
              status_path: Path, event_path: Path, log_path: Path,
              total_queries: int | None) -> int:
    status["state"] = "running"
    status["current_stage"] = stage
    status["started_utc"] = status.get("started_utc") or utc()
    status["stage_started_utc"] = utc()
    atomic_json(status_path, status)
    append_event(event_path, {"event": "stage_started", "stage": stage, "command": command})
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                            stdout=slave_fd, stderr=slave_fd, close_fds=True,
                            start_new_session=True)
    os.close(slave_fd)
    stage_states_dir = root / "stage_state"
    fd = master_fd
    line_buffer = bytearray()
    last_status = 0.0
    eof = False
    progress_re = re.compile(rb"(?:(\d{1,3})%.*?\|\s*(\d+)\s*/\s*(\d+)|\s*(\d+)\s*/\s*(\d+))")
    started_monotonic = time.monotonic()
    try:
        with log_path.open("ab", buffering=0) as log:
            while True:
                ready, _, _ = select.select([fd] if not eof else [], [], [], 0.5)
                if ready:
                    try:
                        chunk = os.read(fd, 65536)
                    except OSError as exc:
                        if exc.errno != errno.EIO:  # Linux PTY master reports EIO at child EOF.
                            raise
                        chunk = b""
                    if chunk:
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                        log.write(chunk)
                        for byte in chunk:
                            if byte in (10, 13):
                                if line_buffer:
                                    append_event(event_path, {"event": "console_line", "text": line_buffer.decode("utf-8", "replace")})
                                    match = progress_re.search(line_buffer)
                                    if match:
                                        groups = match.groups()
                                        done = int(groups[1] or groups[3] or 0)
                                        total = int(groups[2] or groups[4] or 0)
                                        status["progress"] = {"items_completed": done, "items_total": total,
                                                              "percent": round(100 * done / total, 2) if total else None,
                                                              "unit": "items"}
                                    line_buffer.clear()
                            else:
                                line_buffer.append(byte)
                    else:
                        eof = True
                now = time.monotonic()
                if now - last_status >= 2:
                    status.update(stage_snapshot(root, stage, total_queries))
                    status["updated_utc"] = utc()
                    atomic_json(status_path, status)
                    last_status = now
                code = proc.poll()
                if code is not None and eof:
                    break
    except KeyboardInterrupt:
        append_event(event_path, {"event": "interrupt_requested", "child_pid": proc.pid})
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        proc.wait()
        status["state"] = "interrupted"
        status["updated_utc"] = utc()
        atomic_json(status_path, status)
        raise
    if line_buffer:
        append_event(event_path, {"event": "console_line", "text": line_buffer.decode("utf-8", "replace")})
    os.close(master_fd)
    status.update(stage_snapshot(root, stage, total_queries))
    status["stage_finished_utc"] = utc()
    status["stage_duration_seconds"] = round(time.monotonic() - started_monotonic, 3)
    status["stage_exit_code"] = proc.returncode
    states_after = stage_snapshot(root, stage, total_queries)["stages"]
    pipeline_complete = all(value == "completed" for value in states_after.values())
    status["state"] = "failed" if proc.returncode else ("completed" if pipeline_complete else "partial")
    status["exit_code"] = proc.returncode
    status["updated_utc"] = utc()
    atomic_json(status_path, status)
    append_event(event_path, {"event": "stage_finished", "stage": stage, "exit_code": proc.returncode})
    return int(proc.returncode or 0)


def report_run(root: Path, cfg: dict, config_path: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    prepared_path = root / "prepared_sequence.json"
    prepared = json.loads(prepared_path.read_text()) if prepared_path.is_file() else {}
    status_path = root / "status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    stage_map = status.get("stages", {})
    for stage in STAGES:
        if (root / "stage_state" / f"{stage}.json").is_file():
            stage_map[stage] = "completed"
        else:
            stage_map.setdefault(stage, "pending")
    missing = []
    execution_log = root / "execution.log"
    alignment_failure = "Reference camera centers are nearly collinear; frame alignment is ambiguous"
    saved_map_inputs = [root / "map/map_superpoint.h5", root / "map/map_pairs.txt",
                        root / "map/map_matches_lightglue.h5", root / "map/reconstruction/cameras.bin",
                        root / "map/reconstruction/images.bin", root / "map/reconstruction/points3D.bin",
                        root / "map/registered_reference_images.txt", root / "map/map_statistics.json"]
    recoverable_alignment_failure = (
        not (root / "stage_state/map.json").is_file()
        and execution_log.is_file()
        and alignment_failure in execution_log.read_text(errors="replace")
        and all(p.is_file() and p.stat().st_size > 0 for p in saved_map_inputs))
    if recoverable_alignment_failure:
        # This is incomplete bookkeeping around a valid saved COLMAP/map-input
        # set, not evidence that COLMAP itself failed. The resumed runner does
        # a stronger semantic validation before promoting the stage marker.
        stage_map["map"] = "recoverable_existing_reconstruction"
        missing.append("map stage record missing after GT alignment diagnostic; saved reconstruction/features/matches can be validated and reused")
    per_query = []
    method_summaries = []
    runtime_rows = []
    expected_queries = len(prepared.get("query_windows", [])) or int(cfg.get("query_count", 0))
    query_deviation = ""
    if expected_queries < int(cfg.get("query_count", expected_queries)):
        query_deviation = (f"Requested {int(cfg.get('query_count', expected_queries))} queries; the deterministic split produced "
                           f"{expected_queries} eligible non-reference query windows. The prepared split is authoritative.")
    for method in METHODS:
        csv_path = root / "localization" / method / "localization_per_query.csv"
        if not csv_path.is_file():
            missing.append(f"{method}: localization_per_query.csv missing")
            continue
        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row["sequence"] = cfg["sequence"]
            per_query.append(row)
        returns = [r for r in rows if r.get("localization_returned", "").lower() == "true"]
        inliers = [int(r["pnp_inliers"]) for r in returns if r.get("pnp_inliers", "").isdigit()]
        query_runtime = [float(r["runtime_seconds"]) for r in rows if r.get("runtime_seconds", "") not in (None, "")]
        if len(rows) != expected_queries:
            missing.append(f"{method}: expected {expected_queries} query rows, found {len(rows)}")
        method_summaries.append({"method": method, "queries": len(rows), "poses_returned": len(returns),
                                 "failed_queries": len(rows) - len(returns),
                                 "return_rate": len(returns) / len(rows) if rows else "",
                                 "inliers_min": min(inliers) if inliers else "",
                                 "inliers_median": statistics.median(inliers) if inliers else "",
                                 "inliers_mean": sum(inliers) / len(inliers) if inliers else "",
                                 "inliers_max": max(inliers) if inliers else "",
                                 "per_query_runtime_median_seconds": statistics.median(query_runtime) if query_runtime else "",
                                 "per_query_runtime_p95_seconds": sorted(query_runtime)[int(0.95 * (len(query_runtime)-1))] if query_runtime else ""})
        if query_runtime:
            runtime_rows.append({"stage": "localization_and_diagnostics", "scope": "per-query median",
                                 "method": method, "runtime_seconds": statistics.median(query_runtime)})
    complete = all(stage_map.get(s) == "completed" for s in STAGES)
    category = "failed" if status.get("state") == "failed" else ("partial" if any(v == "completed" for v in stage_map.values()) else "missing")
    if len(method_summaries) < len(METHODS):
        missing.extend(f"{m}: no method result rows" for m in METHODS if not any(x["method"] == m for x in method_summaries))
    existing_audit = next((candidate for candidate in (root / "protocol_validation.json",
                                                        root / "report/protocol_validation.json")
                           if candidate.is_file()), None)
    audit_path = existing_audit if existing_audit else output / "protocol_validation.json"
    all_localizers = all((root / "stage_state" / f"localize_{m}.json").is_file() for m in METHODS)
    if complete and all_localizers and not audit_path.is_file():
        cmd = [sys.executable, str(AUDITOR), "--run-root", str(root), "--output", str(audit_path)]
        result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
        if result.returncode:
            missing.append("protocol validation failed during report audit")
            audit_path.unlink(missing_ok=True)
    audit = json.loads(audit_path.read_text()) if audit_path.is_file() else None
    if audit is not None and audit_path != output / "protocol_validation.json":
        atomic_json(output / "protocol_validation.json", audit)
    if audit is None:
        missing.append("matched protocol audit unavailable")
    category = "completed" if complete and audit and audit.get("status") == "passed" else category
    if complete and audit and audit.get("status") != "passed":
        category = "failed"
    write_csv(output / "per_query_results.csv", per_query,
              fallback_fields=["sequence", "method", "frame", "timestamp_us", "localization_returned", "pnp_inliers", "runtime_seconds", "failure_reason"])
    write_csv(output / "method_summary.csv", method_summaries,
              fallback_fields=["method", "queries", "poses_returned", "failed_queries", "return_rate", "inliers_min", "inliers_median", "inliers_mean", "inliers_max", "per_query_runtime_median_seconds", "per_query_runtime_p95_seconds"])
    map_stats_path = root / "map/map_statistics.json"
    if map_stats_path.is_file():
        map_stats = json.loads(map_stats_path.read_text())
        if map_stats.get("map_build_seconds") not in (None, ""):
            runtime_rows.append({"stage": "map_build", "scope": "whole stage wall time", "method": "shared map", "runtime_seconds": map_stats["map_build_seconds"]})
    for stage_name, label in (("event_images", "event count and time-surface generation"), ("e2vid_images", "E2VID reconstruction")):
        state_path = root / "stage_state" / f"{stage_name}.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text())
            duration = state.get("details", {}).get("runtime_seconds", "")
            if duration != "":
                runtime_rows.append({"stage": label, "scope": "whole stage wall time", "method": stage_name, "runtime_seconds": duration})
    for method in METHODS:
        stage_path = root / "localization" / method / "localization_stage.json"
        if stage_path.is_file():
            timing = json.loads(stage_path.read_text())
            runtime_rows.append({"stage": "localization", "scope": "whole method stage wall time", "method": method,
                                 "runtime_seconds": timing.get("stage_runtime_seconds", "")})
    write_csv(output / "runtime_summary.csv", runtime_rows,
              fallback_fields=["stage", "scope", "method", "runtime_seconds"])
    alignment_path = root / "frame_alignment_hypotheses.json"
    alignment = json.loads(alignment_path.read_text()) if alignment_path.is_file() else None
    if alignment is None and recoverable_alignment_failure:
        alignment = {"status": "failed_before_recording", "alignment_available": False,
                     "reason_code": "nearly_collinear_reference_camera_centers",
                     "reason": "The pre-fix diagnostic aborted before writing an unavailable-alignment record."}
    summary = {"sequence": cfg["sequence"], "status": category, "config": str(config_path.resolve()),
               "run_root": str(root), "query_count": expected_queries,
               "query_count_requested": int(cfg.get("query_count", expected_queries)),
               "query_count_deviation_reason": query_deviation,
               "selected_references": len(prepared.get("split", {}).get("reference_frames", [])) or None,
               "registered_references": (root / "map/registered_reference_images.txt").read_text().count("\n") if (root / "map/registered_reference_images.txt").is_file() else None,
               "points3D": json.loads((root / "map/map_statistics.json").read_text()).get("points3D") if (root / "map/map_statistics.json").is_file() else None,
               "stages": stage_map, "recoverable_existing_map": recoverable_alignment_failure,
               "reference_gt_alignment": alignment,
               "missing_or_invalid": sorted(set(missing)),
               "gt_accuracy": "unavailable: released GT camera-frame convention unresolved",
               "protocol_validation": audit}
    atomic_json(output / "validation.json", summary)
    lines = [f"# Matched WP1/WP2 run: {cfg['sequence']}", "", f"**Status:** {category}", "",
             "## Configuration and data", "", f"- Config: `{config_path.resolve()}`",
             f"- Query count: {expected_queries}",
             f"- Query-count deviation: {query_deviation or 'none'}",
             f"- Selected/registered references: {summary['selected_references']} / {summary['registered_references']}",
             f"- 3D points: {summary['points3D']}",
             "- GT pose accuracy and recall: unavailable while camera-frame convention is unresolved.", "",
             "## Stage status", "", "| Stage | Status |", "|---|---|"]
    lines.extend(f"| {stage} | {stage_map.get(stage, 'pending')} |" for stage in STAGES)
    lines.extend(["", "## Method results", "", "| Method | Queries | Poses | Return rate | Inliers min / median / mean / max | Runtime median / P95 (s/query) |",
                  "|---|---:|---:|---:|---:|---:|"])
    summaries = {r["method"]: r for r in method_summaries}
    for method in METHODS:
        r = summaries.get(method)
        if r:
            rate = f"{r['return_rate']:.1%}" if isinstance(r["return_rate"], (int, float)) else "unavailable"
            lines.append(f"| {method} | {r['queries']} | {r['poses_returned']} | {rate} | {r['inliers_min']} / {r['inliers_median']} / {r['inliers_mean']} / {r['inliers_max']} | {r['per_query_runtime_median_seconds']} / {r['per_query_runtime_p95_seconds']} |")
        else:
            lines.append(f"| {method} | unavailable | unavailable | unavailable | unavailable | unavailable |")
    lines += ["", "## Missing outputs and validation", ""]
    lines += [f"- {item}" for item in sorted(set(missing))] or ["- No missing outputs recorded."]
    lines += ["", "## Reference-only GT alignment", "",
              f"- Alignment status: {alignment.get('status', 'not attempted') if alignment else 'not attempted'}",
              f"- Detail: {alignment.get('reason', 'no alignment diagnostic is available') if alignment else 'no alignment diagnostic is available'}",
              "- GT accuracy/recall remains withheld until the camera frame is resolved and a valid alignment is available."]
    if audit:
        lines += ["", f"Protocol audit: **{audit.get('status', 'unknown')}**."]
    lines += ["", "## Reproduction", "", "```bash", "conda activate vamr-project",
              f"python scripts/analysis/dataset/manage_sequence_wp1_wp2.py run --config {config_path.resolve()} --stage all",
              f"python scripts/analysis/dataset/manage_sequence_wp1_wp2.py report --config {config_path.resolve()}", "```", ""]
    (output / "run_report.md").write_text("\n".join(lines))
    return summary


def write_csv(path: Path, rows: list[dict], fallback_fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row)) or fallback_fields
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        if name == "run":
            p.add_argument("--stage", choices=("all", "prepare", "map", "representations", "localize", "evaluate"), default="all")
            p.add_argument("--report-output", type=Path,
                           help="Versioned report directory; defaults to <run-root>/report")
        if name == "report":
            p.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.command == "report":
        cfg = json.loads(args.config.resolve().read_text())
        if "sequence" not in cfg or "output_root" not in cfg:
            raise ValueError("Report config needs sequence and output_root")
        data, root = Path(cfg.get("data_root", "")), Path(cfg["output_root"]).expanduser().resolve()
    else:
        cfg, data, root = load_config(args.config.resolve())
    env = environment() if args.command in {"prepare", "run"} else None
    status_path, event_path, log_path = root / "status.json", root / "execution.jsonl", root / "execution.log"
    config_digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    if args.command == "prepare":
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"Refusing to prepare over existing run outputs: {root}; inspect/resume with run or report")
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(root / "config.json", {**cfg, "config_source": str(args.config.resolve()), "config_sha256": config_digest})
        atomic_json(root / "environment.json", env)
        status = {"sequence": cfg["sequence"], "state": "preparing", "config_sha256": config_digest,
                  "updated_utc": utc(), "stages": {s: "pending" for s in STAGES}}
        atomic_json(status_path, status)
        command = [sys.executable, "-u", str(RUNNER), "--config", str(args.config.resolve()), "--stage", "prepare"]
        code = run_child(command, root, status, "prepare", status_path, event_path, log_path, int(cfg["query_count"]))
        report = report_run(root, cfg, args.config, root / "report")
        print(json.dumps({"prepare_exit_code": code, "report_status": report["status"], "run_root": str(root)}, indent=2))
        raise SystemExit(code)
    if args.command == "report":
        report = report_run(root, cfg, args.config, args.output or root / "report")
        print(json.dumps({"status": report["status"], "missing_or_invalid": report["missing_or_invalid"],
                          "report": str((args.output or root / 'report') / 'run_report.md')}, indent=2))
        return
    if not status_path.is_file():
        raise RuntimeError("No manager status.json. Run prepare first, or use report for historical/pre-manager runs.")
    lock = root / "manager.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"Run lock exists at {lock}; inspect the PID/status before continuing") from exc
    os.write(fd, f"pid={os.getpid()} started={utc()}\n".encode()); os.close(fd)
    try:
        status = json.loads(status_path.read_text())
        if status.get("config_sha256") != config_digest:
            raise RuntimeError("Config differs from prepared config; create a new versioned output root")
        status["state"] = "running"; status["environment"] = env
        atomic_json(root / "environment.json", env)
        command = [sys.executable, "-u", str(RUNNER), "--config", str(args.config.resolve()), "--stage", args.stage]
        code = run_child(command, root, status, args.stage, status_path, event_path, log_path, int(cfg["query_count"]))
        report_output = args.report_output.resolve() if args.report_output else root / "report"
        summary = report_run(root, cfg, args.config, report_output)
        print(json.dumps({"run_exit_code": code, "report_status": summary["status"], "report": str(report_output / "run_report.md")}, indent=2))
        raise SystemExit(code)
    except KeyboardInterrupt:
        status["state"] = "interrupted"; status["updated_utc"] = utc(); atomic_json(status_path, status)
        append_event(event_path, {"event": "manager_interrupted"})
        raise
    except SystemExit:
        raise
    except Exception:
        status["state"] = "failed"; status["traceback"] = traceback.format_exc(); status["updated_utc"] = utc()
        atomic_json(status_path, status); append_event(event_path, {"event": "manager_exception", "traceback": status["traceback"]})
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
