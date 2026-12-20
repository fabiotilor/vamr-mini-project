#!/usr/bin/env python3
"""Plan or sequentially run the remaining automatic hybrid EDS evaluations.

Baseline generation delegates to run_full_dataset_evaluation.py. Hybrid stages
delegate to run_sequence_wp1_wp2.py. This script owns only planning, safety,
atomic suite state, logging, and recovery orchestration.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1")
SEQUENCES = (
    "00_peanuts_dark", "01_peanuts_light", "02_rocket_earth_light",
    "03_rocket_earth_dark", "04_floor_loop", "05_rpg_building",
    "06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr", "08_peanuts_running",
    "09_ziggy_flying_pieces", "10_office", "11_all_characters",
    "12_floor_eight_loop", "13_airplane", "14_ziggy_in_the_arena",
    "15_apartment_day",
)
VALIDATION_SEQUENCES = SEQUENCES[:5]
RUNNER = ROOT / "scripts/analysis/dataset/run_sequence_wp1_wp2.py"
BASELINE_SUITE = ROOT / "scripts/analysis/dataset/run_full_dataset_evaluation.py"
AUDITOR = ROOT / "scripts/analysis/dataset/audit_matched_sequence_wp1_wp2.py"
CALIBRATION = ROOT / "data/official_calibration/00_calib_results.zip"
STAGES = ("prepare", "map", "representations", "localize", "evaluate", "finalize")
REQUIRED_STAGE_MARKERS = (
    "prepare", "map", "event_images", "e2vid_images", "localize_WP1_RGB",
    "localize_WP2_count", "localize_WP2_time_surface", "localize_WP2_E2VID",
)
DEFAULT_RESERVE_GIB = 100
HEARTBEAT_SECONDS = 60
# Recorded successful map runs peaked at 887 MiB PyTorch allocation; E2VID's
# pilot peak was 489 MiB. Keep a 2 GiB free-device safety margin beyond those
# allocations rather than requiring more VRAM than the GTX 1660 SUPER has.
DEFAULT_MIN_GPU_FREE_MIB = 2048
GPU_INTENSIVE_STAGES = frozenset(("map", "representations", "localize"))


class GPUStagePreflightError(RuntimeError):
    """A GPU-dependent stage was refused by its just-in-time resource check."""


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text()) if path.is_file() else default
    except (OSError, json.JSONDecodeError):
        return default


def atomic_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def protocol_audit_valid(path: Path, sequence: str, queries: int) -> tuple[bool, str]:
    audit = read_json(path)
    if not audit or audit.get("status") != "passed":
        return False, "full-protocol audit missing or not passed"
    if audit.get("sequence") not in (None, sequence) or audit.get("query_count") != queries:
        return False, "protocol audit identity/query count mismatch"
    if "prepare_split" == audit.get("audit_scope"):
        return False, "prepare-only audit cannot validate a baseline map"
    if not isinstance(audit.get("registered_reference_count"), int) and not isinstance(audit.get("map_statistics"), dict):
        return False, "full-protocol audit lacks registered-map evidence"
    gt = audit.get("gt_accuracy_and_recall", audit.get("ground_truth_pose_accuracy", ""))
    if "withheld" not in str(gt).lower():
        return False, "audit does not explicitly withhold GT accuracy"
    return True, "passed full-protocol audit"


def outputs_valid(run_root: Path, fingerprint: str | None = None) -> tuple[bool, list[str]]:
    problems = []
    for stage in REQUIRED_STAGE_MARKERS:
        path = run_root / "stage_state" / f"{stage}.json"
        marker = read_json(path)
        if not marker or marker.get("stage") != stage or not marker.get("outputs"):
            problems.append(f"missing/invalid {stage} stage manifest")
            continue
        if fingerprint and marker.get("config_sha256") != fingerprint:
            problems.append(f"{stage} fingerprint mismatch")
        for item in marker["outputs"]:
            artifact = run_root / item.get("path", "")
            if not artifact.is_file() or artifact.stat().st_size != item.get("size_bytes"):
                problems.append(f"missing/size mismatch: {item.get('path')}")
            elif item.get("sha256") and sha256(artifact) != item["sha256"]:
                problems.append(f"checksum mismatch: {item.get('path')}")
    return not problems, problems


def stage_marker_valid(run_root: Path, stage: str, fingerprint: str | None = None) -> bool:
    record = read_json(run_root / "stage_state" / f"{stage}.json")
    if not record or record.get("stage") != stage or not record.get("outputs"):
        return False
    if fingerprint and record.get("config_sha256") != fingerprint:
        return False
    for item in record["outputs"]:
        path = run_root / item.get("path", "")
        if not path.is_file() or path.stat().st_size != item.get("size_bytes"):
            return False
        if item.get("sha256") and sha256(path) != item["sha256"]:
            return False
    return True


def probe_gpu(gpu_index: int) -> dict:
    """Read current CUDA availability and free/total memory for one device."""
    try:
        import torch
        if not torch.cuda.is_available() or gpu_index >= torch.cuda.device_count():
            return {"cuda_available": False, "gpu_index": gpu_index}
        with torch.cuda.device(gpu_index):
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            name = torch.cuda.get_device_name(gpu_index)
        return {"cuda_available": True, "gpu_index": gpu_index, "gpu_name": name,
                "free_bytes": int(free_bytes), "total_bytes": int(total_bytes),
                "free_mib": int(free_bytes // 1024**2),
                "total_mib": int(total_bytes // 1024**2)}
    except Exception as exc:
        return {"cuda_available": False, "gpu_index": gpu_index,
                "probe_error": f"{type(exc).__name__}: {exc}"}


def gpu_preflight_error(stage: str, probe: dict, min_free_mib: int) -> str | None:
    if not probe.get("cuda_available"):
        detail = probe.get("probe_error")
        suffix = f" Probe error: {detail}." if detail else ""
        return (f"{stage} GPU preflight failed: CUDA device {probe.get('gpu_index')} is unavailable."
                f" This stage requires CUDA; CPU fallback is refused.{suffix}")
    free_mib = int(probe.get("free_mib", 0))
    if free_mib < min_free_mib:
        return (f"{stage} GPU preflight failed: {probe.get('gpu_name', 'selected GPU')} has "
                f"{free_mib} MiB free; configured minimum is {min_free_mib} MiB. "
                "The stage was not started; CPU fallback is refused.")
    return None


def require_gpu_for_stage(stage: str, gpu_index: int, min_free_mib: int,
                          probe=probe_gpu) -> dict:
    result = probe(gpu_index)
    error = gpu_preflight_error(stage, result, min_free_mib)
    if error:
        raise GPUStagePreflightError(error)
    return result


def stage_needs_gpu_work(stage: str, run_root: Path) -> bool:
    """Avoid a GPU guard only when the stage and all its constituents validate."""
    if stage not in GPU_INTENSIVE_STAGES:
        return False
    metadata = read_json(run_root / "run_metadata.json", {})
    fingerprint = metadata.get("config_sha256")
    if not fingerprint:
        return True
    if stage == "map":
        return not stage_marker_valid(run_root, "map", fingerprint)
    if stage == "representations":
        return not all(stage_marker_valid(run_root, name, fingerprint)
                       for name in ("event_images", "e2vid_images", "representations"))
    return not all(stage_marker_valid(run_root, name, fingerprint)
                   for name in ("localize_WP1_RGB", "localize_WP2_count",
                                "localize_WP2_time_surface", "localize_WP2_E2VID", "localize"))


def completed_hybrid(sequence: str, runs_root: Path) -> dict | None:
    candidates = sorted((runs_root / sequence).glob("hybrid_auto_v*"), reverse=True)
    for run in candidates:
        meta = read_json(run / "run_metadata.json", {})
        cfg = meta.get("config", {})
        if cfg.get("sequence") != sequence or cfg.get("pair_generation") != "hybrid":
            continue
        if cfg.get("initial_pair_strategy") != "automatic_verified_geometry":
            continue
        valid, problems = outputs_valid(run, meta.get("config_sha256"))
        audit_path = run / "protocol_validation.json"
        audit_ok, audit_reason = protocol_audit_valid(audit_path, sequence, int(cfg.get("query_count", 22)))
        auto_audit = read_json(run / "map/hybrid_auto_initialization_audit.json", {})
        if valid and audit_ok and auto_audit.get("status") == "passed":
            return {"path": str(run), "audit": str(audit_path), "fingerprint": meta["config_sha256"]}
    return None


def _reference_names(run: Path) -> list[str]:
    path = run / "reference_selection.csv"
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return [row["image"] for row in csv.DictReader(stream)]


def baseline_candidate(sequence: str, runs_root: Path) -> dict:
    if sequence == "01_peanuts_light":
        # The validated 01 exhaustive result predates the canonical DATA run
        # layout. Reuse it in place: the legacy-aware comparator verifies its
        # query/reference split and reports unavailable map-pair/timing data.
        legacy = ROOT / "data/01_peanuts_light"
        audit = legacy / "matched_wp1_wp2_consolidated_v3/matched_protocol_validation.json"
        try:
            validation = read_json(audit, {})
            queries = [line.strip() for line in
                       (legacy / "e2vid_wp2_heldout_22_queries.txt").read_text().splitlines() if line.strip()]
            refs = [line.strip() for line in
                    (legacy / "wp1_rgb_common_map_22query_v3/reference_images.txt").read_text().splitlines() if line.strip()]
            required = [legacy / "reconstruction_superpoint_common/images.bin",
                        legacy / "reconstruction_superpoint_common/points3D.bin",
                        legacy / "matched_wp1_wp2_consolidated_v3/matched_per_query_results.csv",
                        legacy / "matched_wp1_wp2_consolidated_v3/matched_method_summary.csv"]
            with (legacy / "matched_wp1_wp2_consolidated_v3/matched_per_query_results.csv").open(newline="") as stream:
                result_rows = list(csv.DictReader(stream))
            legacy_methods = {"WP2_count" if row.get("method") == "WP2_event_count" else row.get("method")
                              for row in result_rows}
            rows_by_method = {}
            for row in result_rows:
                method = "WP2_count" if row.get("method") == "WP2_event_count" else row.get("method")
                rows_by_method.setdefault(method, []).append(row)
            if (validation.get("validation_passed") is not True or len(queries) != 22
                    or len(set(queries)) != 22 or len(refs) != 293 or len(set(refs)) != len(refs)
                    or set(queries) & set(refs)
                    or validation.get("planned_queries") != 22
                    or validation.get("registered_map_references") != 293
                    or validation.get("rgb_exhaustive_pair_count") != 22 * 293
                    or validation.get("wp2_artifacts_reused_without_rerun") is not True
                    or len(result_rows) != 88
                    or legacy_methods != {"WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID"}
                    or any(len(rows_by_method.get(method, [])) != 22 for method in legacy_methods)
                    or any(row.get("pose_returned", "").lower() != "true"
                           for row in result_rows)
                    or any(not path.is_file() or path.stat().st_size == 0 for path in required)):
                raise ValueError("legacy validation, split, map, or localization artifacts are incomplete")
            return {"path": str(legacy), "ready": True, "reason": "passed validated legacy exhaustive baseline",
                    "audit": str(audit), "query_count": 22, "reference_count": len(refs),
                    "legacy": True, "reuse_features": False}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return {"path": str(legacy), "ready": False,
                    "reason": f"legacy exhaustive baseline failed read-only validation: {exc}"}
    run = runs_root / sequence / "matched_v1"
    meta = read_json(run / "run_metadata.json", {})
    cfg = meta.get("config", {})
    prepared = read_json(run / "prepared_sequence.json", {})
    query_count = len(prepared.get("query_windows", []))
    if not meta or cfg.get("sequence") != sequence or query_count != 22:
        return {"path": str(run), "ready": False,
                "reason": "no identified 22-query exhaustive matched baseline"}
    if cfg.get("pair_generation", "exhaustive") != "exhaustive":
        return {"path": str(run), "ready": False, "reason": "baseline map strategy is not exhaustive"}
    valid, issues = outputs_valid(run, meta.get("config_sha256"))
    if not valid:
        return {"path": str(run), "ready": False,
                "reason": "baseline stages incomplete or invalid", "issues": issues[:8]}
    audit = run / "protocol_validation.json"
    audit_ok, why = protocol_audit_valid(audit, sequence, query_count)
    if not audit_ok:
        audit = run / "report/protocol_validation.json"
        audit_ok, why = protocol_audit_valid(audit, sequence, query_count)
    audit_path = str(audit) if audit_ok else None
    if not audit_ok:
        # Read-only audit to a temporary file classifies an otherwise completed
        # baseline without writing into its experiment directory.
        with tempfile.TemporaryDirectory(prefix=f"{sequence}-baseline-audit-") as temp:
            candidate = Path(temp) / "protocol_validation.json"
            run_audit = subprocess.run([sys.executable, str(AUDITOR), "--run-root", str(run),
                                        "--output", str(candidate)], capture_output=True, text=True)
            if run_audit.returncode == 0:
                audit_ok, why = protocol_audit_valid(candidate, sequence, query_count)
                if audit_ok:
                    audit_path = None  # persist externally when execution begins
    refs = _reference_names(run)
    if not refs or len(refs) != len(set(refs)):
        return {"path": str(run), "ready": False, "reason": "reference selection missing/invalid"}
    map_state = read_json(run / "stage_state/map.json", {})
    feature_recorded = any(item.get("path") == "map/map_superpoint.h5"
                           for item in map_state.get("outputs", []))
    features = run / "map/map_superpoint.h5"
    feature_groups_match = False
    if features.is_file():
        try:
            import h5py
            with h5py.File(features, "r") as h5:
                feature_groups_match = set(h5.keys()) == set(refs)
        except Exception:
            pass
    return {"path": str(run), "ready": audit_ok,
            "reason": why if audit_ok else why,
            "audit": audit_path,
            "query_count": query_count, "reference_count": len(refs),
            "feature_file_present": features.is_file(), "feature_groups_match": feature_groups_match,
            "feature_manifest_recorded": feature_recorded,
            "reuse_features": bool(feature_recorded and feature_groups_match)}


def classify_sequence(sequence: str, dataset_root: Path, runs_root: Path,
                      archive_root: Path, *, hybrid_only: bool = False) -> dict:
    data = dataset_root / "sequences" / sequence
    archive = archive_root / f"{sequence}.tgz"
    archive_present = False if hybrid_only else archive.is_file()
    result = {"sequence": sequence, "classification": None,
              "data_root": str(data), "archive": str(archive),
              "archive_present": archive_present, "extraction_present": data.is_dir(),
              "calibration_present": CALIBRATION.is_file()}
    if hybrid_only:
        # A hybrid-only run starts fresh. Do not search prior runs or baselines.
        finished, baseline = None, {}
    else:
        finished = completed_hybrid(sequence, runs_root)
        baseline = {} if finished else baseline_candidate(sequence, runs_root)
    return classify_from_evidence(sequence, finished, baseline, archive_present, data.is_dir(),
                                  CALIBRATION.is_file(), data, archive, hybrid_only=hybrid_only)


def classify_from_evidence(sequence: str, finished: dict | None, baseline: dict,
                           archive_present: bool, extraction_present: bool,
                           calibration_present: bool, data: Path, archive: Path,
                           *, hybrid_only: bool = False) -> dict:
    result = {"sequence": sequence, "classification": None,
              "data_root": str(data), "archive": str(archive),
              "archive_present": archive_present, "extraction_present": extraction_present,
              "calibration_present": calibration_present}
    if finished:
        result.update(classification="already_completed_and_valid", hybrid=finished,
                      action="skip")
        return result
    if not calibration_present:
        result.update(classification="blocked_by_technical_issue", action="blocked",
                      reason=f"required official calibration is missing: {CALIBRATION}")
        return result
    if hybrid_only:
        result.update(classification=("ready_for_hybrid_evaluation" if extraction_present
                                      else "blocked_by_technical_issue"),
                      action=("run_hybrid" if extraction_present else "blocked"),
                      reason=("hybrid-only fresh run; no exhaustive baseline dependency"
                              if extraction_present else "required extracted sequence inputs are missing"))
        return result
    result["baseline"] = baseline
    if baseline.get("ready"):
        result.update(classification="ready_for_hybrid_evaluation",
                      action="run_hybrid", reason=baseline["reason"])
        return result
    if archive.is_file():
        result.update(classification="needs_exhaustive_baseline_or_preparation",
                      action="prepare_baseline_then_hybrid", reason=baseline["reason"])
        return result
    result.update(classification="blocked_by_technical_issue", action="blocked",
                  reason="required sequence archive is missing and no valid 22-query baseline is available")
    return result


def build_manifest(dataset_root: Path = DATA, archive_root: Path = ROOT / "data",
                   sequences: tuple[str, ...] = SEQUENCES, *, runs_root: Path | None = None,
                   hybrid_only: bool = False) -> dict:
    runs = runs_root or dataset_root / "runs"
    if hybrid_only:
        rows = [classify_sequence(s, dataset_root, runs, archive_root, hybrid_only=True)
                for s in sequences]
    else:
        rows = [classify_sequence(s, dataset_root, runs, archive_root) for s in sequences]
    for row in rows:
        if hybrid_only:
            if row["extraction_present"] and row["calibration_present"]:
                row.update(classification="ready_for_hybrid_evaluation", action="run_hybrid",
                           reason="hybrid-only fresh run; no exhaustive baseline dependency")
            else:
                row.update(classification="blocked_by_technical_issue", action="blocked",
                           reason="hybrid-only run requires extracted sequence inputs and official calibration")
        if hybrid_only and row["classification"] == "ready_for_hybrid_evaluation":
            row["planned_action"] = {"kind": "fresh_hybrid_stages",
                "output_root": str(runs / row["sequence"] / "hybrid_auto_v1"),
                "stages": list(STAGES)}
        elif row["classification"] == "already_completed_and_valid":
            existing_root = Path(row["hybrid"]["path"])
            gt_done = (existing_root / "absolute_pose_evaluation_v1/status.json").is_file()
            row["planned_action"] = {"kind": "skip" if gt_done else "posthoc_gt_evaluation",
                "run_root": row["hybrid"]["path"],
                "note": "reuse all existing mapping/localization outputs; run only GT stage" if not gt_done else "all required stages are complete"}
        elif row["classification"] == "ready_for_hybrid_evaluation":
            row["planned_action"] = {"kind": "run_hybrid_stages",
                "output_root": str(select_output_root(row["sequence"], runs)),
                "stages": list(STAGES)}
        elif row["classification"] == "needs_exhaustive_baseline_or_preparation":
            row["planned_action"] = {"kind": "baseline_then_hybrid",
                "baseline_command": [sys.executable, str(BASELINE_SUITE), "--sequence", row["sequence"],
                    "--resume", "--dataset-root", str(dataset_root), "--archive-dir", str(archive_root)],
                "hybrid_stages": list(STAGES),
                "note": "Hybrid output version is selected after baseline audit and validation."}
        else:
            row["planned_action"] = {"kind": "blocked", "reason": row.get("reason")}
    classes = {key: [r["sequence"] for r in rows if r["classification"] == key]
               for key in ("already_completed_and_valid", "ready_for_hybrid_evaluation",
                           "needs_exhaustive_baseline_or_preparation", "blocked_by_technical_issue",
                           "not_suitable_for_automatic_processing")}
    try:
        free = shutil.disk_usage(dataset_root).free
        storage = {"available_bytes": free, "available_gib": round(free / 1024**3, 2)}
    except OSError as exc:
        storage = {"error": str(exc)}
    gt_accuracy = "evaluated under disclosed rgb_cam0 source-frame assumption; query validity is gap checked"
    return {"schema_version": 1, "created_utc": utc(), "dataset_root": str(dataset_root),
            "suite_root": str(runs.parent), "hybrid_only": hybrid_only,
            "sequence_count": len(rows), "classifications": classes,
            "gt_pose_accuracy": gt_accuracy,
            "storage_snapshot": storage, "sequences": rows}


def manifest_markdown(manifest: dict) -> str:
    labels = {"already_completed_and_valid": "Completed and valid",
              "ready_for_hybrid_evaluation": "Ready for hybrid",
              "needs_exhaustive_baseline_or_preparation": "Needs baseline/preparation",
              "blocked_by_technical_issue": "Blocked",
              "not_suitable_for_automatic_processing": "Not suitable"}
    lines = ["# Automatic hybrid dataset suite readiness", "",
             f"Generated {manifest['created_utc']}. Absolute pose evaluation uses the disclosed rgb_cam0 source-frame assumption and records invalid GT timestamps explicitly.", "",
             "| Sequence | Classification | Current evidence / next action |", "|---|---|---|"]
    for row in manifest["sequences"]:
        baseline = row.get("baseline", {})
        details = row.get("reason", baseline.get("reason", row.get("action", "")))
        lines.append(f"| {row['sequence']} | {labels[row['classification']]} | {details} |")
    lines += ["", "## Totals", ""]
    for key, names in manifest["classifications"].items():
        lines.append(f"- {labels[key]}: {len(names)}" + (f" ({', '.join(names)})" if names else ""))
    return "\n".join(lines) + "\n"


def startup_preflight(dataset_root: Path, reserve_gib: float,
                      gpu_index: int, min_gpu_free_mib: int) -> dict:
    result = {"dataset_root_mounted": dataset_root.is_dir(), "calibration_present": CALIBRATION.is_file(),
              "reserve_gib": reserve_gib, "gpu_index": gpu_index,
              "errors": []}
    if not dataset_root.is_dir():
        result["errors"].append(f"DATA volume is unavailable: {dataset_root}")
        return result
    usage = shutil.disk_usage(dataset_root)
    result["disk_free_bytes"] = usage.free
    result["disk_free_gib"] = round(usage.free / 1024**3, 2)
    if usage.free < reserve_gib * 1024**3:
        result["errors"].append(f"free space below configured {reserve_gib:g} GiB reserve")
    probe = dataset_root / f".hybrid_suite_write_check_{os.getpid()}"
    try:
        probe.write_text("ok\n")
        probe.unlink()
        result["data_writable"] = True
    except OSError as exc:
        result["data_writable"] = False
        result["errors"].append(f"DATA volume is not writable: {exc}")
    if not CALIBRATION.is_file():
        result["errors"].append(f"calibration missing: {CALIBRATION}")
    else:
        import zipfile
        try:
            with zipfile.ZipFile(CALIBRATION) as archive:
                bad = archive.testzip()
                names = archive.namelist()
                yaml_members = [n for n in names if "camchain" in n and n.endswith((".yaml", ".yml"))]
                if bad or not yaml_members:
                    raise RuntimeError(f"invalid calibration archive (bad member={bad}, camchain={bool(yaml_members)})")
        except Exception as exc:
            result["errors"].append(f"calibration archive validation failed: {exc}")
    active = []
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for item in proc_root.iterdir():
            if not item.name.isdigit() or int(item.name) == os.getpid():
                continue
            try:
                cmd = (item / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if ("run_sequence_wp1_wp2.py" in cmd or "run_full_dataset_evaluation.py" in cmd
                    or "run_hybrid_dataset_suite.py" in cmd):
                if "run_hybrid_dataset_suite.py" not in cmd:
                    active.append({"pid": int(item.name), "command": cmd[:300]})
    result["conflicting_evaluation_processes"] = active
    if active:
        result["errors"].append("another dataset/sequence evaluation process is active")
    try:
        import torch
        result["torch"] = torch.__version__
    except Exception as exc:
        result["errors"].append(f"PyTorch import failed: {exc}")
    gpu = probe_gpu(gpu_index)
    result.update(gpu)
    gpu_error = gpu_preflight_error("suite startup", gpu, min_gpu_free_mib)
    if gpu_error:
        result["errors"].append(gpu_error)
    if os.environ.get("CONDA_DEFAULT_ENV") != "vamr-project":
        result["errors"].append("activate the vamr-project Conda environment")
    assets = (dataset_root / "assets/rpg_e2vid", dataset_root / "assets/E2VID_lightweight.pth.tar")
    missing_assets = [str(path) for path in assets if not path.exists()]
    if missing_assets:
        result["errors"].append("required E2VID assets are missing: " + ", ".join(missing_assets))
    return result


def log(message: str, master: Path, console=True) -> None:
    line = f"[{utc()}] {message}"
    if console:
        print(line, flush=True)
    master.parent.mkdir(parents=True, exist_ok=True)
    with master.open("a") as stream:
        stream.write(line + "\n")


def attempt_sequence(operation) -> dict:
    """Turn one sequence exception into a result so the caller can continue."""
    try:
        return operation()
    except KeyboardInterrupt:
        raise
    except GPUStagePreflightError as exc:
        return {"status": "blocked", "error": str(exc), "finished_utc": utc()}
    except Exception as exc:
        return {"status": "failed", "error": str(exc), "traceback": traceback.format_exc(),
                "finished_utc": utc()}


def run_logged(command: list[str], log_path: Path, master: Path, status: dict,
               status_path: Path, sequence: str, stage: str, env: dict | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=0, start_new_session=True, env=env)
    status.update(active_sequence=sequence, active_stage=stage, active_pid=proc.pid,
                  active_started_utc=utc(), state="running", updated_utc=utc())
    atomic_json(status_path, status)
    log(f"{sequence} {stage}: started; pid={proc.pid}; command={' '.join(command)}", master)
    next_beat = started + HEARTBEAT_SECONDS
    fd = proc.stdout.fileno()
    try:
        with log_path.open("ab", buffering=0) as out:
            pending = bytearray()
            eof = False
            while proc.poll() is None or (not eof and select.select([fd], [], [], 0)[0]):
                ready = [] if eof else select.select([fd], [], [], 1.0)[0]
                if ready:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        eof = True
                    else:
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                        out.write(chunk)
                        for byte in chunk:
                            if byte in (10, 13):
                                line = bytes(pending).decode("utf-8", "replace").strip()
                                pending.clear()
                                if line:
                                    log(f"{sequence} {stage}: {line}", master, console=False)
                            else:
                                pending.append(byte)
                now_mono = time.monotonic()
                if now_mono >= next_beat:
                    elapsed = int(now_mono - started)
                    status.update(updated_utc=utc(), active_elapsed_seconds=elapsed)
                    atomic_json(status_path, status)
                    log(f"{sequence} {stage}: heartbeat; elapsed {elapsed // 60}m {elapsed % 60}s; pid={proc.pid}", master)
                    next_beat = now_mono + HEARTBEAT_SECONDS
            if pending:
                out.write(pending)
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        raise
    code = proc.wait()
    elapsed = time.monotonic() - started
    log(f"{sequence} {stage}: exited {code}; elapsed {elapsed:.1f}s", master)
    status.update(active_sequence=None, active_stage=None, active_pid=None,
                  active_elapsed_seconds=None, updated_utc=utc())
    atomic_json(status_path, status)
    return code


def lock_suite(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        stream.close()
        raise RuntimeError(f"another hybrid dataset suite is active: {path}") from exc
    stream.seek(0)
    stream.truncate()
    stream.write(f"pid={os.getpid()} started={utc()}\n")
    stream.flush()
    return stream


def select_output_root(sequence: str, runs_root: Path) -> Path:
    parent = runs_root / sequence
    existing = sorted(parent.glob("hybrid_auto_v*")) if parent.exists() else []
    for root in reversed(existing):
        meta = read_json(root / "run_metadata.json", {})
        if not meta:
            continue
        cfg_path = Path(meta.get("config_path", ""))
        cfg = read_json(cfg_path, {}) if cfg_path.is_file() else {}
        if (cfg == meta.get("config") and cfg.get("sequence") == sequence
                and cfg.get("output_root") == str(root.resolve())
                and meta.get("software", {}).get("runner_sha256") == sha256(RUNNER)
                and recompute_fingerprint(cfg, meta.get("software", {}).get("hloc_revision", ""))
                    == meta.get("config_sha256")):
            # The runner will independently verify each saved stage before skipping it.
            return root
    version = 1
    while (parent / f"hybrid_auto_v{version}").exists():
        version += 1
    return parent / f"hybrid_auto_v{version}"


def recompute_fingerprint(config: dict, hloc_revision: str) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical + sha256(RUNNER).encode() + hloc_revision.encode()).hexdigest()


def generate_hybrid_config(sequence: str, baseline: dict, output: Path,
                           audit_path: Path, dataset_root: Path) -> dict:
    if not baseline.get("path"):
        data_root = dataset_root / "sequences" / sequence
        # Hybrid-only runs have no exhaustive baseline. Still provide the
        # mapper's required immutable isolation snapshot using a dedicated
        # sentinel outside the per-sequence output tree.
        suite_root = output.resolve().parents[2]
        isolation_root = (
            suite_root / "orchestrator/hybrid_dataset_suite/isolation/exhaustive_baseline"
        )
        isolation_root.mkdir(parents=True, exist_ok=True)
        return {
            "isolation_roots": {
                "exhaustive_baseline": str(isolation_root.resolve())
            },
            "schema_version": 1, "sequence": sequence,
            "data_root": str(data_root.resolve()), "output_root": str(output.resolve()),
            "camera_calibration_zip": str(CALIBRATION.resolve()),
            "query_count": 22, "map_stride": 5, "event_window_ms": 10,
            "event_window_alignment": "trailing",
            "time_surface_tau_ms": 5, "ransac_threshold_px": 12,
            "ransac_seed": 42, "mapper_seed": 42,
            "success_position_m": 0.1, "success_rotation_deg": 5.0,
            "released_ground_truth_frame": "rgb_cam0", "ground_truth_max_gap_factor": 3.0,
            "e2vid_repo": str((dataset_root / "assets/rpg_e2vid").resolve()),
            "e2vid_checkpoint": str((dataset_root / "assets/E2VID_lightweight.pth.tar").resolve()),
            "e2vid_warmup_ms": 1000, "e2vid_step_ms": 10,
            "map_min_registered_images": 30,
            "pair_generation": "hybrid", "temporal_neighbors": 10, "retrieval_top_k": 20,
            "initial_pair_strategy": "automatic_verified_geometry",
            "initialization_fallback_limit": 8, "initialization_min_verified_inliers": 100,
            "initialization_min_cheirality_fraction": 0.60,
            "initialization_min_median_parallax_deg": 1.0,
            "initialization_max_median_parallax_deg": 60.0,
            "initialization_min_grid_cells": 4,
            "skip_baseline_comparison": True,
        }
    base_root = Path(baseline["path"])
    if sequence == "01_peanuts_light" and baseline.get("legacy"):
        legacy_root = base_root
        return {
            "schema_version": 1,
            "sequence": sequence,
            "data_root": str(legacy_root),
            "output_root": str(output.resolve()),
            "camera_calibration_zip": str(CALIBRATION),
            "query_count": 22,
            "map_stride": 5,
            "event_window_ms": 10,
            "event_window_alignment": "trailing",
            "time_surface_tau_ms": 5,
            "ransac_threshold_px": 12,
            "ransac_seed": 42,
            "mapper_seed": 42,
            "success_position_m": 0.1,
            "success_rotation_deg": 5.0,
            "released_ground_truth_frame": "rgb_cam0",
            "ground_truth_max_gap_factor": 3.0,
            "e2vid_repo": str(dataset_root / "assets/rpg_e2vid"),
            "e2vid_checkpoint": str(dataset_root / "assets/E2VID_lightweight.pth.tar"),
            "e2vid_warmup_ms": 1000,
            "e2vid_step_ms": 10,
            "map_min_registered_images": 30,
            "legacy_query_list": str(legacy_root / "e2vid_wp2_heldout_22_queries.txt"),
            "legacy_reference_list": str(legacy_root / "wp1_rgb_common_map_22query_v3/reference_images.txt"),
            "pair_generation": "hybrid",
            "temporal_neighbors": 10,
            "retrieval_top_k": 20,
            "initial_pair_strategy": "automatic_verified_geometry",
            "initialization_fallback_limit": 8,
            "initialization_min_verified_inliers": 100,
            "initialization_min_cheirality_fraction": 0.60,
            "initialization_min_median_parallax_deg": 1.0,
            "initialization_max_median_parallax_deg": 60.0,
            "initialization_min_grid_cells": 4,
            "comparison_baseline": str(legacy_root),
            "isolation_roots": {"legacy_exhaustive_baseline": str(legacy_root)},
        }
    metadata = read_json(base_root / "run_metadata.json", {})
    cfg = dict(metadata["config"])
    cfg.setdefault("event_window_alignment", "trailing")
    cfg.update({"output_root": str(output.resolve()),
        "reuse_prepared_from": str(base_root.resolve()),
        "reuse_prepared_audit_output": str(audit_path.resolve()),
        "pair_generation": "hybrid", "temporal_neighbors": 10, "retrieval_top_k": 20,
        "initial_pair_strategy": "automatic_verified_geometry", "initialization_fallback_limit": 8,
        "initialization_min_verified_inliers": 100,
        "initialization_min_cheirality_fraction": 0.60,
        "initialization_min_median_parallax_deg": 1.0,
        "initialization_max_median_parallax_deg": 60.0,
        "initialization_min_grid_cells": 4,
        "released_ground_truth_frame": "rgb_cam0",
        "ground_truth_max_gap_factor": 3.0,
        "comparison_baseline": str(base_root.resolve()),
        "isolation_roots": {"exhaustive_baseline": str(base_root.resolve())}})
    cfg.pop("gt_camera_frame", None)
    cfg.pop("frame_evidence", None)
    map_state = read_json(base_root / "stage_state/map.json", {})
    feature_entry = next((x for x in map_state.get("outputs", [])
                          if x.get("path") == "map/map_superpoint.h5"), None)
    feature_path = base_root / "map/map_superpoint.h5"
    if feature_entry and feature_path.is_file():
        cfg["reuse_superpoint_features_from"] = str(feature_path.resolve())
    else:
        cfg.pop("reuse_superpoint_features_from", None)
    return cfg


def ensure_baseline(sequence: str, args, master: Path, status: dict,
                    status_path: Path, seqlog: Path) -> dict:
    root = args.dataset_root / "runs" / sequence / "matched_v1"
    cmd = [sys.executable, "-u", str(BASELINE_SUITE), "--sequence", sequence,
           "--resume", "--dataset-root", str(args.dataset_root), "--archive-dir", str(args.archive_dir)]
    code = run_logged(cmd, seqlog, master, status, status_path, sequence, "exhaustive_baseline")
    if code:
        raise RuntimeError(f"existing full-dataset baseline orchestrator exited {code}")
    return baseline_candidate(sequence, args.dataset_root / "runs")


def run_sequence(sequence: str, plan: dict, args, master: Path,
                 status: dict, status_path: Path) -> dict:
    runs_root = args.suite_root / "runs"
    baseline = {} if args.hybrid_only else plan.get("baseline", {})
    if not args.hybrid_only and not baseline.get("ready") and sequence != "01_peanuts_light":
        baseline = ensure_baseline(sequence, args, master, status, status_path,
                                   args.suite_root / "orchestrator/hybrid_dataset_suite/logs" / sequence / "baseline.log")
    if not args.hybrid_only and not baseline.get("ready"):
        raise RuntimeError("exhaustive baseline is not reusable after prerequisite processing: " + baseline.get("reason", "unknown"))
    audit_path = Path(baseline["audit"]) if baseline.get("audit") else Path()
    if args.hybrid_only:
        audit_ok, why = True, "hybrid-only; no exhaustive baseline or audit dependency"
    elif baseline.get("legacy"):
        audit_ok = read_json(audit_path, {}).get("validation_passed") is True
        why = "passed validated legacy baseline audit" if audit_ok else "legacy audit did not pass"
    else:
        audit_ok, why = protocol_audit_valid(audit_path, sequence, 22) if baseline.get("audit") else (False, "audit needs persistent output")
    if not args.hybrid_only and not audit_ok:
        audit_path = args.suite_root / "orchestrator/hybrid_dataset_suite/baseline_audits" / f"{sequence}.json"
        if not audit_path.exists():
            code = run_logged([sys.executable, "-u", str(AUDITOR), "--run-root", baseline["path"],
                               "--output", str(audit_path)],
                              args.suite_root / "orchestrator/hybrid_dataset_suite/logs" / sequence / "baseline_audit.log",
                              master, status, status_path, sequence, "baseline_audit")
            if code:
                raise RuntimeError(f"read-only baseline audit exited {code}")
        audit_ok, why = protocol_audit_valid(audit_path, sequence, 22)
        if not audit_ok:
            raise RuntimeError(f"baseline audit failed: {why}")
    output = (runs_root / sequence / "hybrid_auto_v1" if args.hybrid_only
              else select_output_root(sequence, runs_root))
    if args.hybrid_only and output.exists():
        raise FileExistsError(f"hybrid-only output already exists; refusing reuse: {output}")
    cfg = generate_hybrid_config(sequence, baseline, output, audit_path, args.dataset_root)
    cfg_dir = args.suite_root / "orchestrator/hybrid_dataset_suite/configs"
    cfg_path = cfg_dir / f"{sequence}_{output.name}.json"
    if cfg_path.exists() and read_json(cfg_path) != cfg:
        raise FileExistsError(f"preserving existing generated config with different values: {cfg_path}")
    if not cfg_path.exists():
        atomic_json(cfg_path, cfg)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
    for stage in STAGES:
        if stage in GPU_INTENSIVE_STAGES and stage_needs_gpu_work(stage, output):
            gpu = require_gpu_for_stage(stage, args.gpu_index, args.min_gpu_free_mib)
            log(f"{sequence} {stage}: GPU guard passed; {gpu['gpu_name']} has "
                f"{gpu['free_mib']} MiB free (minimum {args.min_gpu_free_mib} MiB)", master)
        stage_log = args.suite_root / "orchestrator/hybrid_dataset_suite/logs" / sequence / f"{stage}.log"
        command = [sys.executable, "-u", str(RUNNER), "--config", str(cfg_path), "--stage", stage]
        code = run_logged(command, stage_log, master, status, status_path, sequence, stage, env)
        if code:
            raise RuntimeError(f"hybrid stage {stage} exited {code}")
    gt_status = read_json(output / "absolute_pose_evaluation_v1/status.json", {})
    if args.hybrid_only:
        meta = read_json(output / "run_metadata.json", {})
        if (not outputs_valid(output, meta.get("config_sha256"))[0]
                or not gt_status.get("status")):
            raise RuntimeError("hybrid-only stages returned success but fresh stage/evaluation outputs did not validate")
        return {"status": "completed", "run_root": str(output), "config": str(cfg_path),
                "gt_accuracy": gt_status}
    valid = completed_hybrid(sequence, runs_root)
    if not valid or Path(valid["path"]) != output.resolve():
        raise RuntimeError("hybrid stages returned success but saved manifests/audit did not validate")
    return {"status": "completed", "run_root": str(output), "config": str(cfg_path),
            "protocol_audit": valid["audit"], "gt_accuracy": gt_status}


def evaluate_completed_run(sequence: str, run_root: Path, args, master: Path,
                           status: dict, status_path: Path) -> dict:
    """Run only the new GT stage against immutable existing map/localization artifacts."""
    metadata = read_json(run_root / "run_metadata.json", {})
    config = dict(metadata.get("config", {}))
    if not config:
        raise RuntimeError(f"Completed run has no saved configuration: {run_root}")
    config.update({"released_ground_truth_frame": "rgb_cam0",
                   "ground_truth_max_gap_factor": 3.0})
    config_dir = args.suite_root / "orchestrator/hybrid_dataset_suite/configs"
    config_path = config_dir / f"{sequence}_{run_root.name}_posthoc_gt.json"
    if config_path.exists() and read_json(config_path) != config:
        raise FileExistsError(f"Preserving post-hoc config with different values: {config_path}")
    if not config_path.exists():
        atomic_json(config_path, config)
    log_path = args.suite_root / "orchestrator/hybrid_dataset_suite/logs" / sequence / "evaluate.log"
    code = run_logged([sys.executable, "-u", str(RUNNER), "--config", str(config_path),
                       "--stage", "evaluate"], log_path, master, status, status_path,
                      sequence, "evaluate")
    if code:
        raise RuntimeError(f"post-hoc GT evaluation exited {code}; existing mapping/localization artifacts were preserved")
    return {"status": "completed", "run_root": str(run_root),
            "gt_accuracy": read_json(run_root / "absolute_pose_evaluation_v1/status.json", {"status": "not_run"}),
            "note": "existing map and localization outputs reused; only GT evaluation ran"}


POSE_METHODS = {
    "WP1_RGB": "rgb",
    "WP2_count": "count",
    "WP2_time_surface": "time_surface",
    "WP2_E2VID": "e2vid",
}
POSE_SUMMARY_FIELDS = (
    "sequence", "representation", "method", "evaluation_status", "status_reason",
    "planned_queries", "valid_evaluated_queries", "rejected_queries", "poses_returned",
    "successes_0p10m_5deg", "recall_0p10m_5deg",
    "median_position_error_m", "mean_position_error_m", "rmse_position_error_m", "p95_position_error_m",
    "median_position_error_cm", "mean_position_error_cm", "rmse_position_error_cm", "p95_position_error_cm",
    "median_rotation_error_deg", "mean_rotation_error_deg", "rmse_rotation_error_deg", "p95_rotation_error_deg",
    "sim3_scale", "valid_reference_poses_used_for_alignment",
)


def unified_pose_accuracy_rows(sequences: tuple[str, ...], results: dict) -> list[dict]:
    """Read per-method evaluation summaries and retain unavailable subjects."""
    output = []
    for sequence in sequences:
        result = results.get(sequence, {})
        run_root = Path(result["run_root"]) if result.get("run_root") else None
        eval_root = run_root / "absolute_pose_evaluation_v1" if run_root else None
        status_data = read_json(eval_root / "status.json", {}) if eval_root else {}
        result_status = result.get("status", "not_run")
        eval_status = status_data.get("status") or (
            "unavailable" if result_status == "completed" else result_status)
        reason = status_data.get("reason", result.get("reason", result.get("error", "")))
        summaries_path = eval_root / "method_summary.csv" if eval_root else None
        summary_by_method = {}
        if summaries_path and summaries_path.is_file():
            with summaries_path.open(newline="") as stream:
                summary_by_method = {row.get("method"): row for row in csv.DictReader(stream)}
        for method, representation in POSE_METHODS.items():
            method_summary = summary_by_method.get(method, {})
            method_status = method_summary.get("evaluation_status", eval_status)
            row = {field: "" for field in POSE_SUMMARY_FIELDS}
            row.update(sequence=sequence, representation=representation, method=method,
                       evaluation_status=method_status, status_reason=reason)
            for field in POSE_SUMMARY_FIELDS:
                if field in method_summary:
                    row[field] = method_summary[field]
            row["sequence"], row["representation"], row["method"] = sequence, representation, method
            row["evaluation_status"] = method_summary.get("evaluation_status", eval_status)
            row["status_reason"] = reason
            if not method_summary:
                row["rejected_queries"] = status_data.get("rejected_queries", "")
                row["planned_queries"] = status_data.get("planned_queries", "")
            output.append(row)
    return output


def write_unified_pose_accuracy(args, results: dict) -> tuple[Path, Path]:
    out_dir = args.suite_root / "orchestrator/hybrid_dataset_suite"
    csv_path, json_path = out_dir / "pose_accuracy_all_sequences.csv", out_dir / "pose_accuracy_all_sequences.json"
    rows = unified_pose_accuracy_rows(tuple(SEQUENCES), results)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=POSE_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "schema_version": 1,
        "released_ground_truth_frame_assumption": "rgb_cam0",
        "comparison_camera_frame": "event_cam1",
        "ground_truth_transformation": "T_W_E = T_W_R @ inverse(T_E_R)",
        "subjects": [],
        "pose_accuracy": rows,
    }
    for sequence in SEQUENCES:
        result = results.get(sequence, {})
        status_data = (read_json(Path(result["run_root"]) / "absolute_pose_evaluation_v1/status.json", {})
                       if result.get("run_root") else {})
        payload["subjects"].append({
            "sequence": sequence,
            "status": status_data.get("status", result.get("status", "not_run")),
            "planned_queries": status_data.get("planned_queries", ""),
            "rejected_queries": status_data.get("rejected_queries", ""),
            "reason": status_data.get("reason", result.get("reason", result.get("error", ""))),
        })
    atomic_json(json_path, payload)
    return csv_path, json_path


def run_suite(args) -> int:
    runs_root = args.suite_root / "runs"
    manifest = build_manifest(args.dataset_root, args.archive_dir, tuple(args.sequences),
                              runs_root=runs_root, hybrid_only=args.hybrid_only)
    atomic_json(args.manifest, manifest)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(manifest_markdown(manifest))
    print(manifest_markdown(manifest), flush=True)
    if args.hybrid_only:
        # Persist a 16-subject not-run summary before preflight so every exit
        # path still records the complete requested cohort.
        write_unified_pose_accuracy(args, {})
    if args.dry_run:
        preflight = startup_preflight(args.dataset_root, args.min_free_gib,
                                      args.gpu_index, args.min_gpu_free_mib)
        print(json.dumps({"dry_run": True, "preflight": preflight}, indent=2), flush=True)
        print("\nPlanned sequence actions:", flush=True)
        for item in manifest["sequences"]:
            print(f"{item['sequence']}: {json.dumps(item['planned_action'], sort_keys=True)}", flush=True)
        print("No experiment stage or dataset extraction was started.", flush=True)
        return 0
    preflight = startup_preflight(args.dataset_root, args.min_free_gib,
                                  args.gpu_index, args.min_gpu_free_mib)
    if preflight["errors"]:
        print(json.dumps(preflight, indent=2), file=sys.stderr)
        blocked_status = {"schema_version": 1, "state": "blocked_preflight",
            "updated_utc": utc(), "preflight": preflight, "results": {},
            "sequences": args.sequences}
        try:
            atomic_json(args.suite_root / "orchestrator/hybrid_dataset_suite/status.json", blocked_status)
        except OSError as exc:
            print(f"Could not persist blocked preflight status on DATA: {exc}", file=sys.stderr)
        return 2
    lock = lock_suite(args.suite_root / "orchestrator/hybrid_dataset_suite/suite.lock")
    master = args.suite_root / "orchestrator/hybrid_dataset_suite/master.log"
    status_path = args.suite_root / "orchestrator/hybrid_dataset_suite/status.json"
    old = {} if args.hybrid_only else read_json(status_path, {})
    results = {} if args.hybrid_only else old.get("results", {})
    status = {"schema_version": 1, "state": "running", "started_utc": utc(),
              "updated_utc": utc(), "preflight": preflight, "results": results,
              "sequences": args.sequences}
    atomic_json(status_path, status)
    log(f"suite starting; {len(args.sequences)} requested sequence(s)", master)
    failures = any(r.get("status") in ("failed", "blocked") for r in results.values())
    try:
        for index, sequence in enumerate(args.sequences, 1):
            start = time.monotonic()
            if args.hybrid_only:
                plan = classify_sequence(sequence, args.dataset_root, runs_root,
                                         args.archive_dir, hybrid_only=True)
            else:
                plan = classify_sequence(sequence, args.dataset_root, runs_root, args.archive_dir)
            if args.hybrid_only and plan["classification"] != "already_completed_and_valid":
                if plan["extraction_present"] and plan["calibration_present"]:
                    plan.update(classification="ready_for_hybrid_evaluation",
                                reason="hybrid-only; exhaustive baseline not required")
                else:
                    plan.update(classification="blocked_by_technical_issue",
                                reason="requires extracted sequence and official calibration")
            if not args.hybrid_only and plan["classification"] == "already_completed_and_valid":
                completed_root = Path(plan["hybrid"]["path"])
                gt_status = read_json(completed_root / "absolute_pose_evaluation_v1/status.json", {})
                if not gt_status:
                    try:
                        result = attempt_sequence(lambda: evaluate_completed_run(
                            sequence, completed_root, args, master, status, status_path))
                    except Exception as exc:
                        failures = True
                        result = {"status": "failed", "reason": f"GT evaluation: {type(exc).__name__}: {exc}",
                                  "run_root": str(completed_root), "non_gt_stages_preserved": True,
                                  "finished_utc": utc()}
                else:
                    result = {"status": "skipped", "reason": "validated hybrid artifacts and GT status already complete",
                              "run_root": str(completed_root), "gt_accuracy": gt_status, "finished_utc": utc()}
            elif plan["classification"] in ("blocked_by_technical_issue", "not_suitable_for_automatic_processing"):
                failures = True
                result = {"status": "blocked", "reason": plan.get("reason"), "finished_utc": utc()}
            elif min(shutil.disk_usage(args.dataset_root).free,
                     shutil.disk_usage(args.suite_root if args.suite_root.exists() else args.suite_root.parent).free) < args.min_free_gib * 1024**3:
                failures = True
                result = {"status": "blocked", "reason": "DATA free space fell below the configured reserve",
                          "finished_utc": utc()}
            else:
                log(f"progress {index}/{len(args.sequences)} {sequence}: starting ({plan['classification']})", master)
                try:
                    result = attempt_sequence(lambda: run_sequence(sequence, plan, args, master, status, status_path))
                    if result.get("status") in ("failed", "blocked"):
                        failures = True
                        seqlog = args.suite_root / "orchestrator/hybrid_dataset_suite/logs" / sequence / "suite_failure.log"
                        seqlog.parent.mkdir(parents=True, exist_ok=True)
                        with seqlog.open("a") as stream:
                            stream.write(f"[{utc()}] {result['error']}\n{result['traceback']}\n")
                        log(f"{sequence}: {result['status'].upper()}: {result['error']}", master)
                except KeyboardInterrupt:
                    status.update(state="interrupted", updated_utc=utc())
                    atomic_json(status_path, status)
                    raise
            result.update(sequence=sequence, elapsed_seconds=round(time.monotonic() - start, 1))
            results[sequence] = result
            if args.hybrid_only:
                write_unified_pose_accuracy(args, results)
            status.update(results=results, updated_utc=utc())
            atomic_json(status_path, status)
        failures = any(r.get("status") in ("failed", "blocked") for r in results.values())
        categories = {key: [s for s, r in results.items() if r.get("status") == key]
                      for key in ("completed", "skipped", "failed", "blocked")}
        if args.hybrid_only:
            write_unified_pose_accuracy(args, results)
        status.update(state="failed" if failures else "completed", categories=categories,
                      finished_utc=utc(), updated_utc=utc())
        atomic_json(status_path, status)
        log(f"suite finished: " + ", ".join(f"{k}={len(v)}" for k, v in categories.items()), master)
        return 1 if failures else 0
    except KeyboardInterrupt:
        status.update(state="interrupted", updated_utc=utc())
        atomic_json(status_path, status)
        log("suite interrupted; validated stage manifests and query markers are preserved for restart", master)
        return 130
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--archive-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--suite-root", type=Path,
                        help="separate output/status root; required for --hybrid-only")
    parser.add_argument("--hybrid-only", action="store_true",
                        help="run fresh baseline-free hybrid mapping for any official sequence 00–15")
    parser.add_argument("--sequence", choices=SEQUENCES, action="append")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=DEFAULT_RESERVE_GIB)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--min-gpu-free-mib", type=int, default=DEFAULT_MIN_GPU_FREE_MIB,
                        help="minimum free VRAM before each GPU stage (default: 2048 MiB)")
    args = parser.parse_args(argv)
    args.dataset_root = args.dataset_root.resolve()
    args.archive_dir = args.archive_dir.resolve()
    if args.hybrid_only and args.suite_root is None:
        parser.error("--hybrid-only requires a fresh --suite-root to isolate outputs and status")
    args.suite_root = (args.suite_root or args.dataset_root).resolve()
    args.manifest = (args.manifest or args.suite_root / "orchestrator/hybrid_dataset_suite/manifest.json").resolve()
    args.summary = (args.summary or args.suite_root / "orchestrator/hybrid_dataset_suite/summary.md").resolve()
    args.sequences = args.sequence or list(SEQUENCES if args.hybrid_only else VALIDATION_SEQUENCES)
    outside = sorted(set(args.sequences) - set(SEQUENCES if args.hybrid_only else VALIDATION_SEQUENCES))
    if outside:
        parser.error(("--hybrid-only accepts official sequences 00–15" if args.hybrid_only else
                      "the baseline-aware validation mode accepts only sequences 00–04") +
                     f"; outside cohort: {outside}")
    if args.hybrid_only:
        if args.suite_root.exists():
            parser.error("--hybrid-only requires a suite root that does not already exist; existing experiment data is preserved")
        for path in (args.manifest, args.summary):
            if args.suite_root not in path.parents:
                parser.error("hybrid-only manifest and summary paths must be inside the fresh --suite-root")
    if args.min_free_gib < 0 or args.min_gpu_free_mib < 0:
        parser.error("resource thresholds must be nonnegative")
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, interrupt)
    return args


def main() -> int:
    args = parse_args()
    return run_suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
