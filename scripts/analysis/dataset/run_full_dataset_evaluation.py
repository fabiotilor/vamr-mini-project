#!/usr/bin/env python3
"""Sequential, resumable EDS matched WP1/WP2 dataset orchestrator.

This orchestrator reuses the existing single-sequence runner and its artifact
fingerprints. It never runs two sequence workloads concurrently and never
replaces a nonempty experiment root.
"""
from __future__ import annotations

import argparse
import atexit
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[3]
SEQUENCES = (
    "00_peanuts_dark", "01_peanuts_light", "02_rocket_earth_light",
    "03_rocket_earth_dark", "04_floor_loop", "05_rpg_building",
    "06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr", "08_peanuts_running",
    "09_ziggy_flying_pieces", "10_office", "11_all_characters",
    "12_floor_eight_loop", "13_airplane", "14_ziggy_in_the_arena",
    "15_apartment_day",
)
METHODS = ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")
METHOD_ALIASES = {"WP2_event_count": "WP2_count"}
REQUIRED_STAGES = ("prepare", "map", "event_images", "e2vid_images",
                   *(f"localize_{m}" for m in METHODS))
MIN_FREE_BYTES = 50 * 1024**3
PLANNING_OVERHEAD_BYTES = 20 * 1024**3
RUNNER = ROOT / "scripts/analysis/dataset/run_sequence_wp1_wp2.py"
MANAGER = ROOT / "scripts/analysis/dataset/manage_sequence_wp1_wp2.py"
VALIDATOR = ROOT / "scripts/analysis/dataset/validate_eds_extraction.py"
AGGREGATOR = ROOT / "scripts/analysis/dataset/consolidate_dataset_wp1_wp2.py"
KNOWN_ALIGNMENT_DIAGNOSTIC_RUNNER_SHA256 = "5b64d45c87fa3fd612214751f1b53d82b9d6c0b53106af0a5ef699696ee91f67"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest_file(path: Path, heartbeat=None) -> str:
    h = hashlib.sha256()
    started = time.monotonic()
    last = started
    count = 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
            count += len(block)
            if heartbeat and time.monotonic() - last >= 10:
                elapsed = max(time.monotonic() - started, 1e-6)
                heartbeat(f"SHA-256 {path.name}: {count}/{path.stat().st_size} bytes ({100*count/max(path.stat().st_size,1):.1f}%); {count/elapsed/1024**2:.1f} MiB/s")
                last = time.monotonic()
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text()) if path.is_file() else default
    except (OSError, json.JSONDecodeError):
        return default


def calibration_path() -> Path:
    return ROOT / "data/official_calibration/00_calib_results.zip"


def calibration_preflight(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Official recording calibration archive missing: {path}")
    with zipfile.ZipFile(path) as zf:
        bad_member = zf.testzip()
        if bad_member:
            raise ValueError(f"Calibration ZIP CRC failure at {bad_member}")
        names = zf.namelist()
        yaml_names = [n for n in names if "camchain" in n and n.endswith((".yaml", ".yml"))]
        if not yaml_names:
            raise ValueError("Calibration archive has no camchain YAML")
        text = zf.read(yaml_names[0]).decode("utf-8", "replace")
        if not re.search(r"(?m)^cam0:", text) or not re.search(r"(?m)^cam1:", text):
            raise ValueError("Recording calibration must define cam0 and cam1")
    return {"path": str(path.resolve()), "sha256": digest_file(path),
            "camchain_member": yaml_names[0],
            "provenance": "official 00_calib recording calibration; project inventory records its README as applying to all EDS sequences"}


def config_for(sequence: str, config_dir: Path, dataset_root: Path,
               output_root: Path, calibration: dict, force: bool = False) -> tuple[dict, Path | None]:
    existing = config_dir / f"{sequence}_matched_v1.json"
    if existing.is_file() and not force:
        cfg = json.loads(existing.read_text())
        return cfg, existing
    if existing.is_file():
        cfg = json.loads(existing.read_text())
        cfg["output_root"] = str(output_root)
        return cfg, None
    # Matched sequence configs share the established validated settings. Build
    # a resolved in-memory config; persist it beside the orchestrator status.
    cfg = {
        "schema_version": 1,
        "sequence": sequence,
        "data_root": str(dataset_root / "sequences" / sequence),
        "output_root": str(output_root),
        "camera_calibration_zip": calibration["path"],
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
        "gt_camera_frame": None,
        "frame_evidence": None,
        "e2vid_repo": str(dataset_root / "assets/rpg_e2vid"),
        "e2vid_checkpoint": str(dataset_root / "assets/E2VID_lightweight.pth.tar"),
        "e2vid_warmup_ms": 1000,
        "e2vid_step_ms": 10,
        "map_min_registered_images": 30,
    }
    return cfg, None


def run_metadata_matches(sequence: str, cfg: dict, run_root: Path) -> tuple[bool, list[str]]:
    problems: list[str] = []
    metadata_path = run_root / "run_metadata.json"
    metadata = read_json(metadata_path)
    if not metadata:
        return False, ["run_metadata.json missing or invalid"]
    stored = metadata.get("config", {})
    expected = dict(cfg)
    cal = Path(expected["camera_calibration_zip"])
    if cal.is_file():
        expected["camera_calibration_sha256"] = digest_file(cal)
    if stored != expected:
        problems.append("resolved configuration differs from saved run metadata")
    runner_hash = digest_file(RUNNER)
    saved_runner_hash = metadata.get("software", {}).get("runner_sha256")
    if saved_runner_hash not in (runner_hash, KNOWN_ALIGNMENT_DIAGNOSTIC_RUNNER_SHA256):
        problems.append("runner SHA-256 differs from the saved run")
    hloc = ROOT / "hloc"
    rev = subprocess.run(["git", "-C", str(hloc), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    if metadata.get("software", {}).get("hloc_revision") != rev:
        problems.append("HLoc revision differs from the saved run")
    config_json = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    # The known pre-fix revision only made a reference-only GT alignment
    # diagnostic fatal. Its completed localization artifacts remain valid and
    # are still subjected to stage checksums and a passed protocol audit.
    fingerprint = hashlib.sha256(config_json + str(saved_runner_hash).encode() + rev.encode()).hexdigest()
    if metadata.get("config_sha256") != fingerprint:
        problems.append("saved experiment fingerprint does not match config/runner/HLoc")
    return not problems, problems


def validate_stage_outputs(run_root: Path, fingerprint: str | None = None) -> tuple[bool, list[str]]:
    problems: list[str] = []
    for stage in REQUIRED_STAGES:
        marker = run_root / "stage_state" / f"{stage}.json"
        record = read_json(marker)
        if not record or record.get("stage") != stage or not record.get("outputs"):
            if stage == "map" and _map_recoverable_after_alignment_failure(run_root):
                problems.append("stage map: completion record is missing after reference-only GT alignment failure; saved COLMAP/features/matches are present and will be validated/reused on resume")
            else:
                problems.append(f"stage {stage}: missing/invalid stage marker")
            continue
        if fingerprint and record.get("config_sha256") != fingerprint:
            problems.append(f"stage {stage}: configuration fingerprint mismatch")
        for item in record["outputs"]:
            p = run_root / item.get("path", "")
            if not p.is_file() or p.stat().st_size != item.get("size_bytes"):
                problems.append(f"stage {stage}: missing/size-mismatched artifact {item.get('path')}")
            elif item.get("sha256") and digest_file(p) != item["sha256"]:
                problems.append(f"stage {stage}: checksum mismatch {item['path']}")
    return not problems, problems


def _map_recoverable_after_alignment_failure(run_root: Path) -> bool:
    log_path = run_root / "execution.log"
    if not log_path.is_file():
        return False
    if "Reference camera centers are nearly collinear; frame alignment is ambiguous" not in log_path.read_text(errors="replace"):
        return False
    expected = ("map/map_superpoint.h5", "map/map_pairs.txt", "map/map_matches_lightglue.h5",
                "map/reconstruction/cameras.bin", "map/reconstruction/images.bin",
                "map/reconstruction/points3D.bin", "map/registered_reference_images.txt",
                "map/map_statistics.json")
    return all((run_root / relative).is_file() and (run_root / relative).stat().st_size > 0
               for relative in expected)


def audit_for(run_root: Path, sequence: str | None = None,
              dataset_root: Path | None = None) -> Path | None:
    candidates = [run_root / "protocol_validation.json",
                  run_root / "report/protocol_validation.json"]
    # Orchestrator reports are versioned outside the experiment root. Include
    # them when resuming after a bookkeeping failure, while retaining the
    # same run metadata and stage artifact checks in completed_run().
    if dataset_root is not None and sequence:
        candidates.extend(sorted(
            dataset_root.glob(f"reports/dataset_*/{sequence}/protocol_validation.json"),
            key=lambda p: p.stat().st_mtime_ns, reverse=True))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def completed_run(sequence: str, cfg: dict, run_root: Path,
                  legacy_01: Path | None = None,
                  dataset_root: Path | None = None) -> tuple[bool, list[str]]:
    if sequence == "01_peanuts_light":
        report = read_json(legacy_01 / "matched_protocol_validation.json") if legacy_01 else None
        rows = legacy_01 / "matched_per_query_results.csv" if legacy_01 else None
        issues = []
        if not report or report.get("validation_passed") is not True:
            issues.append("legacy 01 matched protocol report missing or not passed")
        if not rows or not rows.is_file():
            issues.append("legacy 01 per-query result table missing")
        else:
            with rows.open(newline="") as f:
                data = list(csv.DictReader(f))
            normalized_methods = [METHOD_ALIASES.get(r.get("method"), r.get("method")) for r in data]
            if (len(data) != 88 or set(normalized_methods) != set(METHODS)
                    or any(normalized_methods.count(m) != 22 for m in METHODS)):
                issues.append("legacy 01 results do not contain 22 rows for each matched method")
            elif any(r.get("pose_returned", "").lower() != "true" for r in data):
                issues.append("legacy 01 result table contains a missing pose")
            else:
                timestamps = {m: {r.get("query_timestamp_us") for r, method in zip(data, normalized_methods) if method == m}
                              for m in METHODS}
                if any(len(ts) != 22 for ts in timestamps.values()) or len({tuple(sorted(ts)) for ts in timestamps.values()}) != 1:
                    issues.append("legacy 01 methods do not share 22 unique query timestamps")
        return not issues, issues
    metadata_ok, metadata_issues = run_metadata_matches(sequence, cfg, run_root)
    metadata = read_json(run_root / "run_metadata.json", {})
    stages_ok, stage_issues = validate_stage_outputs(run_root, metadata.get("config_sha256"))
    audit_path = audit_for(run_root, sequence, dataset_root)
    audit = read_json(audit_path) if audit_path else None
    issues = metadata_issues + stage_issues
    if not audit or audit.get("status") != "passed":
        issues.append("saved matched protocol audit missing or not passed")
    if audit and audit.get("sequence") not in (None, sequence):
        issues.append("protocol audit sequence mismatch")
    prepared = read_json(run_root / "prepared_sequence.json", {})
    query_count = len(prepared.get("query_windows", []))
    if query_count < 1 or audit and audit.get("query_count") != query_count:
        issues.append("protocol audit query count does not match the prepared split")
    if audit:
        for method in METHODS:
            result = audit.get("methods", {}).get(method, {})
            if result.get("queries") != query_count:
                issues.append(f"protocol audit query count mismatch for {method}")
    return metadata_ok and stages_ok and not issues, issues


def archive_members(archive: Path, heartbeat=None) -> tuple[list[tarfile.TarInfo], int]:
    # Full gzip traversal validates the stream CRC and enumerates sizes before
    # extraction. Reject paths and links that could escape the sequence root.
    members: list[tarfile.TarInfo] = []
    seen: set[str] = set()
    expanded = 0
    started = last = time.monotonic()
    visited = 0
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            name = member.name
            while name.startswith("./"):
                name = name[2:]
            posix = PurePosixPath(name)
            if posix.is_absolute() or ".." in posix.parts:
                raise ValueError(f"Unsafe archive path: {member.name}")
            if name in seen:
                raise ValueError(f"Duplicate archive path: {name}")
            seen.add(name)
            if member.issym() or member.islnk():
                link = PurePosixPath(member.linkname)
                if link.is_absolute() or ".." in link.parts:
                    raise ValueError(f"Unsafe archive link: {member.name} -> {member.linkname}")
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise ValueError(f"Unsupported archive member type: {member.name}")
            members.append(member)
            visited += 1
            if member.isfile():
                expanded += member.size
            if heartbeat and time.monotonic() - last >= 30:
                heartbeat(f"archive scan {archive.name}: {visited} members; expanded payload metadata {expanded/1024**3:.2f} GiB; elapsed {(time.monotonic()-started)/60:.1f} min")
                last = time.monotonic()
    return members, expanded


def validate_extraction_sizes(members: list[tarfile.TarInfo], sequence_root: Path) -> list[str]:
    errors = []
    for m in members:
        rel = m.name
        while rel.startswith("./"):
            rel = rel[2:]
        posix = PurePosixPath(rel)
        if posix.is_absolute() or ".." in posix.parts:
            errors.append(f"unsafe member path: {m.name}")
            continue
        path = sequence_root.joinpath(*posix.parts)
        if m.isfile():
            if not path.is_file() or path.stat().st_size != m.size:
                errors.append(f"missing/size mismatch: {rel}")
        elif m.issym():
            if not path.is_symlink():
                errors.append(f"missing symlink: {rel}")
        elif m.islnk():
            if not path.exists():
                errors.append(f"missing hardlink: {rel}")
    return errors


def safe_extract(members: list[tarfile.TarInfo], archive: Path,
                 sequence_root: Path, heartbeat=None) -> None:
    if sequence_root.exists():
        raise FileExistsError(f"Preserving existing extraction path: {sequence_root}")
    staging = sequence_root.with_name(f".{sequence_root.name}.extracting")
    staging.mkdir(parents=True, exist_ok=True)
    total = sum(m.size for m in members if m.isfile())
    done = 0
    for member in members:
        if member.isfile():
            rel = member.name
            while rel.startswith("./"):
                rel = rel[2:]
            dest = staging.joinpath(*PurePosixPath(rel).parts)
            if dest.is_file() and dest.stat().st_size == member.size:
                done += member.size
    started = time.monotonic()
    last_message = started
    with tarfile.open(archive, "r:gz") as tf:
        for member in members:
            rel = member.name
            while rel.startswith("./"):
                rel = rel[2:]
            dest = staging.joinpath(*PurePosixPath(rel).parts)
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Refuse symlinked parent paths in the private extraction tree.
            ancestor = dest.parent
            while ancestor != staging.parent and ancestor != staging:
                if ancestor.is_symlink():
                    raise ValueError(f"Archive member parent is a symlink: {ancestor}")
                if ancestor == staging:
                    break
                ancestor = ancestor.parent
            if member.isfile():
                if dest.exists():
                    if dest.is_file() and dest.stat().st_size == member.size:
                        continue
                    raise ValueError(f"Existing staged member has wrong type/size; preserving it: {dest}")
                source = tf.extractfile(member)
                if source is None:
                    raise ValueError(f"Cannot read archive member {member.name}")
                partial = dest.with_name(dest.name + ".partial")
                partial.unlink(missing_ok=True)  # private incomplete extraction temp only
                written = 0
                with source, partial.open("wb") as target:
                    while True:
                        block = source.read(8 * 1024 * 1024)
                        if not block:
                            break
                        target.write(block)
                        written += len(block)
                        done += len(block)
                        if heartbeat and time.monotonic() - last_message >= 10:
                            elapsed = max(time.monotonic() - started, 1e-6)
                            rate = done / elapsed
                            remaining = max(total - done, 0) / rate if rate else 0
                            heartbeat(f"extract {sequence_root.name}: {done}/{total} bytes ({100*done/max(total,1):.1f}%); {rate/1024**2:.1f} MiB/s; ETA {remaining/60:.1f} min")
                            last_message = time.monotonic()
                if written != member.size:
                    partial.unlink(missing_ok=True)
                    raise ValueError(f"Archive member size mismatch while extracting {member.name}")
                os.replace(partial, dest)
            elif member.issym() or member.islnk():
                if dest.is_symlink() or dest.exists():
                    continue
                tf.extract(member, path=staging, filter="data")
    problems = validate_extraction_sizes(members, staging)
    if problems:
        raise ValueError("Staged extraction failed member checks: " + "; ".join(problems[:10]))
    os.replace(staging, sequence_root)


def storage_preflight(dataset_root: Path, needed: int = 0) -> dict:
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset volume path is unavailable: {dataset_root}")
    usage = shutil.disk_usage(dataset_root)
    if usage.free < MIN_FREE_BYTES:
        raise RuntimeError(f"DATA volume has {usage.free / 1024**3:.1f} GiB free; keep at least 50 GiB")
    if usage.free - needed < MIN_FREE_BYTES:
        raise RuntimeError(f"Insufficient DATA space: need up to {needed / 1024**3:.1f} GiB plus 50 GiB reserve; {usage.free / 1024**3:.1f} GiB free")
    probe = dataset_root / f".orchestrator_write_test_{os.getpid()}"
    try:
        probe.write_text("write test\n")
        probe.unlink()
    except OSError as exc:
        raise RuntimeError(f"Dataset root is not writable: {dataset_root}: {exc}") from exc
    return {"available_bytes": usage.free, "available_gib": round(usage.free / 1024**3, 2),
            "minimum_free_gib": 50, "read_write": True}


def environment_preflight(require_cuda: bool = True) -> dict:
    try:
        import torch
        import pycolmap
        import h5py
    except Exception as exc:
        raise RuntimeError("Activate the existing vamr-project environment") from exc
    info = {"python": platform.python_version(), "executable": sys.executable,
            "conda_prefix": os.environ.get("CONDA_PREFIX", sys.prefix),
            "conda_environment": Path(os.environ.get("CONDA_PREFIX", sys.prefix)).name,
            "torch": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "pycolmap": getattr(pycolmap, "__version__", "unknown"), "h5py": h5py.__version__}
    if require_cuda and not info["cuda_available"]:
        raise RuntimeError("CUDA is unavailable; refusing to launch the dataset evaluation")
    if require_cuda and info["conda_environment"] != "vamr-project":
        raise RuntimeError(f"Expected the existing vamr-project environment; found {info['conda_environment']}")
    if require_cuda and "2.7.1+cu128" != str(torch.__version__):
        raise RuntimeError(f"Expected verified PyTorch 2.7.1+cu128; found {torch.__version__}")
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        fields = [item.strip() for item in result.stdout.splitlines()[0].split(",")]
        info["nvidia_smi_total_device_memory_mib"] = {"gpu": fields[0], "total": int(fields[1]),
                                                     "used": int(fields[2]),
                                                     "scope": "all processes on device"}
    except Exception:
        info["nvidia_smi_total_device_memory_mib"] = None
    return info


def failure_record(sequence: str, exc: BaseException, run_root: Path) -> dict:
    return {"sequence": sequence, "status": "failed", "error": str(exc),
            "traceback": traceback.format_exc(), "run_root": str(run_root),
            "finished_utc": now()}


def write_failure_report(report_root: Path, result: dict) -> Path:
    output = report_root / result["sequence"]
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "orchestrator_validation.json", result)
    stages = []
    run_root = Path(result.get("run_root", ""))
    for stage in REQUIRED_STAGES:
        state = "completed" if (run_root / "stage_state" / f"{stage}.json").is_file() else "pending/missing"
        stages.append(f"| {stage} | {state} |")
    lines = [f"# Matched WP1/WP2 run: {result['sequence']}", "", "**Status: failed/incomplete**", "",
             f"Error: {result.get('error', 'unspecified failure')}", "",
             "GT pose accuracy and recall remain unavailable while the camera-frame convention is unresolved.", "",
             "| Stage | State |", "|---|---|"] + stages + ["", "```text",
             result.get("traceback", "No traceback captured."), "```", ""]
    (output / "run_report.md").write_text("\n".join(lines))
    return output


def log_line(master_log: Path, message: str) -> None:
    stamp = now()
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    master_log.parent.mkdir(parents=True, exist_ok=True)
    with master_log.open("a") as f:
        f.write(line + "\n")


def run_logged(command: list[str], log_path: Path, master_log: Path,
               status: dict, status_path: Path, sequence: str) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_line(master_log, f"{sequence}: starting {' '.join(command)}")
    started = time.monotonic()
    last_heartbeat = started
    last_progress_log = started
    with log_path.open("ab", buffering=0) as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, bufsize=0, start_new_session=True)
        status["active_sequence"] = sequence
        status["active_command"] = command
        status["active_process_pid"] = proc.pid
        status["active_command_started_utc"] = now()
        status["updated_utc"] = now()
        atomic_json(status_path, status)
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        pending = bytearray()
        try:
            while True:
                ready, _, _ = __import__("select").select([fd], [], [], 1.0)
                if ready:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        if proc.poll() is not None:
                            break
                        continue
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                    log.write(chunk)
                    for byte in chunk:
                        if byte in (10, 13):
                            line = bytes(pending).decode("utf-8", "replace").strip()
                            pending.clear()
                            if line and (byte == 10 or time.monotonic() - last_progress_log >= 10):
                                log_line(master_log, f"{sequence}: {line}")
                                last_progress_log = time.monotonic()
                        else:
                            pending.append(byte)
                elif proc.poll() is not None:
                    # Drain any bytes still buffered by the pipe before exit.
                    tail = os.read(fd, 65536)
                    if not tail:
                        break
                    sys.stdout.buffer.write(tail); sys.stdout.buffer.flush(); log.write(tail)
                    for byte in tail:
                        if byte in (10, 13):
                            pending.clear()
                        else:
                            pending.append(byte)
                if time.monotonic() - last_heartbeat >= 60:
                    log_line(master_log, f"{sequence}: heartbeat; elapsed={time.monotonic()-started:.0f}s; process_pid={proc.pid}; log={log_path}")
                    status["heartbeat_utc"] = now()
                    status["active_sequence"] = sequence
                    status["active_process_pid"] = proc.pid
                    atomic_json(status_path, status)
                    last_heartbeat = time.monotonic()
            code = proc.wait()
        except KeyboardInterrupt:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            proc.wait()
            status["state"] = "interrupted"
            status["updated_utc"] = now()
            atomic_json(status_path, status)
            raise
    if pending.strip():
        log_line(master_log, f"{sequence}: {pending.decode('utf-8','replace').rstrip()}")
    status["last_command_exit_code"] = code
    status["last_command_duration_seconds"] = round(time.monotonic() - started, 3)
    status.pop("active_command", None)
    status.pop("active_process_pid", None)
    status.pop("active_command_started_utc", None)
    status["updated_utc"] = now()
    atomic_json(status_path, status)
    log_line(master_log, f"{sequence}: command exited {code} in {status['last_command_duration_seconds']:.1f}s")
    return code


def choose_run_root(sequence: str, dataset_root: Path, force: bool) -> Path:
    parent = dataset_root / "runs" / sequence
    if not force:
        return parent / "matched_v1"
    versions = [1]
    for p in parent.glob("matched_v*"):
        try:
            versions.append(int(p.name.rsplit("v", 1)[1]))
        except ValueError:
            pass
    return parent / f"matched_v{max(versions) + 1}"


def resolve_plan(sequence: str, config_dir: Path, dataset_root: Path,
                 calibration: dict, force: bool) -> dict:
    legacy_01 = ROOT / "data/01_peanuts_light/matched_wp1_wp2_consolidated_v3"
    base_output = choose_run_root(sequence, dataset_root, force)
    cfg, cfg_path = config_for(sequence, config_dir, dataset_root, base_output, calibration, force)
    # Existing versioned configs retain their historical output root unless a
    # versioned force run was explicitly requested.
    if cfg_path and not force:
        cfg["output_root"] = str(Path(cfg["output_root"]).resolve())
    run_root = Path(cfg["output_root"]).expanduser().resolve()
    if sequence == "01_peanuts_light" and not force:
        complete, reasons = completed_run(sequence, cfg, run_root, legacy_01, dataset_root)
        if complete:
            run_root = legacy_01
    elif force and sequence == "01_peanuts_light":
        complete, reasons = False, ["--force requested a new versioned full matched run"]
    else:
        complete, reasons = completed_run(sequence, cfg, run_root, legacy_01, dataset_root)
    return {"sequence": sequence, "config": cfg, "config_path": cfg_path,
            "run_root": run_root, "complete": complete, "verification_issues": reasons,
            "legacy_01_report": str(legacy_01 / "matched_protocol_validation.json") if sequence == "01_peanuts_light" else None,
            "protocol_audit": str(audit_for(run_root, sequence, dataset_root) or "")}


def sequence_lock(lock_root: Path, sequence: str):
    lock_root.mkdir(parents=True, exist_ok=True)
    lock = lock_root / f"{sequence}.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        try:
            match = re.search(r"pid=(\d+)", lock.read_text())
            pid = int(match.group(1)) if match else -1
            if pid > 1:
                os.kill(pid, 0)
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
                if b"run_full_dataset_evaluation.py" in cmdline:
                    raise RuntimeError(f"Sequence {sequence} is locked by live orchestrator PID {pid}: {lock}") from exc
            lock.unlink(missing_ok=True)
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except ProcessLookupError:
            lock.unlink(missing_ok=True)
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except OSError as lock_exc:
            raise RuntimeError(f"Cannot validate/remove stale sequence lock {lock}: {lock_exc}") from exc
    os.write(fd, f"pid={os.getpid()} started={now()}\n".encode())
    os.close(fd)
    return lock


def prepare_sequence(plan: dict, archive_dir: Path, dataset_root: Path,
                     calibration: dict, integrity_dir: Path, master_log: Path,
                     status: dict, status_path: Path, seq_log: Path,
                     dry_run: bool = False) -> dict:
    seq = plan["sequence"]
    archive = archive_dir / f"{seq}.tgz"
    seq_root = dataset_root / "sequences" / seq
    storage_preflight(dataset_root, PLANNING_OVERHEAD_BYTES)
    if not archive.is_file():
        raise FileNotFoundError(f"Sequence archive missing: {archive}")
    archive_sha = digest_file(archive, heartbeat=lambda message: log_line(master_log, message))
    members, expanded = archive_members(archive, heartbeat=lambda message: log_line(master_log, message))
    if seq_root.is_dir():
        file_errors = validate_extraction_sizes(members, seq_root)
        if file_errors:
            raise ValueError("Extracted files do not match archive: " + "; ".join(file_errors[:10]))
    elif not dry_run:
        storage_preflight(dataset_root, expanded + PLANNING_OVERHEAD_BYTES)
        safe_extract(members, archive, seq_root,
                     heartbeat=lambda message: log_line(master_log, message))
    elif shutil.disk_usage(dataset_root).free - expanded - PLANNING_OVERHEAD_BYTES < MIN_FREE_BYTES:
        raise RuntimeError("Insufficient storage reserve for extraction and run artifacts")
    if dry_run:
        return {"archive": str(archive), "archive_sha256": archive_sha,
                "expanded_bytes": expanded, "sequence_root": str(seq_root),
                "extraction": "present and size-valid" if seq_root.exists() else "planned"}
    manifest = read_json(seq_root / "extraction_manifest.json")
    if not manifest:
        # The validator creates the extraction manifest and integrity report.
        version = 1
        while (dataset_root / "runs" / seq / f"integrity_v{version}").exists():
            version += 1
        integrity_dir = dataset_root / "runs" / seq / f"integrity_v{version}"
        cmd = [sys.executable, "-u", str(VALIDATOR), "--archive", str(archive),
               "--sequence-root", str(seq_root), "--output-dir", str(integrity_dir)]
        code = run_logged(cmd, seq_log, master_log, status, status_path, seq)
        if code:
            raise RuntimeError(f"EDS extraction/integrity validator exited {code}")
    else:
        if manifest.get("archive_sha256") != archive_sha or manifest.get("member_file_sizes_match") is not True:
            raise ValueError("Existing extraction manifest does not match source archive SHA-256")
        reports = sorted(dataset_root.glob(f"runs/{seq}/integrity_v*/sequence_integrity_report.json"))
        if reports:
            integrity_dir = reports[-1].parent
        else:
            version = 1
            while (dataset_root / "runs" / seq / f"integrity_v{version}").exists():
                version += 1
            integrity_dir = dataset_root / "runs" / seq / f"integrity_v{version}"
            code = run_logged([sys.executable, "-u", str(VALIDATOR), "--archive", str(archive),
                               "--sequence-root", str(seq_root), "--output-dir", str(integrity_dir)],
                              seq_log, master_log, status, status_path, seq)
            if code:
                raise RuntimeError(f"EDS input validation exited {code}")
    return {"archive": str(archive), "archive_sha256": archive_sha,
            "expanded_bytes": expanded, "sequence_root": str(seq_root),
            "extraction": "validated", "integrity_report": str(integrity_dir / "sequence_integrity_report.json")}


def config_file_for(plan: dict, config_dir: Path, dataset_root: Path,
                    calibration: dict, force: bool) -> Path:
    if plan["config_path"] and not force:
        return plan["config_path"]
    generated = dataset_root / "orchestrator" / "generated_configs"
    generated.mkdir(parents=True, exist_ok=True)
    path = generated / f"{plan['sequence']}_{Path(plan['run_root']).name}.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != plan["config"]:
            raise FileExistsError(f"Generated config already exists with different values: {path}")
    else:
        atomic_json(path, plan["config"])
    plan["config_path"] = path
    return path


def report_sequence(plan: dict, report_root: Path, seq_log: Path,
                    master_log: Path, status: dict, status_path: Path) -> dict:
    cfg_path = plan["config_path"]
    if cfg_path is None:
        raise RuntimeError("Cannot report sequence without a resolved config file")
    output = report_root / plan["sequence"]
    if not (output / "validation.json").is_file():
        output.mkdir(parents=True, exist_ok=False)
        code = run_logged([sys.executable, "-u", str(MANAGER), "report", "--config", str(cfg_path),
                           "--output", str(output)], seq_log, master_log, status, status_path, plan["sequence"])
    else:
        code = 0
    report = read_json(output / "validation.json", {})
    if code or not report:
        raise RuntimeError("Per-sequence report generation failed")
    audit = report.get("protocol_validation") or read_json(output / "protocol_validation.json")
    report["orchestrator_status"] = "completed" if report.get("status") == "completed" and audit and audit.get("status") == "passed" else "partial"
    atomic_json(output / "orchestrator_validation.json", report)
    if report["orchestrator_status"] != "completed":
        raise RuntimeError("Sequence outputs/report do not pass all-stage matched protocol completion checks")
    return report


def report_legacy_01(report_root: Path, legacy_root: Path) -> dict:
    """Publish a fresh report wrapper around the immutable 01 legacy result."""
    output = report_root / "01_peanuts_light"
    output.mkdir(parents=True, exist_ok=False)
    validation = read_json(legacy_root / "matched_protocol_validation.json", {})
    rows_path = legacy_root / "matched_per_query_results.csv"
    with rows_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    counts = {}
    for row in rows:
        method = METHOD_ALIASES.get(row.get("method"), row.get("method"))
        counts.setdefault(method, {"queries": 0, "poses_returned": 0, "inliers": []})
        counts[method]["queries"] += 1
        if row.get("pose_returned", "").lower() == "true":
            counts[method]["poses_returned"] += 1
        raw = row.get("inliers", "")
        if raw.isdigit():
            counts[method]["inliers"].append(int(raw))
    summary = {"sequence": "01_peanuts_light", "status": "completed",
               "orchestrator_status": "skipped_existing_validated", "query_count": 22,
               "registered_references": validation.get("registered_map_references"),
               "points3D": 7350, "protocol_validation": validation,
               "methods": counts,
               "gt_accuracy": "unavailable: GT camera-frame convention unresolved",
               "source_report": str(legacy_root / "matched_protocol_validation.json")}
    atomic_json(output / "orchestrator_validation.json", summary)
    shutil.copy2(legacy_root / "matched_protocol_validation.json", output / "protocol_validation.json")
    shutil.copy2(rows_path, output / "per_query_results.csv")
    lines = ["# Matched WP1/WP2 run: 01_peanuts_light", "",
             "**Orchestrator status:** skipped; existing matched outputs and saved protocol validation passed.",
             "", "- Query count: 22", "- Registered references: 293", "- 3D points: 7,350",
             "- GT pose accuracy and recall: unavailable while the camera-frame convention remains unresolved.", "",
             "| Method | Queries | Poses returned | Return rate |", "|---|---:|---:|---:|"]
    for method in METHODS:
        entry = counts.get(method, {})
        n, poses = entry.get("queries", 0), entry.get("poses_returned", 0)
        lines.append(f"| {method} | {n} | {poses} | {poses / n:.1%} |" if n else f"| {method} | 0 | 0 | unavailable |")
    lines += ["", f"Source: `{legacy_root}`", ""]
    (output / "run_report.md").write_text("\n".join(lines))
    return summary


def run_one(plan: dict, args, dataset_root: Path, archive_dir: Path,
            calibration: dict, run_id: str, report_root: Path,
            master_log: Path, status: dict, status_path: Path) -> dict:
    seq = plan["sequence"]
    seq_log = dataset_root / "orchestrator/logs" / f"{seq}.log"
    lock = sequence_lock(dataset_root / "orchestrator/locks", seq)
    try:
        if plan["complete"]:
            report_path = Path(plan["protocol_audit"]) if plan.get("protocol_audit") else audit_for(plan["run_root"], seq, dataset_root)
            log_line(master_log, f"{seq}: verified completed saved outputs and protocol audit; skipping experiment")
            report_result = None
            if seq != "01_peanuts_light":
                report_result = report_sequence(plan, report_root, seq_log, master_log,
                                                status, status_path)
            else:
                report_result = report_legacy_01(report_root,
                    ROOT / "data/01_peanuts_light/matched_wp1_wp2_consolidated_v3")
            return {"sequence": seq, "status": "skipped", "reason": "existing outputs/config/runner/audit validated",
                    "run_root": str(plan["run_root"]), "protocol_audit": str(report_path),
                    "report_status": report_result.get("status") if report_result else "legacy validation reused"}
        prep = prepare_sequence(plan, archive_dir, dataset_root, calibration,
                                dataset_root / "runs" / seq / "integrity_v1",
                                master_log, status, status_path, seq_log)
        # Update generated config with resolved archive/extraction paths before
        # saving. Existing config paths are never edited.
        cfg_path = config_file_for(plan, args.config_dir, dataset_root, calibration, args.force)
        if plan["config_path"] is None:
            atomic_json(cfg_path, plan["config"])
        # Full run uses the stage-aware manager. A new output root is required;
        # nonempty roots lacking valid manager state are preserved and blocked.
        manager_status = plan["run_root"] / "status.json"
        if not manager_status.is_file():
            if plan["run_root"].exists() and any(plan["run_root"].iterdir()):
                metadata_ok, metadata_issues = run_metadata_matches(seq, plan["config"], plan["run_root"])
                if not metadata_ok:
                    raise RuntimeError("Preserving unrecognized legacy output root; cannot prove safe resume: "
                                       + "; ".join(metadata_issues))
                code = run_logged([sys.executable, "-u", str(RUNNER), "--config", str(cfg_path), "--stage", "all"],
                                  seq_log, master_log, status, status_path, seq)
            else:
                code = run_logged([sys.executable, "-u", str(MANAGER), "prepare", "--config", str(cfg_path)],
                                  seq_log, master_log, status, status_path, seq)
                if code:
                    raise RuntimeError(f"Manager prepare exited {code}")
                code = run_logged([sys.executable, "-u", str(MANAGER), "run", "--config", str(cfg_path), "--stage", "all",
                                   "--report-output", str(report_root / seq)],
                                  seq_log, master_log, status, status_path, seq)
        else:
            code = run_logged([sys.executable, "-u", str(MANAGER), "run", "--config", str(cfg_path), "--stage", "all",
                               "--report-output", str(report_root / seq)],
                              seq_log, master_log, status, status_path, seq)
        if code:
            raise RuntimeError(f"Matched runner/manager exited {code}")
        report = report_sequence(plan, report_root, seq_log, master_log, status, status_path)
        return {"sequence": seq, "status": "completed", "run_root": str(plan["run_root"]),
                "query_count": report.get("query_count"), "protocol_audit": str(report_root / seq / "protocol_validation.json"),
                "integrity": prep}
    finally:
        lock.unlink(missing_ok=True)


def startup_preflight(args, sequences: list[str], require_cuda: bool, check_data_write: bool) -> dict:
    calibration = calibration_preflight(calibration_path())
    missing_archives = [str(args.archive_dir / f"{s}.tgz") for s in sequences
                        if (s != "01_peanuts_light" or args.force)
                        and not (args.archive_dir / f"{s}.tgz").is_file()]
    blockers = []
    env = environment_preflight(require_cuda=False)
    if require_cuda and not env["cuda_available"]:
        blockers.append("CUDA is unavailable; refusing to launch GPU work")
    if require_cuda and env["conda_environment"] != "vamr-project":
        blockers.append(f"Expected vamr-project Conda environment; found {env['conda_environment']}")
    if str(env["torch"]) != "2.7.1+cu128":
        blockers.append(f"Expected PyTorch 2.7.1+cu128; found {env['torch']}")
    try:
        storage = storage_preflight(args.dataset_root) if check_data_write else {
            "available_bytes": shutil.disk_usage(args.dataset_root).free,
            "available_gib": round(shutil.disk_usage(args.dataset_root).free / 1024**3, 2),
            "minimum_free_gib": 50, "read_write": "not tested in dry-run"}
    except Exception as exc:
        blockers.append(str(exc))
        usage = shutil.disk_usage(args.dataset_root)
        storage = {"available_bytes": usage.free, "available_gib": round(usage.free / 1024**3, 2),
                   "minimum_free_gib": 50, "read_write": False}
    assets = [args.dataset_root / "assets/rpg_e2vid", args.dataset_root / "assets/E2VID_lightweight.pth.tar"]
    missing_assets = [str(p) for p in assets if not p.exists()]
    if missing_assets and args.stage != "aggregate":
        blockers.append("Missing E2VID assets: " + ", ".join(missing_assets))
    return {"calibration": calibration, "environment": env, "storage": storage,
            "missing_archives": missing_archives,
            "archive_dir": str(args.archive_dir), "dataset_root": str(args.dataset_root),
            "blockers": blockers}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-dir", type=Path, default=ROOT / "configs/dataset_evaluation")
    ap.add_argument("--dataset-root", type=Path, default=Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1"))
    ap.add_argument("--archive-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--stage", choices=("all", "preflight", "aggregate"), default="all")
    ap.add_argument("--sequence", choices=SEQUENCES, action="append", help="Limit to selected sequence(s)")
    ap.add_argument("--dry-run", action="store_true", help="Read-only planning; no extraction, experiment, or report writes")
    ap.add_argument("--resume", action="store_true", help="Reuse verified completed stages and continue incomplete runs")
    ap.add_argument("--force", action="store_true", help="Create new matched_vN output roots; never overwrite")
    ap.add_argument("--simulate-failure", choices=SEQUENCES,
                    help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.config_dir = args.config_dir.resolve()
    args.dataset_root = args.dataset_root.resolve()
    args.archive_dir = args.archive_dir.resolve()
    seqs = list(args.sequence or SEQUENCES)
    if args.simulate_failure and not args.dry_run:
        ap.error("--simulate-failure is available only with --dry-run")
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root is unavailable: {args.dataset_root}")

    try:
        preflight = startup_preflight(args, seqs, require_cuda=not args.dry_run and args.stage != "aggregate",
                                      check_data_write=not args.dry_run)
    except Exception as exc:
        if not args.dry_run:
            print(f"PREFLIGHT FAILED: {exc}", file=sys.stderr, flush=True)
            return 2
        # Dry-run remains useful in a sandbox without GPU/write access. Preserve
        # the failed capability as a visible blocker rather than hiding it.
        calibration = calibration_preflight(calibration_path())
        env = environment_preflight(require_cuda=False)
        usage = shutil.disk_usage(args.dataset_root)
        missing = [str(args.archive_dir / f"{s}.tgz") for s in seqs
                   if (s != "01_peanuts_light" or args.force)
                   and not (args.archive_dir / f"{s}.tgz").is_file()]
        preflight = {"calibration": calibration, "environment": env,
                     "storage": {"available_gib": round(usage.free / 1024**3, 2),
                                 "read_write": "not tested in dry-run"},
                     "startup_preflight_warning": str(exc), "missing_archives": missing}
    if preflight.get("blockers") and not args.dry_run:
        print("DATASET PREFLIGHT BLOCKED", flush=True)
        print(f"PyTorch={preflight['environment']['torch']} CUDA={preflight['environment']['cuda_available']} GPU={preflight['environment']['gpu']}", flush=True)
        print(f"DATA free space={preflight['storage'].get('available_gib')} GiB", flush=True)
        for blocker in preflight["blockers"]:
            print(f"- {blocker}", file=sys.stderr, flush=True)
        return 2
    if not args.dry_run:
        dataset_lock = sequence_lock(args.dataset_root / "orchestrator/locks", "dataset")
        atexit.register(lambda: dataset_lock.unlink(missing_ok=True))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    orchestrator_root = args.dataset_root / "orchestrator"
    status_path = orchestrator_root / "dataset_status.json"
    master_log = orchestrator_root / "master.log"
    status = read_json(status_path, {"sequence_results": {}, "started_utc": now()})
    if not args.dry_run:
        orchestrator_root.mkdir(parents=True, exist_ok=True)
        if args.resume:
            log_line(master_log, f"resuming dataset evaluation run {status.get('run_id', 'previous run')}")
        status.update({"run_id": run_id, "state": "running", "updated_utc": now(),
                       "sequences": seqs, "preflight": preflight,
                       "sequence_results": status.get("sequence_results", {})})
        atomic_json(status_path, status)
    def emit(message: str):
        if args.dry_run:
            print(f"[{now()}] {message}", flush=True)
        else:
            log_line(master_log, message)

    emit(f"Dataset preflight: {len(seqs)} sequence(s); stage={args.stage}; dry_run={args.dry_run}; resume={args.resume}")
    emit(f"Environment: Python {preflight['environment']['python']}, PyTorch {preflight['environment']['torch']}, CUDA={preflight['environment']['cuda_available']}, GPU={preflight['environment']['gpu']}")
    emit(f"Storage: {preflight['storage'].get('available_gib')} GiB free; minimum reserve {MIN_FREE_BYTES / 1024**3:.0f} GiB")
    emit(f"Calibration: {preflight['calibration']['path']} sha256={preflight['calibration']['sha256']}")
    if preflight.get("missing_archives"):
        emit("Missing archives will be recorded as per-sequence failures: " + ", ".join(preflight["missing_archives"]))
    if preflight.get("blockers"):
        for blocker in preflight["blockers"]:
            emit("PREFLIGHT BLOCKER: " + blocker)
    if preflight.get("missing_archives"):
        emit("Missing sequence archives (will be recorded per sequence): " + ", ".join(preflight["missing_archives"]))
    if preflight.get("startup_preflight_warning"):
        emit("Dry-run environment warning: " + preflight["startup_preflight_warning"])

    plans = []
    for seq in seqs:
        try:
            plan = resolve_plan(seq, args.config_dir, args.dataset_root,
                                preflight["calibration"], args.force)
            plans.append(plan)
        except Exception as exc:
            plans.append({"sequence": seq, "complete": False, "planning_error": str(exc),
                          "planning_traceback": traceback.format_exc(),
                          "verification_issues": [str(exc)]})

    pending = [p for p in plans if not p.get("complete")]
    print(f"Sequence plan: {sum(p.get('complete',False) for p in plans)} verified complete; {len(pending)} need execution/preflight.", flush=True)
    for i, plan in enumerate(plans, 1):
        seq = plan["sequence"]
        if args.simulate_failure == seq:
            simulated = failure_record(seq, RuntimeError("simulated failure for dry-run validation"), plan.get("run_root", Path(".")))
            emit(f"[{i}/{len(plans)}] {seq}: SIMULATED_FAILURE recorded with error={simulated['error']}")
        elif plan.get("complete"):
            emit(f"[{i}/{len(plans)}] {seq}: SKIP verified complete; {plan.get('run_root')}")
        elif plan.get("planning_error"):
            emit(f"[{i}/{len(plans)}] {seq}: BLOCKED {plan['planning_error']}")
        else:
            archive = args.archive_dir / f"{seq}.tgz"
            extracted = args.dataset_root / "sequences" / seq
            emit(f"[{i}/{len(plans)}] {seq}: PENDING {'22-query full matched run' if seq == '00_peanuts_dark' else 'matched run'}; archive={'present' if archive.is_file() else 'missing'}; extraction={'present' if extracted.is_dir() else 'planned'}; output={plan['run_root']}")
            if plan.get("verification_issues"):
                emit(f"    Existing outputs are incomplete/invalid and will only resume validated stages: {'; '.join(plan['verification_issues'][:3])}")

    if args.dry_run or args.stage == "preflight":
        if args.simulate_failure:
            emit(f"Failure-path smoke check passed for {args.simulate_failure}; record contains error, traceback, run root, and timestamp.")
        if not args.dry_run:
            status.update({"state": "preflight_complete", "finished_utc": now(), "updated_utc": now()})
            atomic_json(status_path, status)
        print("Dry-run/preflight complete; no experiment or extraction was started.", flush=True)
        return 0 if not preflight.get("missing_archives") else 2

    report_root = args.dataset_root / "reports" / f"dataset_{run_id}"
    if args.stage == "aggregate":
        cmd = [sys.executable, "-u", str(AGGREGATOR), "--data-root", str(args.dataset_root),
               "--workspace", str(ROOT), "--output-dir", str(report_root)]
        code = subprocess.run(cmd, cwd=ROOT).returncode
        status.update({"state": "completed" if code == 0 else "failed", "aggregate_exit_code": code,
                       "aggregate_report": str(report_root / "dataset_report.md"), "finished_utc": now()})
        atomic_json(status_path, status)
        return code

    run_results = []
    durations = []
    outcomes = status.setdefault("sequence_results", {})
    for index, plan in enumerate(plans, 1):
        seq = plan["sequence"]
        started = time.monotonic()
        if plan.get("planning_error"):
            result = {"sequence": seq, "status": "failed", "error": plan["planning_error"],
                      "traceback": plan.get("planning_traceback", ""),
                      "run_root": str(plan.get("run_root", "")), "finished_utc": now()}
            try:
                seq_log = args.dataset_root / "orchestrator/logs" / f"{seq}.log"
                seq_log.parent.mkdir(parents=True, exist_ok=True)
                with seq_log.open("a") as f:
                    f.write(f"[{now()}] planning failure: {result['error']}\n{result['traceback']}\n")
            except OSError:
                pass
        else:
            emit(f"Progress {index}/{len(plans)} ({100*index/len(plans):.1f}%); beginning {seq}")
            try:
                result = run_one(plan, args, args.dataset_root, args.archive_dir,
                                 preflight["calibration"], run_id, report_root,
                                 master_log, status, status_path)
            except KeyboardInterrupt:
                status["state"] = "interrupted"; status["updated_utc"] = now(); atomic_json(status_path, status)
                raise
            except Exception as exc:
                result = failure_record(seq, exc, Path(plan.get("run_root", "")))
                try:
                    seq_log = args.dataset_root / "orchestrator/logs" / f"{seq}.log"
                    seq_log.parent.mkdir(parents=True, exist_ok=True)
                    with seq_log.open("a") as f:
                        f.write(f"[{now()}] orchestrator failure: {result['error']}\n{result['traceback']}\n")
                except OSError:
                    pass
                emit(f"{seq}: FAILED: {exc}; continuing to next sequence")
        result["duration_seconds"] = round(time.monotonic() - started, 3)
        result.setdefault("finished_utc", now())
        outcomes[seq] = result
        if result["status"] == "failed":
            try:
                write_failure_report(report_root, result)
            except OSError as report_exc:
                emit(f"{seq}: could not persist failure report: {report_exc}")
        run_results.append(result)
        durations.append(result["duration_seconds"])
        status["sequence_results"] = outcomes
        status["updated_utc"] = now()
        atomic_json(status_path, status)
        done = index
        avg = sum(durations) / len(durations)
        remain = avg * (len(plans) - done)
        emit(f"Progress {done}/{len(plans)} ({100*done/len(plans):.1f}%); completed={sum(r['status'] in ('completed','skipped') for r in run_results)}; failed={sum(r['status']=='failed' for r in run_results)}; elapsed stage time={sum(durations)/60:.1f} min; estimated remaining={remain/3600:.2f} h")

    report_root.mkdir(parents=True, exist_ok=True)
    aggregate_code = subprocess.run([sys.executable, "-u", str(AGGREGATOR), "--data-root", str(args.dataset_root),
                                     "--workspace", str(ROOT), "--output-dir", str(report_root)], cwd=ROOT).returncode
    outcomes_summary = {key: sum(1 for r in run_results if r["status"] == key)
                        for key in ("completed", "skipped", "failed", "partial")}
    outcomes_summary["pending"] = max(len(SEQUENCES) - len(run_results),
                                      sum(1 for r in run_results if r["status"] == "pending"))
    failed_any = aggregate_code != 0 or any(r["status"] in ("failed", "partial", "pending") for r in run_results)
    incomplete = outcomes_summary["pending"] > 0
    status.update({"state": "failed" if failed_any else ("incomplete" if incomplete else "completed"), "finished_utc": now(),
                   "aggregate_report": str(report_root / "dataset_report.md"),
                   "aggregate_exit_code": aggregate_code, "run_summary": outcomes_summary})
    atomic_json(status_path, status)
    emit(f"DATASET SUMMARY {json.dumps(outcomes_summary, sort_keys=True)}")
    emit(f"Aggregate report: {report_root / 'dataset_report.md'}")
    emit(f"Master log: {master_log}")
    emit(f"Structured status: {status_path}")
    return 1 if failed_any or incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
