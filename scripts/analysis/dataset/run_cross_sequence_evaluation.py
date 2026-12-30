#!/usr/bin/env python3
"""Run report-protocol WP1/WP2 localization across paired EDS recordings.

The light recording supplies every map image and map-building input. Its
registered reference cameras alone determine a map-to-light-world Sim(3).
The paired dark/HDR recording supplies query images/events and query GT.
Scoring requires an independently validated transform from the light GT world
to the query GT world; no query pose is ever used to fit that transform.

Without a complete, evidence-backed alignment manifest this program only
prints a blocked preflight and exits. It never guesses an identity transform.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
from typing import Any, TextIO
import zipfile


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEQUENCE_ROOT = Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/sequences")
DEFAULT_CONFIG_DIR = Path(
    "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/"
    "final_hybrid_evaluation_00_15_run5_cam1_roff/configs"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/"
    "cross_sequence_light_to_dark_v1"
)
DEFAULT_ALIGNMENT_MANIFEST = Path(
    "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/"
    "cross_sequence_world_alignment_v1.json"
)
PAIRS = (
    ("01_peanuts_light", "00_peanuts_dark"),
    ("02_rocket_earth_light", "03_rocket_earth_dark"),
    ("06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr"),
)
REPORT_WINDOWS_MS = (5.0, 10.0, 20.0, 50.0, 100.0)
METHODS = ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")
EVENT_METHODS = METHODS[1:]
ALIGNMENT_GATE_POSITION_M = 0.20
ALIGNMENT_GATE_ROTATION_DEG = 10.0


class PreflightError(ValueError):
    pass


@dataclass
class PairInput:
    map_sequence: str
    query_sequence: str
    map_data: Path
    query_data: Path
    map_config_path: Path
    query_config_path: Path
    map_config: dict[str, Any]
    query_config: dict[str, Any]
    inputs: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n")
        return
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def git_revision(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def parse_gt_file(path: Path) -> tuple[int, int]:
    count = 0
    previous: float | None = None
    for line_number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        columns = line.split()
        if len(columns) != 8:
            raise ValueError(f"{path}:{line_number}: expected timestamp xyz qx qy qz qw")
        timestamp = float(columns[0])
        numbers = [float(value) for value in columns[1:]]
        if not math.isfinite(timestamp) or not all(math.isfinite(value) for value in numbers):
            raise ValueError(f"{path}:{line_number}: non-finite ground-truth value")
        if previous is not None and timestamp <= previous:
            raise ValueError(f"{path}:{line_number}: GT timestamps are not strictly increasing")
        previous = timestamp
        count += 1
    if count < 2:
        raise ValueError(f"{path}: fewer than two usable ground-truth poses")
    return count, int(previous * 1_000_000)


def parse_timestamps(path: Path) -> int:
    values = [int(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if len(values) < 2 or any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError(f"RGB timestamps must contain at least two increasing integers: {path}")
    return len(values)


def config_for_sequence(config_dir: Path, sequence: str) -> tuple[Path, dict[str, Any]]:
    path = config_dir / f"{sequence}_hybrid_auto_v1.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing runner config template: {path}")
    config = read_json(path)
    if config.get("sequence") != sequence:
        raise ValueError(f"Config sequence does not match filename: {path}")
    return path, config


def validate_transform(value: Any, pair_name: str) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != 4 or any(
        not isinstance(row, list) or len(row) != 4 for row in value
    ):
        raise PreflightError(f"{pair_name}: T_W_query_W_map must be a 4x4 matrix")
    matrix = [[float(item) for item in row] for row in value]
    if not all(math.isfinite(item) for row in matrix for item in row):
        raise PreflightError(f"{pair_name}: transform contains non-finite values")
    rotation = [row[:3] for row in matrix[:3]]
    # R^T R = I and det(R) = +1, checked without importing NumPy.
    columns = [[rotation[r][c] for r in range(3)] for c in range(3)]
    for i in range(3):
        for j in range(3):
            dot = sum(columns[i][k] * columns[j][k] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-5:
                raise PreflightError(f"{pair_name}: transform rotation is not orthonormal")
    determinant = (
        rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    if abs(determinant - 1.0) > 1e-5:
        raise PreflightError(f"{pair_name}: transform rotation determinant must be +1")
    if any(abs(matrix[3][index] - target) > 1e-9 for index, target in enumerate((0, 0, 0, 1))):
        raise PreflightError(f"{pair_name}: transform has invalid homogeneous bottom row")
    return matrix


def validate_alignment_manifest(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    problems: list[str] = []
    if not path.is_file():
        return None, [
            f"alignment manifest is missing: {path}",
            "No common world frame or independent cross-sequence transform has been verified.",
        ]
    try:
        manifest = read_json(path)
    except Exception as exc:
        return None, [f"cannot read alignment manifest {path}: {exc}"]
    if manifest.get("schema_version") != 1:
        problems.append("alignment manifest schema_version must be 1")
    if manifest.get("status") != "validated":
        problems.append("alignment manifest status must be exactly 'validated'")
    if manifest.get("ground_truth_camera_frame") != "event_cam1":
        problems.append("alignment manifest must declare ground_truth_camera_frame='event_cam1'")
    if manifest.get("transform_convention") != "T_W_query_W_map":
        problems.append("transform_convention must be 'T_W_query_W_map'")
    if manifest.get("query_poses_used") is not False:
        problems.append("query_poses_used must be false; query poses cannot fit the alignment")
    if manifest.get("query_independent") is not True:
        problems.append("query_independent must be true")
    evidence = manifest.get("evidence_files")
    if not isinstance(evidence, list) or not evidence:
        problems.append("alignment manifest must cite at least one evidence file")
    else:
        for item in evidence:
            if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
                problems.append("each evidence_files entry needs path and sha256")
                continue
            evidence_path = Path(item["path"]).expanduser().resolve()
            if not evidence_path.is_file():
                problems.append(f"alignment evidence file is missing: {evidence_path}")
            elif sha256_file(evidence_path) != item["sha256"]:
                problems.append(f"alignment evidence SHA-256 mismatch: {evidence_path}")
    entries = manifest.get("pairs")
    if not isinstance(entries, list):
        return manifest, problems + ["alignment manifest pairs must be an array"]
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            problems.append("each alignment manifest pair entry must be an object")
            continue
        key = (str(entry.get("map_sequence", "")), str(entry.get("query_sequence", "")))
        if key in indexed:
            problems.append(f"duplicate alignment entry: {key[0]} -> {key[1]}")
        indexed[key] = entry
        pair_label = f"{key[0]} -> {key[1]}"
        if entry.get("status") != "validated":
            problems.append(f"{pair_label}: pair status must be 'validated'")
        if not isinstance(entry.get("evidence_summary"), str) or not entry["evidence_summary"].strip():
            problems.append(f"{pair_label}: evidence_summary is required")
        fit_frames = entry.get("query_frame_indices_used", [])
        if fit_frames != []:
            problems.append(f"{pair_label}: query_frame_indices_used must be empty")
        try:
            validate_transform(entry.get("T_W_query_W_map"), pair_label)
        except (PreflightError, TypeError, ValueError) as exc:
            problems.append(str(exc))
    expected = set(PAIRS)
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))
        extra = sorted(set(indexed) - expected)
        if missing:
            problems.append("alignment entries missing: " + ", ".join(f"{a}->{b}" for a, b in missing))
        if extra:
            problems.append("unexpected alignment entries: " + ", ".join(f"{a}->{b}" for a, b in extra))
    manifest["_pair_index"] = indexed
    return manifest, problems


def inspect_inputs(args: argparse.Namespace) -> tuple[list[PairInput], list[str], dict[str, Any] | None]:
    sequence_root = args.sequence_root.expanduser().resolve()
    config_dir = args.config_dir.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    alignment_path = args.alignment_manifest.expanduser().resolve()
    problems: list[str] = []
    if output_root.exists():
        problems.append(f"output root already exists; refusing to overwrite: {output_root}")
    if len(set(args.windows_ms)) != len(args.windows_ms) or any(value <= 0 for value in args.windows_ms):
        problems.append("windows-ms must contain unique positive durations")
    if args.query_count < 3:
        problems.append("query-count must be at least 3")
    if args.map_stride < 1:
        problems.append("map-stride must be positive")
    if not sequence_root.is_dir():
        problems.append(f"sequence root is missing: {sequence_root}")
    if not config_dir.is_dir():
        problems.append(f"config directory is missing: {config_dir}")

    pairs: list[PairInput] = []
    for map_sequence, query_sequence in PAIRS:
        pair_name = f"{map_sequence}__to__{query_sequence}"
        map_path = sequence_root / map_sequence
        query_path = sequence_root / query_sequence
        map_config_path = config_dir / f"{map_sequence}_hybrid_auto_v1.json"
        query_config_path = config_dir / f"{query_sequence}_hybrid_auto_v1.json"
        try:
            map_config_path, map_config = config_for_sequence(config_dir, map_sequence)
            query_config_path, query_config = config_for_sequence(config_dir, query_sequence)
            if not map_path.is_dir() or not query_path.is_dir():
                raise FileNotFoundError(f"sequence input directory missing for {pair_name}")
            input_record: dict[str, Any] = {"map_sequence": map_sequence, "query_sequence": query_sequence}
            for role, data_path in (("map", map_path), ("query", query_path)):
                required = [data_path / "events.h5", data_path / "images_timestamps.txt",
                            data_path / "stamped_groundtruth.txt", data_path / "images"]
                missing = [str(path) for path in required if not path.exists()]
                if missing:
                    raise FileNotFoundError(f"{role} source missing required files: {missing}")
                frame_count = parse_timestamps(data_path / "images_timestamps.txt")
                gt_count, gt_last_us = parse_gt_file(data_path / "stamped_groundtruth.txt")
                extraction_path = data_path / "extraction_manifest.json"
                extraction = read_json(extraction_path) if extraction_path.is_file() else {}
                if extraction and extraction.get("sequence") != data_path.name:
                    raise ValueError(f"extraction manifest sequence mismatch: {extraction_path}")
                input_record[role] = {
                    "data_root": str(data_path),
                    "events_h5_bytes": (data_path / "events.h5").stat().st_size,
                    "archive_sha256": extraction.get("archive_sha256"),
                    "rgb_frames": frame_count,
                    "groundtruth_poses": gt_count,
                    "groundtruth_last_timestamp_us": gt_last_us,
                    "images_timestamps_sha256": sha256_file(data_path / "images_timestamps.txt"),
                    "groundtruth_sha256": sha256_file(data_path / "stamped_groundtruth.txt"),
                    "extraction_manifest_sha256": sha256_file(extraction_path) if extraction_path.is_file() else None,
                }
            for cfg in (map_config, query_config):
                template_path = map_config_path if cfg is map_config else query_config_path
                calibration = Path(cfg.get("camera_calibration_zip", "")).expanduser().resolve()
                if not calibration.is_file():
                    raise FileNotFoundError(f"camera calibration archive is missing: {calibration}")
                with zipfile.ZipFile(calibration) as archive:
                    if not any("camchain" in name and name.endswith(".yaml") for name in archive.namelist()):
                        raise ValueError(f"calibration archive has no camchain YAML: {calibration}")
                expected_cal_hash = cfg.get("camera_calibration_sha256")
                actual_cal_hash = sha256_file(calibration)
                if expected_cal_hash and actual_cal_hash != expected_cal_hash:
                    raise ValueError(f"camera calibration hash mismatch: {calibration}")
                cfg["camera_calibration_zip"] = str(calibration)
                cfg["camera_calibration_sha256"] = actual_cal_hash
                checkpoint = Path(cfg.get("e2vid_checkpoint", "")).expanduser().resolve()
                for field in ("e2vid_checkpoint", "e2vid_repo"):
                    resource = Path(cfg.get(field, "")).expanduser().resolve()
                    if not resource.exists():
                        raise FileNotFoundError(f"{field} is missing: {resource}")
                    cfg[field] = str(resource)
                input_record["map_config" if cfg is map_config else "query_config"] = {
                    "path": str(template_path.resolve()),
                    "sha256": sha256_file(template_path),
                    "calibration_path": str(calibration),
                    "calibration_sha256": actual_cal_hash,
                    "e2vid_checkpoint": str(checkpoint),
                    "e2vid_checkpoint_sha256": sha256_file(checkpoint),
                    "e2vid_repo": cfg["e2vid_repo"],
                }
            pairs.append(PairInput(map_sequence, query_sequence, map_path, query_path,
                                   map_config_path, query_config_path, map_config, query_config,
                                   input_record))
        except Exception as exc:
            problems.append(f"{pair_name}: {type(exc).__name__}: {exc}")
    manifest, alignment_problems = validate_alignment_manifest(alignment_path)
    problems.extend(alignment_problems)
    if manifest is not None:
        for pair in pairs:
            key = (pair.map_sequence, pair.query_sequence)
            entry = manifest.get("_pair_index", {}).get(key)
            if entry:
                pair.inputs["cross_world_transform"] = entry["T_W_query_W_map"]
                pair.inputs["alignment_evidence_summary"] = entry.get("evidence_summary")
    return pairs, problems, manifest


def preflight_report(args: argparse.Namespace) -> dict[str, Any]:
    pairs, problems, manifest = inspect_inputs(args)
    return {
        "status": "ready" if not problems else "blocked",
        "mode": "preflight" if not args.execute else "execute",
        "report_protocol": {
            "ground_truth_camera_frame": "event_cam1",
            "event_window_alignment": "trailing",
            "event_windows_ms": args.windows_ms,
            "success_position_m": 0.10,
            "success_rotation_deg": 5.0,
        },
        "pairs": [
            {"map_sequence": pair.map_sequence, "query_sequence": pair.query_sequence,
             "map_data_root": str(pair.map_data), "query_data_root": str(pair.query_data)}
            for pair in pairs
        ],
        "alignment_manifest": str(args.alignment_manifest.expanduser().resolve()),
        "alignment_manifest_sha256": sha256_file(args.alignment_manifest.expanduser().resolve())
            if args.alignment_manifest.expanduser().resolve().is_file() else None,
        "alignment_status": manifest.get("status") if manifest else "missing_or_invalid",
        "output_root": str(args.output_root.expanduser().resolve()),
        "problems": problems,
        # Kept private to the caller; execute() uses these validated objects.
        "_pairs": pairs,
        "_alignment_manifest": manifest,
    }


class Tee:
    def __init__(self, console: TextIO, log: TextIO):
        self.console, self.log = console, log

    def write(self, value: str) -> int:
        self.console.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self) -> None:
        self.console.flush()
        self.log.flush()

    def isatty(self) -> bool:
        return self.console.isatty()


def json_write_config(path: Path, config: dict[str, Any]) -> None:
    atomic_json(path, config)


def make_config(template: dict[str, Any], sequence: str, data_root: Path,
                output_root: Path, args: argparse.Namespace, window_ms: float) -> dict[str, Any]:
    config = dict(template)
    config.update({
        "sequence": sequence,
        "data_root": str(data_root),
        "output_root": str(output_root),
        "query_count": args.query_count,
        "map_stride": args.map_stride,
        "event_window_ms": window_ms,
        "event_window_alignment": "trailing",
        "released_ground_truth_frame": "event_cam1",
        "success_position_m": 0.10,
        "success_rotation_deg": 5.0,
    })
    return config


def check_report_thresholds(config: dict[str, Any], sequence: str) -> None:
    if not math.isclose(float(config.get("success_position_m", -1)), 0.10, abs_tol=1e-12):
        raise ValueError(f"{sequence}: template does not use the report's 0.10 m success threshold")
    if not math.isclose(float(config.get("success_rotation_deg", -1)), 5.0, abs_tol=1e-12):
        raise ValueError(f"{sequence}: template does not use the report's 5 degree success threshold")
    if int(config.get("ransac_threshold_px", -1)) != 12:
        raise ValueError(f"{sequence}: template does not use the report's 12 px PnP-RANSAC threshold")


def call_prepare_and_map(runner: Any, config_path: Path) -> tuple[dict[str, Any], Path, Path, str]:
    config, data, out, fingerprint = runner._load_config(config_path)
    runner._initialize_run(config_path, config, data, out, fingerprint)
    runner._prepare(config, data, out, fingerprint)
    runner._build_map(config, data, out, fingerprint)
    prepared = read_json(out / "prepared_sequence.json")
    registered = [line.strip() for line in (out / "map/registered_reference_images.txt").read_text().splitlines()
                  if line.strip()]
    expected_refs = {row["image"] for row in csv.DictReader((out / "reference_selection.csv").open())}
    if not registered or not set(registered) <= expected_refs:
        raise RuntimeError("light map contains an unselected or absent registered reference image")
    if {row["query"] for row in prepared["query_windows"]} & set(registered):
        raise RuntimeError("light query image leaked into its source map")
    if any(not (data / "images" / name).is_file() for name in registered):
        raise RuntimeError("light map references an RGB image outside the map source")
    return prepared, data, out, fingerprint


def prepare_shared_query_lists(prepared: dict[str, Any], pair_root: Path) -> tuple[Path, Path]:
    split_root = pair_root / "shared_query_selection"
    split_root.mkdir(parents=True, exist_ok=False)
    query_path = split_root / "query_images.txt"
    ref_path = split_root / "query_sequence_reference_split.txt"
    query_path.write_text("".join(row["query"] + "\n" for row in prepared["query_windows"]))
    ref_path.write_text("".join(row["image"] + "\n" for row in prepared["split"]["reference_frames"]))
    return query_path, ref_path


def prepare_query_run(runner: Any, template: dict[str, Any], pair: PairInput,
                      args: argparse.Namespace, pair_root: Path, window_ms: float,
                      common_lists: tuple[Path, Path] | None) -> tuple[dict[str, Any], Path, Path, str]:
    tag = f"t{window_ms:g}ms"
    out = pair_root / "query_runs" / tag
    config_path = pair_root / "configs" / f"{pair.query_sequence}_{tag}.json"
    config = make_config(template, pair.query_sequence, pair.query_data, out, args, window_ms)
    if common_lists is not None:
        config["legacy_query_list"] = str(common_lists[0])
        config["legacy_reference_list"] = str(common_lists[1])
    json_write_config(config_path, config)
    loaded, data, run_out, fingerprint = runner._load_config(config_path)
    runner._initialize_run(config_path, loaded, data, run_out, fingerprint)
    runner._prepare(loaded, data, run_out, fingerprint)
    return loaded, data, run_out, fingerprint


def install_read_only_map_link(query_out: Path, map_out: Path) -> None:
    target = query_out / "map"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Query output already has a map path: {target}")
    os.symlink(os.path.relpath(map_out / "map", query_out), target, target_is_directory=True)


def localize_query_run(runner: Any, config: dict[str, Any], query_data: Path,
                       query_out: Path, fingerprint: str, map_data: Path,
                       window_ms: float, include_rgb: bool) -> None:
    if not (query_out / "map/reconstruction/points3D.bin").is_file():
        raise FileNotFoundError("light-source map link is incomplete")
    prepared = read_json(query_out / "prepared_sequence.json")
    calibration = read_json(query_out / "camera_calibration_resolved.json")
    queries = [row["query"] for row in prepared["query_windows"]]
    config["event_window_ms"] = window_ms
    if include_rgb:
        runner._localize_method(config, "WP1_RGB", query_data / "images", queries,
                                calibration["cam0_opencv"], map_data, query_out, fingerprint)
    event_specs = (
        ("WP2_count", query_out / "representations/count", "count", "cam1_opencv"),
        ("WP2_time_surface", query_out / "representations/time_surface", "time", "cam1_opencv"),
        ("WP2_E2VID", query_out / "representations/e2vid", "e2vid", "cam1_opencv"),
    )
    for method, image_dir, prefix, camera_key in event_specs:
        names = [f"{prefix}_{int(row['frame']):04d}.png" for row in prepared["query_windows"]]
        runner._localize_method(config, method, image_dir, names,
                                calibration[camera_key], map_data, query_out, fingerprint)


def rotation_from_quaternion_xyzw(rotation: Any) -> Any:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(rotation)


def evaluate_pair(runner: Any, np: Any, Rotation: Any, pair: PairInput,
                  map_alignment: dict[str, Any], cross_transform: list[list[float]],
                  query_runs: dict[float, tuple[dict[str, Any], Path, Path, str]],
                  map_data: Path, pair_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    alignment = map_alignment["rgb_gt_hypothesis"]
    scale = float(alignment["sim3_scale"])
    R_align = np.asarray(alignment["sim3_rotation"], dtype=float)
    translation = np.asarray(alignment["sim3_translation_m"], dtype=float)
    R_off = np.asarray(alignment["rotation_offset_R_off"], dtype=float)
    T_Wq_Wl = np.asarray(cross_transform, dtype=float)
    R_q_l, t_q_l = T_Wq_Wl[:3, :3], T_Wq_Wl[:3, 3]

    config0, query_data, base_out, _ = query_runs[max(query_runs)]
    prepared0 = read_json(base_out / "prepared_sequence.json")
    query_timestamp = {int(row["frame"]): int(row["timestamp_us"]) for row in prepared0["query_windows"]}
    trajectory = runner.GroundTruth.from_file(query_data / "stamped_groundtruth.txt")
    query_rgb_ts = np.loadtxt(query_data / "images_timestamps.txt", dtype=np.int64)
    query_calibration = read_json(base_out / "camera_calibration_resolved.json")
    T_E_R_query = np.asarray(query_calibration["T_event_rgb"], dtype=float)
    pair_rows: list[dict[str, Any]] = []
    for window_ms, (_, qdata, query_out, _) in sorted(query_runs.items()):
        prepared = read_json(query_out / "prepared_sequence.json")
        qmeta = {int(row["frame"]): row for row in prepared["query_windows"]}
        for method in METHODS:
            if method == "WP1_RGB" and window_ms != max(query_runs):
                continue
            loc_dir = query_out / "localization" / method
            loc_rows_path = loc_dir / "localization_per_query.csv"
            if not loc_rows_path.is_file():
                raise FileNotFoundError(f"Localization result table is missing: {loc_rows_path}")
            loc_rows = {int(row["frame"]): row for row in csv.DictReader(loc_rows_path.open())}
            poses = runner._read_pose_file(loc_dir / "localization_results.txt")
            for frame, meta in qmeta.items():
                timestamp_us = int(meta["timestamp_us"])
                pose_name = (meta["query"] if method == "WP1_RGB" else
                             f"{'count' if method == 'WP2_count' else 'time' if method == 'WP2_time_surface' else 'e2vid'}_{frame:04d}.png")
                localization_row = loc_rows.get(frame, {})
                pose = poses.get(pose_name)
                gt_reason = ""
                try:
                    # The final report treats released poses as event_cam1; use
                    # the returned pose directly and apply no camera extrinsic.
                    gt_center, gt_rotation = trajectory.interpolate_rgb(timestamp_us)
                except Exception as exc:
                    gt_center, gt_rotation = None, None
                    gt_reason = f"{type(exc).__name__}: {exc}"
                row_status = "invalid_ground_truth" if gt_reason else "localization_failure"
                reason = gt_reason or localization_row.get("failure_reason", "no_pose_returned")
                position_error = rotation_error = ""
                estimate_center_query = estimate_rotation_query = None
                if pose is not None:
                    center_map, R_map_camera = pose
                    center_light = scale * (R_align @ center_map) + translation
                    R_light_camera = R_align @ R_map_camera
                    if method == "WP1_RGB":
                        center_light, R_light_obj = runner.rgb_pose_to_event(
                            center_light, Rotation.from_matrix(R_light_camera), T_E_R_query
                        )
                        R_light_camera = R_light_obj.as_matrix()
                    # Apply the report's reference-derived per-map rotation
                    # correction in event-camera coordinates before the
                    # independently validated light->query world transform.
                    R_light_camera = R_light_camera @ R_off.T
                    estimate_center_query = R_q_l @ center_light + t_q_l
                    estimate_rotation_query = R_q_l @ R_light_camera
                returned = pose is not None
                success = False
                if returned and not gt_reason:
                    position_error = float(np.linalg.norm(estimate_center_query - gt_center))
                    rotation_delta = gt_rotation.inv() * Rotation.from_matrix(estimate_rotation_query)
                    rotation_error = float(np.degrees(rotation_delta.magnitude()))
                    success = position_error <= 0.10 and rotation_error <= 5.0
                    row_status = "success" if success else "localization_failure"
                    reason = "" if success else "pose_outside_report_threshold"
                elif not gt_reason and not returned:
                    row_status = "localization_failure"
                    reason = localization_row.get("failure_reason", "no_pose_returned") or "no_pose_returned"
                pair_rows.append({
                    "map_sequence": pair.map_sequence,
                    "query_sequence": pair.query_sequence,
                    "method": method,
                    "window_ms": "" if method == "WP1_RGB" else window_ms,
                    "window_alignment": "not_applicable" if method == "WP1_RGB" else "trailing",
                    "query_frame": frame,
                    "timestamp_us": query_timestamp[frame],
                    "localization_returned": returned,
                    "groundtruth_valid": not bool(gt_reason),
                    "status": row_status,
                    "failure_reason": reason,
                    "position_error_m": position_error,
                    "rotation_error_deg": rotation_error,
                    "success_0p10m_5deg": success,
                    "threshold_position_m": 0.10,
                    "threshold_rotation_deg": 5.0,
                    "pnp_inliers": localization_row.get("pnp_inliers", ""),
                    "runtime_seconds": localization_row.get("runtime_seconds", ""),
                    "T_W_query_W_map": json.dumps(cross_transform, separators=(",", ":")),
                    "map_to_light_sim3_scale": scale,
                    "map_reference_count_for_alignment": alignment["map_registered_reference_cameras"],
                    "query_ground_truth_frame": "event_cam1",
                })

    write_csv(pair_root / "per_query_results.csv", pair_rows)
    summaries: list[dict[str, Any]] = []
    groups = sorted({(row["method"], row["window_ms"]) for row in pair_rows},
                    key=lambda item: (item[0], str(item[1])))
    for method, window in groups:
        rows = [row for row in pair_rows if row["method"] == method and row["window_ms"] == window]
        valid = [row for row in rows if row["groundtruth_valid"]]
        returned = [row for row in valid if row["localization_returned"] and row["position_error_m"] != ""]
        p_errors = [float(row["position_error_m"]) for row in returned]
        r_errors = [float(row["rotation_error_deg"]) for row in returned]
        summaries.append({
            "map_sequence": pair.map_sequence,
            "query_sequence": pair.query_sequence,
            "method": method,
            "window_ms": window,
            "planned_queries": len(rows),
            "groundtruth_valid_queries": len(valid),
            "invalid_groundtruth_queries": len(rows) - len(valid),
            "poses_returned_valid_gt": len(returned),
            "successful_queries": sum(bool(row["success_0p10m_5deg"]) for row in rows),
            "localization_failures_valid_gt": sum(row["status"] == "localization_failure" for row in rows),
            "recall_over_valid_gt": (sum(bool(row["success_0p10m_5deg"]) for row in rows) / len(valid)
                                     if valid else ""),
            "median_position_error_m": float(np.median(p_errors)) if p_errors else "",
            "p95_position_error_m": float(np.percentile(p_errors, 95)) if p_errors else "",
            "median_rotation_error_deg": float(np.median(r_errors)) if r_errors else "",
            "p95_rotation_error_deg": float(np.percentile(r_errors, 95)) if r_errors else "",
        })
    write_csv(pair_root / "pair_summary.csv", summaries)
    atomic_json(pair_root / "pair_status.json", {
        "status": "completed", "map_sequence": pair.map_sequence,
        "query_sequence": pair.query_sequence,
        "query_ground_truth_frame": "event_cam1",
        "cross_world_transform": cross_transform,
        "cross_alignment_query_independent": True,
        "map_reference_alignment": {
            "position_residual_p95_m": alignment["position_residual_median_p95"][1],
            "rotation_residual_p95_deg": alignment["rotation_residual_deg_median_p95"][1],
            "quality_gate_position_m": ALIGNMENT_GATE_POSITION_M,
            "quality_gate_rotation_deg": ALIGNMENT_GATE_ROTATION_DEG,
        },
    })
    return pair_rows, summaries


def runtime_info(runner: Any) -> dict[str, Any]:
    import h5py
    import pycolmap
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run the feature/E2VID pipeline")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "pycolmap": getattr(pycolmap, "__version__", "unknown"),
        "h5py": h5py.__version__,
        "workspace_git_revision": git_revision(ROOT),
        "hloc_git_revision": git_revision(ROOT / "hloc"),
        "cross_script_sha256": sha256_file(Path(__file__).resolve()),
        "runner_sha256": sha256_file(ROOT / "scripts/analysis/dataset/run_sequence_wp1_wp2.py"),
    }


def execute(args: argparse.Namespace, report: dict[str, Any]) -> int:
    if report["problems"]:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2
    import numpy as np
    from scipy.spatial.transform import Rotation
    runner_dir = str(ROOT / "scripts/analysis/dataset")
    if runner_dir not in sys.path:
        sys.path.insert(0, runner_dir)
    import scripts.analysis.dataset.run_sequence_wp1_wp2 as runner

    info = runtime_info(runner)
    output_root = args.output_root.expanduser().resolve()
    # Atomic create is the final no-overwrite check; the script never resumes
    # or writes into an existing experiment directory.
    output_root.mkdir(parents=True, exist_ok=False)
    manifest_path = args.alignment_manifest.expanduser().resolve()
    shutil_copy = __import__("shutil").copy2
    shutil_copy(manifest_path, output_root / "cross_sequence_alignment_manifest.json")
    run_manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": report["report_protocol"],
        "query_count": args.query_count,
        "map_stride": args.map_stride,
        "sequence_pairs": [list(pair) for pair in PAIRS],
        "alignment_manifest_path": str(manifest_path),
        "alignment_manifest_sha256": sha256_file(manifest_path),
        "output_root": str(output_root),
        "software": info,
        "input_provenance": {
            f"{pair.map_sequence}__to__{pair.query_sequence}": pair.inputs
            for pair in report["_pairs"]
        },
        "pair_statuses": {},
    }
    atomic_json(output_root / "run_manifest.json", run_manifest)
    all_rows: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    log_path = output_root / "run.log"
    with log_path.open("w", buffering=1) as log_stream:
        out_tee, err_tee = Tee(sys.stdout, log_stream), Tee(sys.stderr, log_stream)
        with redirect_stdout(out_tee), redirect_stderr(err_tee):
            for pair in report["_pairs"]:
                pair_name = f"{pair.map_sequence}__to__{pair.query_sequence}"
                pair_root = output_root / pair_name
                pair_root.mkdir(parents=True, exist_ok=False)
                run_manifest["pair_statuses"][pair_name] = "running"
                atomic_json(output_root / "run_manifest.json", run_manifest)
                try:
                    check_report_thresholds(pair.map_config, pair.map_sequence)
                    check_report_thresholds(pair.query_config, pair.query_sequence)
                    max_window = max(args.windows_ms)
                    map_out = pair_root / "map_source"
                    map_cfg = make_config(pair.map_config, pair.map_sequence, pair.map_data,
                                          map_out, args, max_window)
                    map_cfg_path = pair_root / "configs" / f"{pair.map_sequence}_map.json"
                    json_write_config(map_cfg_path, map_cfg)
                    print(f"[{pair_name}] preparing and building map exclusively from {pair.map_sequence}")
                    map_prepared, map_data, map_out, _ = call_prepare_and_map(runner, map_cfg_path)

                    align_out = pair_root / "map_reference_alignment"
                    runner._frame_alignment_hypotheses(
                        map_out / "map/reconstruction", map_prepared, map_data,
                        read_json(map_out / "camera_calibration_resolved.json"),
                        align_out, "event_cam1",
                    )
                    map_alignment = read_json(align_out / "frame_alignment_hypotheses.json")
                    hypothesis = map_alignment.get("rgb_gt_hypothesis", {})
                    map_position_p95 = hypothesis.get("position_residual_median_p95", [None, None])[1]
                    map_rotation_p95 = hypothesis.get("rotation_residual_deg_median_p95", [None, None])[1]
                    if map_alignment.get("status") != "available" or map_position_p95 is None or map_rotation_p95 is None:
                        atomic_json(pair_root / "pair_status.json", {
                            "status": "invalid_or_unavailable_groundtruth_alignment",
                            "reason": map_alignment.get("reason", "light map reference alignment unavailable"),
                        })
                        run_manifest["pair_statuses"][pair_name] = "invalid_or_unavailable_groundtruth_alignment"
                        atomic_json(output_root / "run_manifest.json", run_manifest)
                        continue
                    if map_position_p95 > ALIGNMENT_GATE_POSITION_M or map_rotation_p95 > ALIGNMENT_GATE_ROTATION_DEG:
                        reason = (f"light map reference-only alignment gate failed: p95 position "
                                  f"{map_position_p95:.6g} m, rotation {map_rotation_p95:.6g} deg")
                        atomic_json(pair_root / "pair_status.json", {
                            "status": "invalid_or_unavailable_groundtruth_alignment", "reason": reason,
                            "position_residual_p95_m": map_position_p95,
                            "rotation_residual_p95_deg": map_rotation_p95,
                        })
                        run_manifest["pair_statuses"][pair_name] = "invalid_or_unavailable_groundtruth_alignment"
                        atomic_json(output_root / "run_manifest.json", run_manifest)
                        continue

                    alignment_entry = report["_alignment_manifest"]["_pair_index"][(pair.map_sequence, pair.query_sequence)]
                    cross_transform = alignment_entry["T_W_query_W_map"]
                    base_window = max_window
                    base_out = pair_root / "query_runs" / f"t{base_window:g}ms"
                    base_config_path = pair_root / "configs" / f"{pair.query_sequence}_t{base_window:g}ms.json"
                    base_cfg = make_config(pair.query_config, pair.query_sequence, pair.query_data,
                                           base_out, args, base_window)
                    json_write_config(base_config_path, base_cfg)
                    loaded_base, query_data, base_out, base_fp = runner._load_config(base_config_path)
                    runner._initialize_run(base_config_path, loaded_base, query_data, base_out, base_fp)
                    runner._prepare(loaded_base, query_data, base_out, base_fp)
                    base_prepared = read_json(base_out / "prepared_sequence.json")
                    common_lists = prepare_shared_query_lists(base_prepared, pair_root)

                    query_runs: dict[float, tuple[dict[str, Any], Path, Path, str]] = {}
                    for window_ms in sorted(args.windows_ms, reverse=True):
                        if window_ms == base_window:
                            query_config, qdata, query_out, fingerprint = loaded_base, query_data, base_out, base_fp
                        else:
                            query_config, qdata, query_out, fingerprint = prepare_query_run(
                                runner, pair.query_config, pair, args, pair_root,
                                window_ms, common_lists,
                            )
                            prepared = read_json(query_out / "prepared_sequence.json")
                            if [int(x["frame"]) for x in prepared["query_windows"]] != [
                                int(x["frame"]) for x in base_prepared["query_windows"]
                            ]:
                                raise RuntimeError(f"{pair.query_sequence}: query cohort changed across windows")
                        install_read_only_map_link(query_out, map_out)
                        runner._representations(query_config, qdata, query_out, fingerprint)
                        localize_query_run(runner, query_config, qdata, query_out,
                                           fingerprint, map_data, window_ms,
                                           include_rgb=(window_ms == base_window))
                        query_runs[window_ms] = (query_config, qdata, query_out, fingerprint)

                    pair_rows, pair_summaries = evaluate_pair(
                        runner, np, Rotation, pair, map_alignment, cross_transform,
                        query_runs, map_data, pair_root,
                    )
                    all_rows.extend(pair_rows)
                    all_summaries.extend(pair_summaries)
                    run_manifest["pair_statuses"][pair_name] = "completed"
                except Exception as exc:
                    error = {"status": "execution_error", "error_type": type(exc).__name__,
                             "error": str(exc), "traceback": traceback.format_exc()}
                    atomic_json(pair_root / "pair_status.json", error)
                    run_manifest["pair_statuses"][pair_name] = "execution_error"
                    print(f"[{pair_name}] execution error: {type(exc).__name__}: {exc}")
                    traceback.print_exc()
                atomic_json(output_root / "run_manifest.json", run_manifest)

            write_csv(output_root / "combined_per_query_results.csv", all_rows)
            combined: list[dict[str, Any]] = []
            for method, window in sorted({(r["method"], r["window_ms"]) for r in all_rows},
                                         key=lambda item: (item[0], str(item[1]))):
                selected = [r for r in all_rows if r["method"] == method and r["window_ms"] == window]
                valid = [r for r in selected if r["groundtruth_valid"]]
                returned = [r for r in valid if r["position_error_m"] != ""]
                p_errors = [float(r["position_error_m"]) for r in returned]
                r_errors = [float(r["rotation_error_deg"]) for r in returned]
                successes = sum(bool(r["success_0p10m_5deg"]) for r in selected)
                combined.append({
                    "method": method, "window_ms": window,
                    "pairs_completed": len({r["map_sequence"] for r in selected}),
                    "planned_queries": len(selected), "groundtruth_valid_queries": len(valid),
                    "invalid_groundtruth_queries": len(selected) - len(valid),
                    "poses_returned_valid_gt": len(returned), "successful_queries": successes,
                    "localization_failures_valid_gt": sum(r["status"] == "localization_failure" for r in selected),
                    "recall_over_valid_gt": successes / len(valid) if valid else "",
                    "median_position_error_m": float(np.median(p_errors)) if p_errors else "",
                    "p95_position_error_m": float(np.percentile(p_errors, 95)) if p_errors else "",
                    "median_rotation_error_deg": float(np.median(r_errors)) if r_errors else "",
                    "p95_rotation_error_deg": float(np.percentile(r_errors, 95)) if r_errors else "",
                })
            write_csv(output_root / "combined_summary.csv", combined)
            run_manifest["status"] = ("completed" if all(v == "completed" for v in run_manifest["pair_statuses"].values())
                                      else "partial")
            run_manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            atomic_json(output_root / "run_manifest.json", run_manifest)
            print(f"Cross-sequence run finished with status {run_manifest['status']}: {output_root}")
    return 0 if run_manifest["status"] == "completed" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-root", type=Path, default=DEFAULT_SEQUENCE_ROOT)
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--alignment-manifest", type=Path, default=DEFAULT_ALIGNMENT_MANIFEST)
    parser.add_argument("--windows-ms", type=float, nargs="+", default=list(REPORT_WINDOWS_MS),
                        help="Trailing event windows; defaults to all report windows")
    parser.add_argument("--query-count", type=int, default=22)
    parser.add_argument("--map-stride", type=int, default=5)
    parser.add_argument("--execute", action="store_true",
                        help="Run GPU processing after every preflight/alignment gate passes; default is preflight only")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = preflight_report(args)
    if args.execute:
        return execute(args, report)
    public_report = {key: value for key, value in report.items() if not key.startswith("_")}
    print(json.dumps(public_report, indent=2, sort_keys=True))
    return 0 if report["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
