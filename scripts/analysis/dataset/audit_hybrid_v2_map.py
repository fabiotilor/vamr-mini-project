#!/usr/bin/env python3
"""Audit the forced-initial-pair hybrid v2 map and input-run isolation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import stat
import re
import sys
import shutil
import tempfile
from contextlib import contextmanager

import h5py
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[3]
sys_path_hloc = str(ROOT / "hloc")
if sys_path_hloc not in sys.path:
    sys.path.insert(0, sys_path_hloc)
from hloc.utils.io import find_pair, get_matches


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


@contextmanager
def open_database_without_mutation(path: Path):
    """Open a temporary SQLite copy because PyCOLMAP may checkpoint on close."""
    path = path.resolve()
    def digest(file_path: Path) -> str:
        hasher = hashlib.sha256()
        with file_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    before = digest(path)
    with tempfile.TemporaryDirectory(prefix="colmap-audit-db-") as temp_name:
        copy = Path(temp_name) / path.name
        shutil.copy2(path, copy)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(path) + suffix)
            if sidecar.is_file():
                shutil.copy2(sidecar, Path(str(copy) + suffix))
        with pycolmap.Database.open(copy) as database:
            yield database
    after = digest(path)
    if after != before:
        raise RuntimeError(f"COLMAP audit unexpectedly modified its source database: {path}")


def _root_snapshot(root: Path) -> dict:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Isolation root does not exist: {root}")
    entries = []
    root_stat = root.lstat()
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        retained_dirs = []
        for name in sorted(dirnames):
            path = current_path / name
            s = path.lstat()
            is_link = stat.S_ISLNK(s.st_mode)
            entries.append([path.relative_to(root).as_posix(), "symlink" if is_link else "directory",
                            s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns,
                            os.readlink(path) if is_link else None])
            if not is_link:
                retained_dirs.append(name)
        dirnames[:] = retained_dirs
        for name in sorted(filenames):
            path = current_path / name
            s = path.lstat()
            is_link = stat.S_ISLNK(s.st_mode)
            entries.append([path.relative_to(root).as_posix(), "symlink" if is_link else "file",
                            s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns,
                            os.readlink(path) if is_link else None])
    entries.sort(key=lambda row: row[0])
    payload = json.dumps(entries, separators=(",", ":"), ensure_ascii=True).encode()
    return {"root": str(root), "entry_count": len(entries),
            "root_identity": [root_stat.st_dev, root_stat.st_ino, root_stat.st_mode,
                              root_stat.st_mtime_ns, root_stat.st_ctime_ns],
            "entries_sha256": hashlib.sha256(payload).hexdigest()}


def capture_isolation_snapshot(roots: dict[str, str], output_root: Path) -> dict:
    output_root = output_root.resolve()
    records = {}
    for label, value in roots.items():
        root = Path(value).expanduser().resolve()
        if root == output_root or root in output_root.parents or output_root in root.parents:
            raise ValueError(f"Hybrid v2 output overlaps protected run root {label}: {root}")
        records[label] = _root_snapshot(root)
    return {"schema_version": 1, "protected_roots": records,
            "hybrid_v2_output_root": str(output_root)}


def validate_isolation_snapshot(snapshot: dict, expected_roots: dict[str, str],
                                output_root: Path) -> None:
    """Require a complete snapshot of the exact protected roots and no self-snapshot."""
    if not isinstance(snapshot, dict) or snapshot.get("schema_version") != 1:
        raise RuntimeError("Missing or unsupported hybrid_v2 isolation snapshot")
    output_root = output_root.resolve()
    if Path(snapshot.get("hybrid_v2_output_root", "")).resolve() != output_root:
        raise RuntimeError("Isolation snapshot does not identify this hybrid_v2 output root")
    records = snapshot.get("protected_roots")
    if not isinstance(records, dict) or set(records) != set(expected_roots):
        raise RuntimeError("Isolation snapshot does not cover exactly the required protected runs")
    for label, configured in expected_roots.items():
        expected = Path(configured).expanduser().resolve()
        record = records[label]
        if not isinstance(record, dict) or Path(record.get("root", "")).resolve() != expected:
            raise RuntimeError(f"Isolation snapshot root mismatch for {label}")
        if expected == output_root or expected in output_root.parents or output_root in expected.parents:
            raise RuntimeError(f"Isolation snapshot includes/overlaps hybrid_v2 output: {expected}")
        if (not isinstance(record.get("entry_count"), int)
                or not isinstance(record.get("entries_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["entries_sha256"])
                or not isinstance(record.get("root_identity"), list)
                or len(record["root_identity"]) != 5):
            raise RuntimeError(f"Isolation snapshot record is malformed for {label}")


def verify_isolation_snapshot(snapshot: dict) -> dict:
    changes = {}
    for label, previous in snapshot["protected_roots"].items():
        current = _root_snapshot(Path(previous["root"]))
        if current != previous:
            changes[label] = {"before": previous, "after": current}
    if changes:
        raise RuntimeError("Protected exhaustive/hybrid_v1 files changed during hybrid_v2: "
                           + json.dumps(changes, sort_keys=True))
    return {label: {"unchanged": True, "entry_count": record["entry_count"],
                    "entries_sha256": record["entries_sha256"]}
            for label, record in snapshot["protected_roots"].items()}


def load_and_verify_isolation_snapshot(snapshot_path: Path, expected_roots: dict[str, str],
                                       output_root: Path) -> dict:
    if not snapshot_path.is_file():
        raise RuntimeError(f"Required hybrid_v2 isolation snapshot is missing: {snapshot_path}")
    try:
        snapshot = read_json(snapshot_path)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Required hybrid_v2 isolation snapshot is unreadable: {snapshot_path}") from exc
    validate_isolation_snapshot(snapshot, expected_roots, output_root)
    return verify_isolation_snapshot(snapshot)


def validate_initial_pair_option_mapping(image_names: tuple[str, str], expected_ids: dict[str, int],
                                         init_image_id1: int, init_image_id2: int) -> None:
    """Enforce config filename order all the way to PyCOLMAP's ordered ID fields."""
    if (len(image_names) != 2 or image_names[0] == image_names[1]
            or set(expected_ids) != set(image_names)
            or int(init_image_id1) != int(expected_ids[image_names[0]])
            or int(init_image_id2) != int(expected_ids[image_names[1]])):
        raise RuntimeError("Saved initialization options do not preserve configured filename order")


def find_initial_pair_log(logged_pairs: list[tuple[int, int, str]],
                          expected_ids: tuple[int, int]) -> tuple[int, int, str] | None:
    """Find COLMAP's initialization record independent of its printed pair order."""
    expected_set = set(map(int, expected_ids))
    if len(expected_set) != 2:
        raise ValueError("Initial pair database IDs must be distinct")
    return next((row for row in logged_pairs if {int(row[0]), int(row[1])} == expected_set), None)


def two_view_geometry_configuration_name(value: object) -> str:
    """Return a PyCOLMAP geometry enum name across enum/int API variants."""
    enum_type = pycolmap.TwoViewGeometryConfiguration
    members = getattr(enum_type, "__members__", {})
    if isinstance(value, bool):
        return f"UNKNOWN({value!r})"
    try:
        numeric_value = int(value)
    except (TypeError, ValueError, OverflowError):
        enum_name = getattr(value, "name", None)
        if isinstance(enum_name, str) and enum_name in members:
            return enum_name
        return f"UNKNOWN({value!r})"
    try:
        if value != numeric_value:
            return f"UNKNOWN({value!r})"
    except Exception:
        return f"UNKNOWN({value!r})"
    for name, member in members.items():
        try:
            if int(member) == numeric_value:
                return name
        except (TypeError, ValueError, OverflowError):
            continue
    return f"UNKNOWN({numeric_value})"


def audit_hybrid_v2_map(run_root: Path, output: Path | None = None) -> dict:
    run_root = run_root.resolve()
    config = read_json(run_root / "run_metadata.json")["config"]
    if config.get("pair_generation") != "hybrid" or not config.get("initial_pair_images"):
        raise RuntimeError("This audit requires a hybrid config with a forced initial pair")
    isolation_path = run_root / "isolation_snapshot.json"
    expected_roots = config.get("isolation_roots", {})
    if set(expected_roots) != {"exhaustive_baseline", "hybrid_v1"}:
        raise RuntimeError("Hybrid v2 config must name the exhaustive baseline and hybrid_v1 isolation roots")
    isolation = load_and_verify_isolation_snapshot(isolation_path, expected_roots, run_root)
    initial_names = tuple(config["initial_pair_images"])
    if len(initial_names) != 2 or initial_names[0] == initial_names[1]:
        raise RuntimeError("initial_pair_images must contain two distinct image names")
    references = [row["image"] for row in csv.DictReader((run_root / "reference_selection.csv").open())]
    if len(references) != len(set(references)) or not set(initial_names) <= set(references):
        raise RuntimeError("Forced pair is not contained in the unique selected reference set")
    pair_path = run_root / "map/map_pairs.txt"
    pair_rows = [tuple(line.split()) for line in pair_path.read_text().splitlines() if line.strip()]
    pair_set = set(pair_rows)
    order = {name: index for index, name in enumerate(references)}
    expected_pair = (initial_names if order[initial_names[0]] < order[initial_names[1]]
                     else (initial_names[1], initial_names[0]))
    if expected_pair not in pair_set:
        raise RuntimeError(f"Required additional pair is missing from map_pairs.txt: {expected_pair}")
    if len(pair_rows) != len(pair_set) or any(order[a] >= order[b] for a, b in pair_rows):
        raise RuntimeError("Map pair list contains duplicates or noncanonical pair ordering")

    pair_stats = read_json(run_root / "map/pair_generation_statistics.json")
    possible = len(references) * (len(references) - 1) // 2
    reduction = 100.0 * (1.0 - len(pair_rows) / possible) if possible else 0.0
    if (pair_stats.get("final_unique_pairs") != len(pair_rows)
            or pair_stats.get("exhaustive_possible_pairs") != possible
            or not np.isclose(pair_stats.get("candidate_reduction_percent", -1), reduction, atol=1e-9)
            or pair_stats.get("forced_pairs") != 1
            or pair_stats.get("additional_pairs") != [list(initial_names)]):
        raise RuntimeError("Pair-generation statistics disagree with the saved candidate list")

    feature_path = run_root / "map/map_superpoint.h5"
    matches_path = run_root / "map/map_matches_lightglue.h5"
    with h5py.File(feature_path, "r") as features, h5py.File(matches_path, "r") as match_file:
        key, _ = find_pair(match_file, *initial_names)
        if key not in match_file or "matches0" not in match_file[key]:
            raise RuntimeError("LightGlue match group for forced pair is missing")
        match_array = get_matches(matches_path, *initial_names)[0]
        if len(match_array) < 1:
            raise RuntimeError("LightGlue produced no matches for the forced initialization pair")
        counts = {name: int(features[name]["keypoints"].shape[0]) for name in initial_names}
        if (match_array[:, 0].max() >= counts[initial_names[0]]
                or match_array[:, 1].max() >= counts[initial_names[1]]):
            raise RuntimeError("Forced-pair LightGlue indices exceed the saved SuperPoint keypoint arrays")

    init_record_path = run_root / "map/initialization_options.json"
    init_record = read_json(init_record_path)
    database_path = run_root / "map/reconstruction/database.db"
    with open_database_without_mutation(database_path) as database:
        ids = {image.name: int(image.image_id) for image in database.read_all_images()}
        if not set(initial_names) <= set(ids):
            raise RuntimeError("Forced pair names are absent from the hybrid COLMAP database")
        expected_ids = {name: ids[name] for name in initial_names}
        geometry = database.read_two_view_geometry(expected_ids[initial_names[0]], expected_ids[initial_names[1]])
        inlier_count = len(geometry.inlier_matches)
        geometry_config = geometry.config
    recorded = init_record.get("initial_pair", {})
    option_pair = init_record.get("pipeline_options", {})
    if (recorded.get("image_names") != list(initial_names)
            or recorded.get("database_image_ids") != expected_ids
            or init_record.get("option_container") != "pycolmap.IncrementalPipelineOptions"
            or init_record.get("database_created_fresh_and_pair_reverified") is not True):
        raise RuntimeError("Saved initialization options do not match the hybrid database name-to-ID mapping")
    validate_initial_pair_option_mapping(initial_names, expected_ids,
        option_pair.get("init_image_id1", -1), option_pair.get("init_image_id2", -1))
    mapper_min_inliers = int(init_record["pipeline_options"]["mapper_init_min_num_inliers"])
    pycolmap_min_inliers = int(pycolmap.IncrementalMapperOptions().init_min_num_inliers)
    if mapper_min_inliers != pycolmap_min_inliers:
        raise RuntimeError("Saved initialization threshold differs from the active PyCOLMAP mapper default")
    geometry_config_name = two_view_geometry_configuration_name(geometry_config)
    if (geometry_config_name != "CALIBRATED"
            or inlier_count < mapper_min_inliers):
        raise RuntimeError("COLMAP did not verify the forced pair with enough calibrated inliers "
                           f"({geometry_config_name}, {inlier_count}; minimum {mapper_min_inliers})")

    expected_mapper_settings = {"num_threads": 8, "min_num_matches": 15,
        "multiple_models": False, "max_num_models": 1,
        "random_seed": int(config.get("mapper_seed", 42)),
        "ba_refine_focal_length": False, "ba_refine_principal_point": False,
        "ba_refine_extra_params": False}
    saved_pipeline = init_record["pipeline_options"]
    if any(saved_pipeline.get(key) != value for key, value in expected_mapper_settings.items()):
        raise RuntimeError("Hybrid v2 mapper settings differ from the validated hybrid v1 settings")

    log_paths = sorted((run_root / "map/reconstruction").glob("colmap.LOG.*"), key=lambda p: p.stat().st_mtime_ns)
    init_pattern = re.compile(r"Registering initial image pair #(\d+) and #(\d+)")
    logged_pairs = []
    for log_path in log_paths:
        for line in log_path.read_text(errors="replace").splitlines():
            found = init_pattern.search(line)
            if found:
                logged_pairs.append((int(found.group(1)), int(found.group(2)), str(log_path)))
    expected_id_pair = (expected_ids[initial_names[0]], expected_ids[initial_names[1]])
    matching_entry = find_initial_pair_log(logged_pairs, expected_id_pair)
    if matching_entry is None:
        raise RuntimeError(f"COLMAP log does not confirm the forced initial pair IDs {expected_id_pair}")
    logged_first, logged_second, matching_log = matching_entry
    reconstruction = pycolmap.Reconstruction(str(run_root / "map/reconstruction"))
    registered_names = {image.name for image in reconstruction.images.values()}
    if not set(initial_names) <= registered_names:
        raise RuntimeError("COLMAP reconstruction does not contain both forced initial images")
    map_stats = read_json(run_root / "map/map_statistics.json")
    if (map_stats.get("registered_reference_images") != len(registered_names)
            or map_stats.get("points3D") != reconstruction.num_points3D()):
        raise RuntimeError("Saved v2 map statistics disagree with the COLMAP reconstruction")
    minimum_registered = int(config.get("map_min_registered_images", 30))
    if len(registered_names) < minimum_registered or reconstruction.num_points3D() == 0:
        raise RuntimeError("Hybrid v2 map fails configured minimum registration/points: "
                           f"{len(registered_names)} registered (minimum {minimum_registered}), "
                           f"{reconstruction.num_points3D()} points")
    report = {"status": "passed", "sequence": config["sequence"],
        "candidate_pair_count": len(pair_rows), "exhaustive_possible_pairs": possible,
        "candidate_reduction_percent": reduction,
        "additional_pair": {"image_names": list(initial_names), "canonical_pair": list(expected_pair),
            "present": True, "lightglue_matches": int(len(match_array)),
            "colmap_verified_inliers": inlier_count, "geometry_configuration": geometry_config_name},
        "database_image_ids": expected_ids,
        "initial_pair_used_by_colmap": {"image_ids": list(expected_id_pair),
            "image_names": list(initial_names), "configuration_order_preserved": True,
            "logged_image_ids": [logged_first, logged_second],
            "matching_log": matching_log, "both_registered": True},
        "registered_reference_images": len(registered_names),
        "minimum_registered_images": minimum_registered,
        "minimum_registration_passed": True,
        "pipeline_options": init_record["pipeline_options"],
        "protected_runs_unchanged": isolation,
        "baseline_geometry_or_matches_copied": False,
        "database_created_fresh_and_pair_reverified": True}
    output = output or (run_root / "map/hybrid_v2_audit.json")
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_hybrid_v2_map(args.run_root, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
