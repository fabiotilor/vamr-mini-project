#!/usr/bin/env python3
"""Resumable single-sequence WP1/WP2 evaluation on one shared RGB map.

Run one stage at a time with a versioned config. The final GT stage uses an explicit released-GT camera-frame assumption
(rgb_cam0 or event_cam1) and reports invalid queries explicitly;
mapping and localization can complete even when GT evaluation is unavailable.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile

import h5py
import numpy as np
import pycolmap
import torch
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "hloc"))
sys.path.insert(0, str(ROOT / "scripts/analysis"))
from hloc import extract_features, localize_sfm, match_features, pairs_from_exhaustive, pairs_from_retrieval, reconstruction
from ground_truth import (GroundTruth, GroundTruthError, event_pose_to_rgb,
                          load_official_T_E_R, rgb_pose_to_event,
                          summarize_pose_errors)
from hybrid_pairs import generate_pairs, normalize_additional_pairs, validate_netvlad_file
from hybrid_initialization import InitializationThresholds, rank_fresh_database_candidates
from audit_hybrid_v2_map import (audit_hybrid_v2_map, capture_isolation_snapshot,
                                 two_view_geometry_configuration_name,
                                 validate_isolation_snapshot, verify_isolation_snapshot,
                                 open_database_without_mutation)
from audit_hybrid_auto_map import audit_hybrid_auto_map
from hloc.utils.io import find_pair

WIDTH, HEIGHT = 640, 480
WINDOW_US = 10_000
TAU_US = 5_000


def event_window_bounds(timestamp_us: int, duration_ms: float, alignment: str) -> tuple[int, int]:
    """Return a half-open event interval; centered remains the historical default."""
    duration_us = int(round(float(duration_ms) * 1000))
    if duration_us <= 0:
        raise ValueError("event window duration must be positive")
    if alignment == "trailing":
        return int(timestamp_us) - duration_us, int(timestamp_us)
    if alignment == "centered":
        left = duration_us // 2
        return int(timestamp_us) - left, int(timestamp_us) + duration_us - left
    raise ValueError("event_window_alignment must be 'centered' or 'trailing'")


def normalize_event_window_config(config: dict) -> dict:
    """Apply current defaults while retaining explicit historical centered runs."""
    config.setdefault("event_window_alignment", "trailing")
    config.setdefault("event_window_ms", 10)
    if config["event_window_alignment"] not in ("centered", "trailing"):
        raise ValueError("event_window_alignment must be 'centered' or 'trailing'")
    if float(config["event_window_ms"]) <= 0:
        raise ValueError("event_window_ms must be positive")
    return config


def apply_query_window_metadata(prepared: dict, config: dict) -> dict:
    """Update temporal bounds without changing the prepared query selection."""
    alignment = config.get("event_window_alignment", "trailing")
    duration_ms = config.get("event_window_ms", 10)
    for query in prepared.get("query_windows", []):
        start, end = event_window_bounds(int(query["timestamp_us"]), duration_ms, alignment)
        query["window_start_us"] = start
        query["window_end_us_exclusive"] = end
        query["window_alignment"] = alignment
        query["window_duration_ms"] = duration_ms
    prepared["window_alignment"] = alignment
    prepared["window_duration_ms"] = duration_ms
    return prepared


def saved_window_alignment(config: dict) -> str:
    """Legacy run metadata predates the field and therefore means centered."""
    alignment = config.get("event_window_alignment", "centered")
    if alignment not in ("centered", "trailing"):
        raise ValueError(f"Unsupported saved event window alignment: {alignment!r}")
    return alignment
# The known pre-fix runner revision used by the active dataset batch. Resume
# compatibility is limited to the exact optional GT alignment error and an
# independently validated saved map; arbitrary code changes use a fresh root.
ALIGNMENT_FAILURE_RUNNER_SHA256 = "5b64d45c87fa3fd612214751f1b53d82b9d6c0b53106af0a5ef699696ee91f67"
# Runner revision that created the already completed hybrid prepare artifacts
# before the narrowly scoped legacy-feature-manifest validation fix.
HYBRID_PREPARE_COMPAT_RUNNER_SHA256 = "1282e228cc20ecf4f7e0768dbe0de00db7df9efc4700ef5d277a12b0aab48966"
# Exact runner recorded by the interrupted v2 run that expanded its one
# configured pair into character tuples during pair generation.
HYBRID_V2_PAIR_FAILURE_RUNNER_SHA256 = "278e857ab6c87919858a8554ad8c37727d413de9d5a5f51e27cada55139ebd67"
# Runner revision that reached the geometry-configuration serialization failure
# after LightGlue and COLMAP verification completed in the active v2 run.
HYBRID_V2_GEOMETRY_SERIALIZATION_FAILURE_RUNNER_SHA256 = "0016508703381a194e90203453140e00d09d1dd4782d7b82e7c69122e45b0a01"
# Runner hash recorded by the successful 02 hybrid_v2 map before post-map
# evaluation was added; accepted only after the same artifact and audit checks.
HYBRID_V2_COMPLETED_MAP_RUNNER_SHA256 = "47bea3cafc997e14bdca0a527de1b8628b350b300dcf914357bf88bc5c23286c"
# Exact subject 03 exhaustive baseline whose legacy map manifest omitted the
# SuperPoint HDF5 despite the completed artifact being present and auditable.
SUBJECT_03_LEGACY_FEATURE_BASELINE = Path(
    "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/03_rocket_earth_dark/matched_v1")
SUBJECT_03_LEGACY_FEATURE_CONFIG_SHA256 = "9fcb056b3ea4b3f9fb318c756c5de646e3b47bdeae52f6d3c85fd602f696ce6b"
SUBJECT_03_LEGACY_FEATURE_RUNNER_SHA256 = ALIGNMENT_FAILURE_RUNNER_SHA256
SUBJECT_03_LEGACY_FEATURE_AUDIT = SUBJECT_03_LEGACY_FEATURE_BASELINE / "report/protocol_validation.json"
# Exact runner that performed the already-recorded subject 04 alignment
# migration before optional pair-generation manifest outputs were fixed.
SUBJECT_04_PRE_PAIR_METADATA_FIX_RUNNER_SHA256 = (
    "871d27e9db3f52d2b5c2ec78bdc69744c70ceb26e44d7cff010f2b2f0fb30f1a")
SUBJECT_04_ALIGNMENT_MIGRATION_RUN = Path(
    "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/04_floor_loop/matched_v1")
# Exact subject 00 hybrid_auto_v2 run that completed COLMAP but failed while
# recording its map manifest because fresh SuperPoint extraction was mistaken
# for the reusable-feature branch.
SUBJECT_00_AUTO_MAP_MANIFEST_RUN = Path(
    "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/00_peanuts_dark/hybrid_auto_v2")
SUBJECT_00_AUTO_MAP_MANIFEST_OLD_RUNNER_SHA256 = (
    "27a39c39c8138a11f13b3db3694bfef6c3bb0989725392090cc1e85e98e85d37")
SUBJECT_00_AUTO_MAP_MANIFEST_OLD_FINGERPRINT = (
    "9f1c8deede9bcd2e5dc09bfee72501a4805f434fed1de4350e3edb30adf85fae")
SUBJECT_04_FINALIZE_COMPAT_RUN = SUBJECT_04_ALIGNMENT_MIGRATION_RUN
SUBJECT_04_FINALIZE_COMPAT_RUNNER_SHA256 = (
    "27a39c39c8138a11f13b3db3694bfef6c3bb0989725392090cc1e85e98e85d37")
SUBJECT_04_FINALIZE_COMPAT_FINGERPRINT = (
    "9e4a1b1411e5fdae63328e552c3f97eb74d8ef85927cf27a1ab933f8317fb143")
SUBJECT_04_PRE_ALIGNMENT_FINGERPRINT = (
    "e1e929d4f59f917754bc560fbc1e3da4bf3755e05a0401967074453c1bbcc8b1")
SUBJECT_04_POST_ALIGNMENT_PRE_PAIR_FINGERPRINT = (
    "b4f40aebd4c1dacd0a364fec95ef9fe4c5f282a5e433e1f6bce1f481016196e7")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _validate_stage_record(out: Path, stage: str, expected_fingerprint: str) -> None:
    """Verify a saved stage record and its files before compatibility migration."""
    record_path = out / "stage_state" / f"{stage}.json"
    if not record_path.is_file():
        raise RuntimeError(f"Cannot resume existing map: missing {stage} stage record")
    record = json.loads(record_path.read_text())
    if record.get("stage") != stage or record.get("config_sha256") != expected_fingerprint:
        raise RuntimeError(f"Cannot resume existing map: invalid {stage} stage fingerprint")
    if not record.get("outputs"):
        raise RuntimeError(f"Cannot resume existing map: empty {stage} stage record")
    for item in record["outputs"]:
        path = out / item["path"]
        if not path.is_file() or path.stat().st_size != item.get("size_bytes"):
            raise RuntimeError(f"Cannot resume existing map: missing/changed {stage} artifact {item.get('path')}")
        if item.get("sha256") and _sha256(path) != item["sha256"]:
            raise RuntimeError(f"Cannot resume existing map: checksum mismatch for {item.get('path')}")


def _validate_reuse_audit(audit: dict, expected_queries: int) -> str:
    """Validate modern or recognized legacy full-protocol audit evidence."""
    if audit.get("status") != "passed":
        raise RuntimeError("Prepared baseline protocol audit did not pass")
    scope = audit.get("audit_scope")
    if scope == "prepare_split":
        if audit.get("query_count") != expected_queries:
            raise RuntimeError("Prepared baseline split audit has a different query count")
        required = ("reference_count", "query_timestamps_us", "query_selection_sha256",
                    "reference_selection_sha256", "camera_calibration", "map_stage_started")
        if any(key not in audit for key in required) or audit.get("map_stage_started") is not False:
            raise RuntimeError("Prepared baseline split audit is missing required prepare-split evidence")
        return "prepare_split"
    if scope == "full_protocol":
        _validate_full_protocol_audit_evidence(audit, expected_queries, modern=True)
        return "full_protocol"
    if scope is None:
        _validate_full_protocol_audit_evidence(audit, expected_queries)
        return "legacy_full_protocol"
    raise RuntimeError(f"Unsupported baseline audit_scope: {scope!r}")


def _validate_full_protocol_audit_evidence(audit: dict, expected_queries: int,
                                           modern: bool = False) -> None:
    methods_expected = {"WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID"}
    methods = audit.get("methods")
    if (audit.get("query_count") != expected_queries or not isinstance(methods, dict)
            or set(methods) != methods_expected):
        raise RuntimeError("Full-protocol audit has an invalid query count or method set")
    for name, row in methods.items():
        if (row.get("queries") != expected_queries or row.get("poses_returned") != expected_queries
                or row.get("return_rate") != 1.0):
            raise RuntimeError(f"Full-protocol audit has incomplete localization returns for {name}")
    pair_evidence = audit.get("map_pair_generation")
    exhaustive_recorded = (isinstance(pair_evidence, dict)
        and pair_evidence.get("strategy") == "exhaustive"
        and isinstance(pair_evidence.get("final_unique_pairs"), int)
        and pair_evidence.get("final_unique_pairs") > 0)
    # Legacy schema records exhaustive verification at the per-query/method level.
    if not exhaustive_recorded:
        exhaustive_recorded = (audit.get("all_queries_exhaustively_paired_to_every_registered_reference") is True
            and all(row.get("exhaustive_pairs_validated", 0) > 0 for row in methods.values()))
    if not exhaustive_recorded:
        raise RuntimeError("Full-protocol audit lacks exhaustive map/query pair validation evidence")
    if modern and (not isinstance(pair_evidence, dict)
            or pair_evidence.get("strategy") != "exhaustive"
            or not isinstance(audit.get("map_statistics"), dict)):
        raise RuntimeError("Modern full-protocol audit lacks scoped pair-generation or map-statistics evidence")
    stats = audit.get("map_statistics")
    legacy_stats_present = (isinstance(audit.get("registered_reference_count"), int)
        and audit.get("registered_reference_count") > 0
        and isinstance(audit.get("selected_reference_count"), int)
        and audit.get("selected_reference_count") >= audit.get("registered_reference_count")
        and isinstance(audit.get("map_points3D"), int) and audit.get("map_points3D") > 0)
    modern_stats_present = (isinstance(stats, dict)
        and isinstance(stats.get("registered_reference_images"), int)
        and stats.get("registered_reference_images") > 0
        and isinstance(stats.get("points3D"), int) and stats.get("points3D") > 0)
    if modern and not modern_stats_present:
        raise RuntimeError("Modern full-protocol audit lacks valid map statistics")
    if not (legacy_stats_present or modern_stats_present):
        raise RuntimeError("Full-protocol audit lacks valid map statistics or registered-reference count")
    if audit.get("registered_query_overlap") != 0:
        raise RuntimeError("Full-protocol audit reports query/reference overlap")
    withheld = audit.get("gt_accuracy_and_recall", audit.get("ground_truth_pose_accuracy"))
    if not isinstance(withheld, str) or "withheld" not in withheld.lower():
        raise RuntimeError("Full-protocol audit does not explicitly withhold GT accuracy")


def _validate_reusable_map_inputs(out: Path, prepared: dict,
                                  expected_registered: set[str] | None = None) -> dict:
    """Validate saved COLMAP, feature, pair, and LightGlue outputs read-only."""
    ref_names = [row["image"] for row in csv.DictReader((out / "reference_selection.csv").open())]
    if len(ref_names) < 3 or len(set(ref_names)) != len(ref_names):
        raise RuntimeError("Saved reference list is empty or contains duplicate names")
    query_names = {row["query"] for row in prepared.get("query_windows", [])}
    if query_names & set(ref_names):
        raise RuntimeError("Saved reference list overlaps the held-out query set")

    map_dir = out / "map"
    feature_path = map_dir / "map_superpoint.h5"
    pair_path = map_dir / "map_pairs.txt"
    match_path = map_dir / "map_matches_lightglue.h5"
    reconstruction_dir = map_dir / "reconstruction"
    required = [feature_path, pair_path, match_path, reconstruction_dir / "database.db",
                reconstruction_dir / "cameras.bin", reconstruction_dir / "images.bin",
                reconstruction_dir / "points3D.bin", map_dir / "registered_reference_images.txt",
                map_dir / "map_statistics.json"]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Saved map artifact is missing or empty: {path}")

    with h5py.File(feature_path, "r") as features:
        feature_names = set(features.keys())
        if feature_names != set(ref_names):
            raise RuntimeError("Saved SuperPoint groups do not exactly cover selected references")
        for name in ref_names:
            group = features[name]
            if not {"keypoints", "descriptors", "scores", "image_size"} <= set(group.keys()):
                raise RuntimeError(f"Saved SuperPoint group is incomplete: {name}")
            keypoints, descriptors = group["keypoints"], group["descriptors"]
            scores, image_size = group["scores"], group["image_size"]
            if (keypoints.ndim != 2 or keypoints.shape[1] != 2
                    or descriptors.shape != (256, keypoints.shape[0])
                    or scores.shape != (keypoints.shape[0],) or image_size.shape != (2,)
                    or keypoints.shape[0] < 1):
                raise RuntimeError(f"Saved SuperPoint group has incompatible shapes: {name}")

    pair_stats_path = map_dir / "pair_generation_statistics.json"
    pair_stats = json.loads(pair_stats_path.read_text()) if pair_stats_path.is_file() else {"strategy": "exhaustive"}
    expected_pairs = int(pair_stats.get("final_unique_pairs", len(ref_names) * (len(ref_names) - 1) // 2))
    pair_rows = [tuple(line.split()) for line in pair_path.read_text().splitlines() if line.strip()]
    if (len(pair_rows) != expected_pairs or len(set(pair_rows)) != expected_pairs
            or any(len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(ref_names) for pair in pair_rows)):
        raise RuntimeError("Saved map pair list has invalid, duplicate, or out-of-reference pairs")
    order = {name: i for i, name in enumerate(ref_names)}
    if pair_stats.get("strategy", "exhaustive") == "exhaustive":
        expected_rows = [(ref_names[i], ref_names[j]) for i in range(len(ref_names)) for j in range(i + 1, len(ref_names))]
        if pair_rows != expected_rows:
            raise RuntimeError("Saved exhaustive map pair list differs from selected reference order")
    elif pair_stats.get("strategy") == "hybrid":
        if pair_rows != sorted(pair_rows, key=lambda pair: (order[pair[0]], order[pair[1]])):
            raise RuntimeError("Saved hybrid map pairs are not deterministically ordered")
    else:
        raise RuntimeError(f"Unknown saved pair strategy: {pair_stats.get('strategy')}")

    with h5py.File(match_path, "r") as matches:
        match_groups = set(matches.keys())
        if not match_groups <= set(ref_names):
            raise RuntimeError("Saved LightGlue file has an unexpected pair-group structure")
        match_pair_count = sum(len(matches[name]) for name in match_groups)
        if match_pair_count != expected_pairs:
            raise RuntimeError(f"Saved LightGlue pair count {match_pair_count} != expected {expected_pairs}")

    rec = pycolmap.Reconstruction(str(reconstruction_dir))
    registered = {image.name for image in rec.images.values()}
    listed = {line.strip() for line in (map_dir / "registered_reference_images.txt").read_text().splitlines() if line.strip()}
    if not registered or registered != listed or not registered <= set(ref_names):
        raise RuntimeError("Saved registered-reference list disagrees with the COLMAP reconstruction")
    if registered & query_names:
        raise RuntimeError("Saved COLMAP reconstruction contains a held-out query")
    if expected_registered is not None and registered != expected_registered:
        raise RuntimeError("Saved reconstruction registered-reference set changed")
    if rec.num_points3D() < 1:
        raise RuntimeError("Saved COLMAP reconstruction has no 3D points")
    stats = json.loads((map_dir / "map_statistics.json").read_text())
    if (stats.get("registered_reference_images") != len(registered)
            or stats.get("input_reference_images") != len(ref_names)
            or stats.get("points3D") != rec.num_points3D()
            or stats.get("registered_query_overlap") != 0):
        raise RuntimeError("Saved map statistics disagree with the reconstruction or query split")

    return {"reference_count": len(ref_names), "registered_reference_count": len(registered),
            "points3D": rec.num_points3D(), "map_pair_count": expected_pairs,
            "feature_file": str(feature_path), "feature_bytes": feature_path.stat().st_size,
            "pair_file": str(pair_path), "pair_bytes": pair_path.stat().st_size,
            "match_file": str(match_path), "match_bytes": match_path.stat().st_size,
            "matching_pairs_validated": match_pair_count,
            "reconstruction_reused": True, "features_reused": True, "matches_reused": True}


def _hybrid_map_additional_outputs(config: dict, stage: Path) -> list[Path]:
    """Return hybrid artifacts whose production is required by this config branch."""
    if config.get("pair_generation", "exhaustive") != "hybrid":
        return []
    outputs = [stage / "map_netvlad.h5"]
    if config.get("reuse_superpoint_features_from"):
        outputs.append(stage / "superpoint_reuse_validation.json")
    return outputs


def _validate_interrupted_hybrid_auto_map(out: Path, config: dict, prepared: dict) -> dict:
    """Validate saved hybrid-auto inputs, database, reconstruction and audit without rerunning them."""
    if (config.get("pair_generation") != "hybrid"
            or config.get("initial_pair_strategy") != "automatic_verified_geometry"
            or config.get("reuse_superpoint_features_from")):
        raise RuntimeError("Interrupted-map recovery only supports fresh-feature hybrid-auto runs")
    stage = out / "map"
    references = [row["image"] for row in csv.DictReader((out / "reference_selection.csv").open())]
    features_path = stage / "map_superpoint.h5"
    if features_path.is_symlink():
        raise RuntimeError("Fresh-feature hybrid config unexpectedly has a SuperPoint feature symlink")
    info = _validate_reusable_map_inputs(out, prepared)

    pair_stats = json.loads((stage / "pair_generation_statistics.json").read_text())
    metadata_stats = json.loads((stage / "pair_generation_metadata.json").read_text())
    if pair_stats != metadata_stats:
        raise RuntimeError("Pair-generation metadata and statistics disagree")
    expected_pairs = len(references) * (len(references) - 1) // 2
    if (pair_stats.get("strategy") != "hybrid"
            or pair_stats.get("reference_images") != len(references)
            or pair_stats.get("exhaustive_possible_pairs") != expected_pairs
            or pair_stats.get("temporal_neighbors") != int(config.get("temporal_neighbors", 10))
            or pair_stats.get("retrieval_top_k") != int(config.get("retrieval_top_k", 20))
            or pair_stats.get("superpoint_features_reused") is not False):
        raise RuntimeError("Saved pair-generation evidence does not match the current hybrid config")
    validate_netvlad_file(stage / "map_netvlad.h5", references)

    pair_rows = [tuple(line.split()) for line in (stage / "map_pairs.txt").read_text().splitlines()
                 if line.strip()]
    with h5py.File(features_path, "r") as features, h5py.File(
            stage / "map_matches_lightglue.h5", "r") as matches:
        for first, second in pair_rows:
            key, reverse = find_pair(matches, first, second)
            if key not in matches or "matches0" not in matches[key]:
                raise RuntimeError(f"Saved LightGlue file lacks pair {first}, {second}")
            match0 = matches[key]["matches0"]
            if match0.ndim != 1 or not np.issubdtype(match0.dtype, np.integer):
                raise RuntimeError(f"Saved LightGlue indices have an invalid shape or type: {first}, {second}")
            if "matching_scores0" in matches[key] and matches[key]["matching_scores0"].shape != match0.shape:
                raise RuntimeError(f"Saved LightGlue scores do not align with matches: {first}, {second}")
            if reverse:
                source_count = int(features[second]["keypoints"].shape[0])
                target_count = int(features[first]["keypoints"].shape[0])
            else:
                source_count = int(features[first]["keypoints"].shape[0])
                target_count = int(features[second]["keypoints"].shape[0])
            valid = match0[:]
            valid = valid[valid >= 0]
            if (len(valid) and (int(valid.max()) >= target_count
                                or len(np.unique(valid)) != len(valid))):
                raise RuntimeError(f"Saved LightGlue indices exceed SuperPoint features: {first}, {second}")
            if match0.shape[0] != source_count:
                raise RuntimeError(f"Saved LightGlue source indices disagree with SuperPoint features: {first}, {second}")

    database_path = stage / "reconstruction/database.db"
    with sqlite3.connect(f"file:{database_path.resolve()}?mode=ro&immutable=1", uri=True) as database:
        database.execute("PRAGMA query_only=ON")
        database_names = {row[0] for row in database.execute("SELECT name FROM images")}
    if database_names != set(references):
        raise RuntimeError("Saved hybrid COLMAP database image set differs from selected references")
    with open_database_without_mutation(database_path) as database:
        database_names = {image.name for image in database.read_all_images()}
    if database_names != set(references):
        raise RuntimeError("Saved COLMAP database image set differs from selected references")
    for required in ("rigs.bin", "frames.bin"):
        path = stage / "reconstruction" / required
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Saved COLMAP reconstruction is missing required artifact: {path}")

    # Audit into /tmp so an existing derived audit is never rewritten during
    # recovery. If absent, persist only the newly validated report.
    audit_path = stage / "hybrid_auto_initialization_audit.json"
    with tempfile.TemporaryDirectory(prefix="hybrid-auto-map-audit-") as temp_dir:
        generated = audit_hybrid_auto_map(out, Path(temp_dir) / "audit.json")
    if audit_path.is_file():
        if json.loads(audit_path.read_text()) != generated:
            raise RuntimeError("Existing automatic-initialization audit differs from fresh read-only validation")
    else:
        _write_json(audit_path, generated)
    return {**info, "features_reused": False, "hybrid_pair_parameters_validated": True,
            "netvlad_descriptors_validated": len(references),
            "lightglue_match_groups_validated": len(pair_rows),
            "database_images_validated": len(database_names),
            "automatic_initialization_audit": "passed"}


def _migrate_subject00_auto_map_manifest_failure(out: Path, config: dict, fingerprint: str,
                                                   old_metadata: dict) -> bool:
    """Retain only the exact completed subject 00 hybrid map after the manifest bug."""
    software = old_metadata.get("software", {})
    old_fingerprint = old_metadata.get("config_sha256")
    if (config.get("sequence") != "00_peanuts_dark"
            or out.resolve() != SUBJECT_00_AUTO_MAP_MANIFEST_RUN.resolve()
            or software.get("runner_sha256") != SUBJECT_00_AUTO_MAP_MANIFEST_OLD_RUNNER_SHA256
            or old_fingerprint != SUBJECT_00_AUTO_MAP_MANIFEST_OLD_FINGERPRINT
            or old_metadata.get("config") != config
            or config.get("pair_generation") != "hybrid"
            or config.get("initial_pair_strategy") != "automatic_verified_geometry"
            or config.get("reuse_superpoint_features_from")
            or (out / "stage_state/map.json").exists()):
        return False
    hloc_revision = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                                   check=False, capture_output=True, text=True).stdout.strip()
    if software.get("hloc_revision") != hloc_revision:
        return False
    _validate_stage_record(out, "prepare", old_fingerprint)
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    if prepared.get("config_sha256") != old_fingerprint:
        raise RuntimeError("Subject 00 prepare artifact fingerprint differs from the interrupted run")
    _validate_subject00_prepared_reuse(out, config, prepared, old_fingerprint)
    map_info = _validate_interrupted_hybrid_auto_map(out, config, prepared)

    # Keep byte-for-byte copies of the old run identity and prepare bookkeeping
    # before advancing their runner fingerprint for safe resume.
    for source, backup in (
            (out / "run_metadata.json", out / "run_metadata_pre_map_manifest_recovery.json"),
            (out / "prepared_sequence.json", out / "prepared_sequence_pre_map_manifest_recovery.json"),
            (out / "stage_state/prepare.json",
             out / "stage_state/prepare_pre_map_manifest_recovery.json")):
        if not backup.exists():
            backup.write_bytes(source.read_bytes())

    prepared["config_sha256"] = fingerprint
    _write_json(out / "prepared_sequence.json", prepared)
    previous_prepare = json.loads((out / "stage_state/prepare.json").read_text())
    prepare_outputs = [out / item["path"] for item in previous_prepare["outputs"]]
    _mark_stage(out, "prepare", fingerprint, prepare_outputs,
                {**previous_prepare.get("details", {}),
                 "compatibility_fingerprint_advanced": True,
                 "previous_completed_utc": previous_prepare.get("completed_utc")})
    migrated_metadata = dict(old_metadata)
    migrated_metadata["config_sha256"] = fingerprint
    migrated_software = dict(software)
    migrated_software["runner_sha256"] = _sha256(Path(__file__).resolve())
    migrated_metadata["software"] = migrated_software
    _write_json(out / "run_metadata.json", migrated_metadata)
    _write_json(out / "runner_compatibility_migration_map_manifest.json", {
        "status": "validated_and_migrated", "sequence": config["sequence"],
        "reason": "fresh SuperPoint hybrid-auto runs do not produce reusable-feature validation records; "
                  "saved map inputs were independently revalidated before map-stage recovery",
        "old_runner_sha256": software["runner_sha256"],
        "new_runner_sha256": migrated_software["runner_sha256"],
        "old_config_sha256": old_fingerprint, "new_config_sha256": fingerprint,
        "map_stage_started": True, "map_rebuilt": False,
        "map_inputs": map_info})
    return True


def _validate_subject00_prepared_reuse(out: Path, config: dict, prepared: dict,
                                      expected_fingerprint: str) -> None:
    """Recheck the audited baseline split and protocol before compatibility migration."""
    baseline = Path(config["reuse_prepared_from"]).expanduser().resolve()
    baseline_metadata = json.loads((baseline / "run_metadata.json").read_text())
    baseline_config = baseline_metadata.get("config", {})
    compatible = ("sequence", "data_root", "camera_calibration_zip", "camera_calibration_sha256",
                  "query_count", "map_stride", "event_window_ms", "time_surface_tau_ms",
                  "ransac_threshold_px", "success_position_m", "success_rotation_deg",
                  "map_min_registered_images")
    if (baseline_metadata.get("sequence") != config.get("sequence")
            or any(baseline_config.get(key) != config.get(key) for key in compatible)):
        raise RuntimeError("Subject 00 prepared baseline protocol differs from hybrid config")
    baseline_fingerprint = baseline_metadata.get("config_sha256")
    _validate_stage_record(baseline, "prepare", baseline_fingerprint)
    data = Path(config["data_root"]).expanduser().resolve()
    _verify_prepare_sources(config, data, baseline)
    _verify_prepare_sources(config, data, out)
    for name in ("query_selection.csv", "reference_selection.csv", "camera_calibration_resolved.json"):
        if (baseline / name).read_bytes() != (out / name).read_bytes():
            raise RuntimeError(f"Subject 00 hybrid prepared artifact differs from its baseline: {name}")
    audit_path = Path(config["reuse_prepared_audit_output"]).expanduser().resolve()
    if not audit_path.is_file():
        raise RuntimeError(f"Subject 00 prepared-baseline audit is missing: {audit_path}")
    audit = json.loads(audit_path.read_text())
    scope = _validate_reuse_audit(audit, int(config["query_count"]))
    state = json.loads((out / "stage_state/prepare.json").read_text())
    details = state.get("details", {})
    if (details.get("baseline_audit_scope_validated_as") != scope
            or Path(details.get("reused_from_audited_run", "")).resolve() != baseline
            or len(prepared.get("query_windows", [])) != int(config["query_count"])
            or audit.get("query_frames") != [int(row["frame"]) for row in prepared["query_windows"]]
            or audit.get("selected_reference_count") != len(list(csv.DictReader(
                (out / "reference_selection.csv").open())))):
        raise RuntimeError("Subject 00 prepare manifest/audit evidence disagrees with the saved split")


def _inspect_subject04_finalize_compatibility(out: Path, config: dict,
                                               old_metadata: dict) -> dict | None:
    """Read-only eligibility check for the completed 04 baseline awaiting finalize."""
    software = old_metadata.get("software", {})
    old_fingerprint = old_metadata.get("config_sha256")
    if (config.get("sequence") != "04_floor_loop"
            or out.resolve() != SUBJECT_04_FINALIZE_COMPAT_RUN.resolve()
            or old_metadata.get("config") != config
            or old_fingerprint != SUBJECT_04_FINALIZE_COMPAT_FINGERPRINT
            or software.get("runner_sha256") != SUBJECT_04_FINALIZE_COMPAT_RUNNER_SHA256
            or (out / "stage_state/finalize.json").exists()):
        return None
    hloc_revision = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                                   check=False, capture_output=True, text=True).stdout.strip()
    if software.get("hloc_revision") != hloc_revision:
        return None
    required_stages = ("prepare", "map", "event_images", "e2vid_images", "representations",
                       "localize_WP1_RGB", "localize_WP2_count", "localize_WP2_time_surface",
                       "localize_WP2_E2VID", "localize")
    stage_states = {}
    for stage in required_stages:
        state_path = out / "stage_state" / f"{stage}.json"
        if not state_path.is_file():
            return None
        state = json.loads(state_path.read_text())
        _validate_stage_record(out, stage, old_fingerprint)
        stage_states[stage] = state
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    previous_alignment = json.loads((out / "runner_compatibility_migration.json").read_text())
    previous_pair_migration = json.loads(
        (out / "runner_compatibility_migration_pair_metadata.json").read_text())
    if (prepared.get("config_sha256") != SUBJECT_04_PRE_ALIGNMENT_FINGERPRINT
            or previous_alignment.get("old_config_sha256") != SUBJECT_04_PRE_ALIGNMENT_FINGERPRINT
            or previous_alignment.get("new_config_sha256") != SUBJECT_04_POST_ALIGNMENT_PRE_PAIR_FINGERPRINT
            or previous_pair_migration.get("old_config_sha256") != SUBJECT_04_POST_ALIGNMENT_PRE_PAIR_FINGERPRINT
            or previous_pair_migration.get("new_config_sha256") != old_fingerprint):
        raise RuntimeError("Subject 04 prepared artifact fingerprint differs from its saved run")
    data = Path(config["data_root"]).expanduser().resolve()
    _verify_prepare_sources(config, data, out)
    references = [row["image"] for row in csv.DictReader((out / "reference_selection.csv").open())]
    queries = {row["query"] for row in prepared.get("query_windows", [])}
    rec = pycolmap.Reconstruction(str(out / "map/reconstruction"))
    registered = {image.name for image in rec.images.values()}
    listed = {line.strip() for line in (out / "map/registered_reference_images.txt").read_text().splitlines()
              if line.strip()}
    stats = json.loads((out / "map/map_statistics.json").read_text())
    if (len(references) != len(set(references)) or registered != listed
            or not registered <= set(references) or registered & queries or not registered
            or rec.num_points3D() < 1
            or stats.get("registered_reference_images") != len(registered)
            or stats.get("input_reference_images") != len(references)
            or stats.get("points3D") != rec.num_points3D()
            or stats.get("registered_query_overlap") != 0):
        raise RuntimeError("Subject 04 saved COLMAP map disagrees with its map statistics or split")
    database_path = (out / "map/reconstruction/database.db").resolve()
    with sqlite3.connect(f"file:{database_path}?mode=ro&immutable=1", uri=True) as database:
        database.execute("PRAGMA query_only=ON")
        database_names = {row[0] for row in database.execute("SELECT name FROM images")}
    if database_names != set(references):
        raise RuntimeError("Subject 04 saved COLMAP database differs from its reference split")
    map_info = {"reference_count": len(references), "registered_reference_count": len(registered),
                "points3D": rec.num_points3D(), "database_images_validated": len(database_names),
                "reconstruction_reused": True}
    return {"old_fingerprint": old_fingerprint, "stage_states": stage_states,
            "map_inputs": map_info, "prepared": prepared}


def _migrate_subject04_finalize_compatibility(out: Path, config: dict, fingerprint: str,
                                               old_metadata: dict) -> bool:
    """Advance only the exact fully completed subject 04 baseline to this runner."""
    inspected = _inspect_subject04_finalize_compatibility(out, config, old_metadata)
    if inspected is None:
        return False
    backup = out / "compatibility_backup/subject04_pre_finalize_runner_update"
    backup.mkdir(parents=True, exist_ok=True)
    for source in [out / "run_metadata.json", out / "prepared_sequence.json", *[
            out / "stage_state" / f"{name}.json" for name in inspected["stage_states"]]]:
        destination = backup / source.relative_to(out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.read_bytes() != source.read_bytes():
                raise RuntimeError(f"Subject 04 compatibility backup conflicts: {destination}")
        else:
            destination.write_bytes(source.read_bytes())

    prepared = dict(inspected["prepared"])
    prepared["config_sha256"] = fingerprint
    _write_json(out / "prepared_sequence.json", prepared)
    for stage, state in inspected["stage_states"].items():
        outputs = [out / item["path"] for item in state["outputs"]]
        _mark_stage(out, stage, fingerprint, outputs,
                    {**state.get("details", {}),
                     "compatibility_fingerprint_advanced": True,
                     "previous_completed_utc": state.get("completed_utc")})
    migrated = dict(old_metadata)
    migrated["config_sha256"] = fingerprint
    software = dict(old_metadata.get("software", {}))
    software["runner_sha256"] = _sha256(Path(__file__).resolve())
    migrated["software"] = software
    _write_json(out / "run_metadata.json", migrated)
    _write_json(out / "runner_compatibility_migration_finalize.json", {
        "status": "validated_and_migrated",
        "reason": "preserve fully completed subject 04 stages while allowing its pending finalize stage",
        "old_runner_sha256": old_metadata["software"]["runner_sha256"],
        "new_runner_sha256": software["runner_sha256"],
        "old_config_sha256": inspected["old_fingerprint"],
        "new_config_sha256": fingerprint,
        "advanced_stages": list(inspected["stage_states"]),
        "map_rebuilt": False, "map_inputs": inspected["map_inputs"],
        "backup_directory": str(backup)})
    return True


def _reusable_feature_manifest_record(source_state: dict, source_metadata: dict) -> tuple[dict | None, str]:
    record = next((item for item in source_state.get("outputs", [])
                   if item.get("path") == "map/map_superpoint.h5"), None)
    if record is not None:
        return record, "recorded_in_stage_manifest"
    if _is_subject_03_legacy_feature_manifest_omission(source_metadata, source_state):
        return None, "known_legacy_manifest_omission"
    raise RuntimeError("Reusable SuperPoint feature is absent from an unrecognized map-stage manifest")


def _is_subject_03_legacy_feature_manifest_omission(source_metadata: dict,
                                                     source_state: dict) -> bool:
    """Match only the documented subject 03 run with the omitted feature entry."""
    source_config = source_metadata.get("config", {})
    expected = {
        "sequence": "03_rocket_earth_dark",
        "data_root": "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/sequences/03_rocket_earth_dark",
        "output_root": str(SUBJECT_03_LEGACY_FEATURE_BASELINE),
        "query_count": 22,
        "map_stride": 5,
        "event_window_ms": 10,
        "time_surface_tau_ms": 5,
        "ransac_threshold_px": 12,
        "camera_calibration_zip": "/home/fabio/VAMR-mini-project/data/official_calibration/00_calib_results.zip",
        "camera_calibration_sha256": "6a62a8aec40e4f333f1230e5995b14d6f280872af11e3f630b0a97fa627336df",
        "map_min_registered_images": 30,
    }
    return (source_metadata.get("sequence") == "03_rocket_earth_dark"
        and source_metadata.get("config_sha256") == SUBJECT_03_LEGACY_FEATURE_CONFIG_SHA256
        and source_metadata.get("software", {}).get("runner_sha256") == SUBJECT_03_LEGACY_FEATURE_RUNNER_SHA256
        and source_state.get("stage") == "map"
        and all(source_config.get(key) == value for key, value in expected.items())
        and source_config.get("pair_generation", "exhaustive") == "exhaustive")


def _reusable_feature_audit_path(source_run: Path,
                                 audit_path_override: Path | None = None) -> Path:
    """Resolve the source's full-protocol audit, never a prepare-only fallback."""
    source_run = source_run.expanduser().resolve()
    source_audit = source_run / "protocol_validation.json"
    if source_run == SUBJECT_03_LEGACY_FEATURE_BASELINE.resolve():
        return SUBJECT_03_LEGACY_FEATURE_AUDIT
    if source_audit.is_file():
        return source_audit
    if audit_path_override is not None:
        override = audit_path_override.expanduser().resolve()
        if override.is_file():
            audit = json.loads(override.read_text())
            if audit.get("audit_scope") == "prepare_split":
                raise RuntimeError("Reusable feature source requires full-protocol audit evidence")
            return override
    raise RuntimeError("Reusable feature source has no protocol audit")


def _validate_reusable_superpoint_source(source: Path, ref_names: list[str], prepared: dict,
                                         expected_hloc_revision: str,
                                         audit_path_override: Path | None = None) -> dict:
    """Validate the selected baseline feature artifact and return a pinned source snapshot."""
    source = source.expanduser().resolve()
    source_run = source.parents[1]
    metadata_path = source_run / "run_metadata.json"
    audit_path = _reusable_feature_audit_path(source_run, audit_path_override)
    state_path = source_run / "stage_state/map.json"
    if not source.is_file() or not all(p.is_file() for p in (metadata_path, state_path)):
        raise RuntimeError("Configured reusable SuperPoint source lacks its feature file or completed-run records")
    source_metadata = json.loads(metadata_path.read_text())
    source_audit = json.loads(audit_path.read_text())
    source_state = json.loads(state_path.read_text())
    source_config = source_metadata.get("config", {})
    if audit_path.resolve() == SUBJECT_03_LEGACY_FEATURE_AUDIT.resolve():
        _validate_reuse_audit(source_audit, 22)
        if (source_metadata.get("sequence") != "03_rocket_earth_dark"
                or source_metadata.get("config_sha256") != SUBJECT_03_LEGACY_FEATURE_CONFIG_SHA256
                or source_config.get("output_root") != str(SUBJECT_03_LEGACY_FEATURE_BASELINE)
                or source_audit.get("query_count") != 22
                or source_audit.get("selected_reference_count") != 667
                or source_audit.get("registered_reference_count") != 651
                or source_audit.get("map_points3D") != 5776):
            raise RuntimeError("Subject 03 baseline full-protocol audit identity or map evidence differs")
    else:
        _validate_reuse_audit(source_audit, int(source_config.get("query_count", 0)))
    if (source_metadata.get("sequence") != prepared.get("sequence")
            or source_config.get("pair_generation", "exhaustive") != "exhaustive"
            or source_metadata.get("software", {}).get("hloc_revision") != expected_hloc_revision
            or source_audit.get("status") != "passed"
            or source_state.get("stage") != "map"
            or source_state.get("config_sha256") != source_metadata.get("config_sha256")):
        raise RuntimeError("Reusable features are not from a compatible, audited exhaustive baseline")
    if (source_audit.get("selected_reference_count") != len(ref_names)
            or source_audit.get("query_count") != len(prepared.get("query_windows", []))):
        raise RuntimeError("Reusable feature baseline audit has a different split size")
    with (source_run / "reference_selection.csv").open(newline="") as stream:
        source_refs = [r["image"] for r in csv.DictReader(stream)]
    if source_refs != ref_names:
        raise RuntimeError("Reusable feature source has a different ordered reference selection")

    _validate_stage_record(source_run, "map", source_metadata["config_sha256"])
    feature_record, manifest_status = _reusable_feature_manifest_record(source_state, source_metadata)
    before = source.stat()
    if feature_record is not None:
        if before.st_size != feature_record.get("size_bytes"):
            raise RuntimeError("Reusable SuperPoint feature size differs from its saved stage manifest")
        if feature_record.get("sha256") and _sha256(source) != feature_record["sha256"]:
            raise RuntimeError("Reusable SuperPoint feature checksum differs from its saved stage manifest")
    elif manifest_status == "known_legacy_manifest_omission":
        if (source_run != SUBJECT_03_LEGACY_FEATURE_BASELINE.resolve()
                or audit_path.resolve() != SUBJECT_03_LEGACY_FEATURE_AUDIT.resolve()
                or not _is_subject_03_legacy_feature_manifest_omission(source_metadata, source_state)):
            raise RuntimeError("Legacy feature-manifest exception is limited to the verified subject 03 baseline")
        created = datetime.fromisoformat(source_metadata["created_utc"].replace("Z", "+00:00")).timestamp()
        completed = datetime.fromisoformat(source_state["completed_utc"].replace("Z", "+00:00")).timestamp()
        if not created <= before.st_mtime <= completed:
            raise RuntimeError("Legacy feature file timestamp falls outside the audited baseline run")

    # Validate the baseline's completed map, exhaustive pair matrix, matching groups,
    # registered map and feature group/image coverage before accepting its unlisted HDF5.
    _validate_reusable_map_inputs(source_run, prepared)
    feature_conf = extract_features.confs["superpoint_aachen"]
    max_keypoints = int(feature_conf["model"]["max_keypoints"])
    feature_conf_sha256 = hashlib.sha256(json.dumps(
        feature_conf, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    groups = 0
    with h5py.File(source, "r") as features:
        feature_names = set(features.keys())
        if feature_names != set(ref_names):
            raise RuntimeError("Reusable SuperPoint groups do not exactly cover the selected reference images")
        for name in ref_names:
            group = features[name]
            required = {"keypoints", "descriptors", "scores", "image_size"}
            if not required <= set(group.keys()):
                raise RuntimeError(f"Reusable SuperPoint group is incomplete: {name}")
            keypoints = group["keypoints"][:]
            descriptors = group["descriptors"][:]
            scores = group["scores"][:]
            image_size = group["image_size"][:]
            if (keypoints.ndim != 2 or keypoints.shape[1] != 2 or keypoints.shape[0] < 1
                    or keypoints.shape[0] > max_keypoints
                    or descriptors.shape != (256, keypoints.shape[0])
                    or scores.shape != (keypoints.shape[0],) or image_size.shape != (2,)
                    or not np.array_equal(image_size, np.asarray([WIDTH, HEIGHT]))
                    or not np.isfinite(keypoints).all() or not np.isfinite(descriptors).all()
                    or not np.isfinite(scores).all()):
                raise RuntimeError(f"Reusable SuperPoint arrays have invalid shape/content: {name}")
            groups += 1
    after = source.stat()
    identity_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in identity_fields):
        raise RuntimeError("Reusable SuperPoint source changed while it was being validated")
    source_sha256 = _sha256(source)
    final_stat = source.stat()
    if any(getattr(after, field) != getattr(final_stat, field) for field in identity_fields):
        raise RuntimeError("Reusable SuperPoint source changed while its checksum was computed")
    return {"status": "validated", "source_path": str(source),
            "source_run": str(source_run), "source_size_bytes": final_stat.st_size,
            "source_mtime_ns": final_stat.st_mtime_ns, "source_ctime_ns": final_stat.st_ctime_ns,
            "source_sha256_at_validation": source_sha256, "source_manifest_status": manifest_status,
            "source_runner_sha256": source_metadata.get("software", {}).get("runner_sha256"),
            "source_hloc_revision": source_metadata.get("software", {}).get("hloc_revision"),
            "source_map_stage_completed_utc": source_state.get("completed_utc"),
            "source_protocol_audit": source_audit.get("status"),
            "feature_group_count": groups, "reference_image_count": len(ref_names),
            "superpoint_config": feature_conf, "superpoint_config_sha256": feature_conf_sha256}


def _migrate_known_alignment_failure(out: Path, config: dict, fingerprint: str,
                                    old_metadata: dict) -> bool:
    """Promote only the exact 04 alignment-failure run to the fixed runner."""
    inspected = _inspect_known_alignment_failure(out, config, old_metadata)
    if inspected is None:
        return False
    old_software = old_metadata.get("software", {})
    old_fingerprint = inspected["old_fingerprint"]
    map_info = inspected["map_inputs"]

    backup = out / "run_metadata_pre_alignment_fix.json"
    if not backup.exists():
        backup.write_text(json.dumps(old_metadata, indent=2, sort_keys=True) + "\n")
    migrated_metadata = dict(old_metadata)
    migrated_metadata["config_sha256"] = fingerprint
    migrated_software = dict(old_software)
    migrated_software["runner_sha256"] = _sha256(Path(__file__).resolve())
    migrated_metadata["software"] = migrated_software
    _write_json(out / "run_metadata.json", migrated_metadata)

    prepare_state_path = out / "stage_state/prepare.json"
    prepare_state = json.loads(prepare_state_path.read_text())
    prepare_state["config_sha256"] = fingerprint
    _write_json(prepare_state_path, prepare_state)
    _write_json(out / "runner_compatibility_migration.json", {
        "status": "validated_and_migrated", "sequence": config.get("sequence"),
        "reason": "known pre-fix reference-only GT alignment diagnostic failure",
        "old_runner_sha256": old_software["runner_sha256"],
        "new_runner_sha256": migrated_software["runner_sha256"],
        "old_config_sha256": old_fingerprint, "new_config_sha256": fingerprint,
        "map_inputs": map_info,
        "gt_accuracy_and_recall": "separate final stage; rgb_cam0 source-frame assumption disclosed",
    })
    return True


def _migrate_subject04_pair_metadata_recovery(out: Path, config: dict, fingerprint: str,
                                              old_metadata: dict) -> bool:
    """Advance only the validated subject 04 alignment migration to this runner."""
    software = old_metadata.get("software", {})
    old_fingerprint = old_metadata.get("config_sha256")
    if (config.get("sequence") != "04_floor_loop"
            or out.resolve() != SUBJECT_04_ALIGNMENT_MIGRATION_RUN.resolve()
            or software.get("runner_sha256") != SUBJECT_04_PRE_PAIR_METADATA_FIX_RUNNER_SHA256
            or old_metadata.get("config") != config
            or not old_fingerprint):
        return False
    hloc_revision = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                                   check=False, capture_output=True, text=True).stdout.strip()
    if software.get("hloc_revision") != hloc_revision:
        return False
    migration_path = out / "runner_compatibility_migration.json"
    status_path = out / "status.json"
    log_path = out / "execution.log"
    if not all(path.is_file() for path in (migration_path, status_path, log_path)):
        return False
    migration = json.loads(migration_path.read_text())
    status = json.loads(status_path.read_text())
    log = log_path.read_text(errors="replace")
    if (migration.get("status") != "validated_and_migrated"
            or migration.get("sequence") != "04_floor_loop"
            or migration.get("reason") != "known pre-fix reference-only GT alignment diagnostic failure"
            or migration.get("old_runner_sha256") != ALIGNMENT_FAILURE_RUNNER_SHA256
            or migration.get("new_runner_sha256") != SUBJECT_04_PRE_PAIR_METADATA_FIX_RUNNER_SHA256
            or migration.get("new_config_sha256") != old_fingerprint
            or status.get("state") != "failed" or status.get("current_stage") != "map"
            or status.get("exit_code") != 1
            or "Reference camera centers are nearly collinear; frame alignment is ambiguous" not in log
            or (out / "stage_state/map.json").exists()):
        return False
    _validate_stage_record(out, "prepare", old_fingerprint)
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    map_info = _validate_reusable_map_inputs(out, prepared)

    backup = out / "run_metadata_pre_pair_metadata_fix.json"
    if not backup.exists():
        backup.write_text(json.dumps(old_metadata, indent=2, sort_keys=True) + "\n")
    migrated_metadata = dict(old_metadata)
    migrated_metadata["config_sha256"] = fingerprint
    migrated_software = dict(software)
    migrated_software["runner_sha256"] = _sha256(Path(__file__).resolve())
    migrated_metadata["software"] = migrated_software
    _write_json(out / "run_metadata.json", migrated_metadata)

    prepare_path = out / "stage_state/prepare.json"
    prepare_state = json.loads(prepare_path.read_text())
    prepare_state["config_sha256"] = fingerprint
    _write_json(prepare_path, prepare_state)
    _write_json(out / "runner_compatibility_migration_pair_metadata.json", {
        "status": "validated_and_migrated", "sequence": "04_floor_loop",
        "reason": "advance exact validated subject 04 recovery identity for optional pair metadata fix",
        "old_runner_sha256": software["runner_sha256"],
        "new_runner_sha256": migrated_software["runner_sha256"],
        "old_config_sha256": old_fingerprint, "new_config_sha256": fingerprint,
        "map_inputs": map_info, "map_stage_started": False,
        "gt_accuracy_and_recall": "separate final stage; rgb_cam0 source-frame assumption disclosed"})
    return True


def _migrate_sequence01_hloc_options_resume(out: Path, config: dict,
                                                fingerprint: str,
                                                old_metadata: dict) -> bool:
    """Advance only the verified prepare stage of the interrupted sequence 01 run."""
    expected_old_fingerprint = (
        "45b9ef76c12e05c3756f3a2a14fe5fed02377143ad469ea6034193b3946f75c6"
    )
    expected_old_runner = (
        "98ea6fdf03f7df165301a1fbd68af0928c4e675baace9bcbcd4e3d54af6f08f3"
    )

    software = old_metadata.get("software", {})
    if (config.get("sequence") != "01_peanuts_light"
            or config.get("released_ground_truth_frame") != "event_cam1"
            or old_metadata.get("config") != config
            or old_metadata.get("config_sha256") != expected_old_fingerprint
            or software.get("runner_sha256") != expected_old_runner
            or not fingerprint):
        return False

    current_hloc = subprocess.run(
        ["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
        check=False, capture_output=True, text=True
    ).stdout.strip()
    if (not current_hloc
            or software.get("hloc_revision") != current_hloc):
        return False

    state_dir = out / "stage_state"
    prepare_path = state_dir / "prepare.json"
    if not prepare_path.is_file() or (state_dir / "map.json").exists():
        return False
    if sorted(p.name for p in state_dir.glob("*.json")) != ["prepare.json"]:
        return False

    old_fingerprint = old_metadata["config_sha256"]
    _validate_stage_record(out, "prepare", old_fingerprint)

    data_root = Path(config["data_root"]).expanduser().resolve()
    _verify_prepare_sources(config, data_root, out)

    prepared_path = out / "prepared_sequence.json"
    prepared = json.loads(prepared_path.read_text())
    if prepared.get("config_sha256") != old_fingerprint:
        return False

    migration_path = out / "runner_compatibility_migration_sequence01_hloc_options.json"
    if migration_path.exists():
        raise RuntimeError(f"Sequence 01 compatibility migration record already exists: {migration_path}")

    # Preserve exact pre-migration metadata and prepare artifacts.
    backups = {
        out / "run_metadata_pre_hloc_options_migration.json":
            (out / "run_metadata.json").read_bytes(),
        out / "prepared_sequence_pre_hloc_options_migration.json":
            prepared_path.read_bytes(),
        out / "prepare_state_pre_hloc_options_migration.json":
            prepare_path.read_bytes(),
    }
    for path, payload in backups.items():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite migration backup: {path}")
        path.write_bytes(payload)

    # The prepare content is unchanged; only its embedded fingerprint advances.
    prepared["config_sha256"] = fingerprint
    _write_json(prepared_path, prepared)

    old_prepare_state = json.loads(prepare_path.read_text())
    _mark_stage(
        out, "prepare", fingerprint,
        [prepared_path, out / "query_selection.csv",
         out / "reference_selection.csv", out / "camera_calibration_resolved.json"],
        {**old_prepare_state.get("details", {}),
         "compatibility_fingerprint_advanced": True,
         "reason": "resume after HLoc/PyCOLMAP IncrementalPipelineOptions conversion"}
    )

    migrated_metadata = dict(old_metadata)
    migrated_metadata["config_sha256"] = fingerprint
    migrated_software = dict(software)
    migrated_software["runner_sha256"] = _sha256(Path(__file__).resolve())
    migrated_metadata["software"] = migrated_software
    _write_json(out / "run_metadata.json", migrated_metadata)

    _write_json(migration_path, {
        "status": "validated_and_migrated",
        "sequence": "01_peanuts_light",
        "reason": "resume after converting PyCOLMAP IncrementalPipelineOptions to the dict expected by HLoc",
        "old_runner_sha256": expected_old_runner,
        "new_runner_sha256": migrated_software["runner_sha256"],
        "old_config_sha256": old_fingerprint,
        "new_config_sha256": fingerprint,
        "hloc_revision": current_hloc,
        "validated_prepare_outputs": [
            "prepared_sequence.json", "query_selection.csv",
            "reference_selection.csv", "camera_calibration_resolved.json"
        ],
        "map_stage_started": False,
        "partial_map_artifacts_preserved": True
    })
    return True


def _migrate_hybrid_prepare_for_feature_reuse(out: Path, config: dict, fingerprint: str,
                                             old_metadata: dict) -> bool:
    """Refresh only the validated prepare marker after the SuperPoint reuse fix."""
    software = old_metadata.get("software", {})
    if (config.get("pair_generation") != "hybrid"
            or config.get("sequence") != "02_rocket_earth_light"
            or software.get("runner_sha256") != HYBRID_PREPARE_COMPAT_RUNNER_SHA256
            or old_metadata.get("config") != config):
        return False
    current_hloc = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                                  check=False, capture_output=True, text=True).stdout.strip()
    if software.get("hloc_revision") != current_hloc:
        return False
    state_dir = out / "stage_state"
    if not (state_dir / "prepare.json").is_file() or (state_dir / "map.json").exists():
        return False
    for marker in state_dir.glob("*.json"):
        if marker.name != "prepare.json":
            return False
    map_dir = out / "map"
    if map_dir.exists() and any(map_dir.iterdir()):
        return False

    old_fingerprint = old_metadata.get("config_sha256")
    _validate_stage_record(out, "prepare", old_fingerprint)
    data_root = Path(config["data_root"]).expanduser().resolve()
    _verify_prepare_sources(config, data_root, out)
    baseline = Path(config.get("reuse_prepared_from", "")).expanduser().resolve()
    baseline_meta_path = baseline / "run_metadata.json"
    baseline_audit_path = baseline / "protocol_validation.json"
    if not baseline_meta_path.is_file() or not baseline_audit_path.is_file():
        return False
    baseline_meta = json.loads(baseline_meta_path.read_text())
    baseline_audit = json.loads(baseline_audit_path.read_text())
    baseline_config = baseline_meta.get("config", {})
    if baseline_audit.get("status") != "passed":
        return False
    for key in ("sequence", "data_root", "camera_calibration_sha256", "query_count", "map_stride",
                "event_window_ms", "time_surface_tau_ms", "ransac_threshold_px"):
        if baseline_config.get(key) != config.get(key):
            return False
    _validate_stage_record(baseline, "prepare", baseline_meta["config_sha256"])
    for name in ("reference_selection.csv", "query_selection.csv"):
        if (baseline / name).read_bytes() != (out / name).read_bytes():
            return False
    baseline_prepared = json.loads((baseline / "prepared_sequence.json").read_text())
    current_prepared = json.loads((out / "prepared_sequence.json").read_text())
    if (baseline_prepared.get("query_windows") != current_prepared.get("query_windows")
            or baseline_prepared.get("source_integrity") != current_prepared.get("source_integrity")):
        return False

    backup = out / "run_metadata_pre_reuse_fix.json"
    if not backup.exists():
        backup.write_text(json.dumps(old_metadata, indent=2, sort_keys=True) + "\n")
    old_prepare_state = json.loads((state_dir / "prepare.json").read_text())
    current_prepared["config_sha256"] = fingerprint
    _write_json(out / "prepared_sequence.json", current_prepared)
    _mark_stage(out, "prepare", fingerprint,
                [out / "prepared_sequence.json", out / "query_selection.csv",
                 out / "reference_selection.csv", out / "camera_calibration_resolved.json"],
                {**old_prepare_state.get("details", {}),
                 "migrated_after_validated_reuse_integrity_fix": True})
    migrated_metadata = dict(old_metadata)
    migrated_metadata["config_sha256"] = fingerprint
    migrated_software = dict(software)
    migrated_software["runner_sha256"] = _sha256(Path(__file__).resolve())
    migrated_metadata["software"] = migrated_software
    _write_json(out / "run_metadata.json", migrated_metadata)
    _write_json(out / "runner_compatibility_migration.json", {
        "status": "validated_and_migrated", "sequence": config["sequence"],
        "reason": "prepare outputs were revalidated against the audited exhaustive split after the SuperPoint reuse validation fix",
        "old_runner_sha256": software["runner_sha256"],
        "new_runner_sha256": migrated_software["runner_sha256"],
        "old_config_sha256": old_fingerprint, "new_config_sha256": fingerprint,
        "map_stage_started": False, "baseline_audit": baseline_audit.get("status")})
    return True


def _migrate_hybrid_v2_pair_generation_failure(out: Path, config: dict, fingerprint: str,
                                               old_metadata: dict) -> bool:
    """Allow only the known interrupted v2 pair-generation run to resume in place."""
    software = old_metadata.get("software", {})
    if (config.get("sequence") != "02_rocket_earth_light"
            or config.get("pair_generation") != "hybrid"
            or config.get("initial_pair_images") != ["frame_0000001345.png", "frame_0000001535.png"]
            or software.get("runner_sha256") != HYBRID_V2_PAIR_FAILURE_RUNNER_SHA256
            or old_metadata.get("config") != config):
        return False
    current_hloc = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                                  check=False, capture_output=True, text=True).stdout.strip()
    if software.get("hloc_revision") != current_hloc:
        return False
    state_dir = out / "stage_state"
    if not (state_dir / "prepare.json").is_file() or (state_dir / "map.json").exists():
        return False
    if any(marker.name != "prepare.json" for marker in state_dir.glob("*.json")):
        return False
    map_dir = out / "map"
    expected_map_files = {"map_netvlad.h5", "map_superpoint.h5", "superpoint_reuse_validation.json"}
    if (not map_dir.is_dir() or {path.name for path in map_dir.iterdir()} != expected_map_files
            or any(path.is_dir() for path in map_dir.iterdir())):
        return False

    old_fingerprint = old_metadata.get("config_sha256")
    _validate_stage_record(out, "prepare", old_fingerprint)
    data_root = Path(config["data_root"]).expanduser().resolve()
    _verify_prepare_sources(config, data_root, out)
    baseline = Path(config["reuse_prepared_from"]).expanduser().resolve()
    baseline_metadata = json.loads((baseline / "run_metadata.json").read_text())
    baseline_audit = json.loads((baseline / "protocol_validation.json").read_text())
    if baseline_audit.get("status") != "passed":
        return False
    for key in ("sequence", "data_root", "camera_calibration_sha256", "query_count", "map_stride",
                "event_window_ms", "time_surface_tau_ms", "ransac_threshold_px"):
        if baseline_metadata.get("config", {}).get(key) != config.get(key):
            return False
    _validate_stage_record(baseline, "prepare", baseline_metadata["config_sha256"])
    for name in ("reference_selection.csv", "query_selection.csv"):
        if (baseline / name).read_bytes() != (out / name).read_bytes():
            return False
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    ref_names = [row["image"] for row in csv.DictReader((out / "reference_selection.csv").open())]
    if not set(config["initial_pair_images"]) <= set(ref_names):
        return False

    feature_source = Path(config["reuse_superpoint_features_from"]).expanduser().resolve()
    feature_link = map_dir / "map_superpoint.h5"
    if not feature_link.is_symlink() or feature_link.resolve() != feature_source:
        return False
    reuse_record = json.loads((map_dir / "superpoint_reuse_validation.json").read_text())
    if (reuse_record.get("status") != "validated"
            or Path(reuse_record.get("source_path", "")).resolve() != feature_source
            or _sha256(feature_source) != reuse_record.get("source_sha256_at_validation")):
        return False
    netvlad_path = map_dir / "map_netvlad.h5"
    validate_netvlad_file(netvlad_path, ref_names)
    snapshot = json.loads((out / "isolation_snapshot.json").read_text())
    validate_isolation_snapshot(snapshot, config.get("isolation_roots", {}), out)
    verify_isolation_snapshot(snapshot)

    preserved_artifacts = {}
    for name in sorted(expected_map_files):
        path = map_dir / name
        preserved_artifacts[name] = {"size_bytes": path.stat().st_size, "sha256": _sha256(path)}
    backup = out / "run_metadata_pre_pair_generation_fix.json"
    if not backup.exists():
        backup.write_text(json.dumps(old_metadata, indent=2, sort_keys=True) + "\n")
    prepared["config_sha256"] = fingerprint
    _write_json(out / "prepared_sequence.json", prepared)
    _mark_stage(out, "prepare", fingerprint,
                [out / "prepared_sequence.json", out / "query_selection.csv",
                 out / "reference_selection.csv", out / "camera_calibration_resolved.json"],
                {"migrated_for_validated_hybrid_v2_pair_generation_resume": True})
    migrated_metadata = dict(old_metadata)
    migrated_metadata["config_sha256"] = fingerprint
    migrated_software = dict(software)
    migrated_software["runner_sha256"] = _sha256(Path(__file__).resolve())
    migrated_metadata["software"] = migrated_software
    _write_json(out / "run_metadata.json", migrated_metadata)
    _write_json(out / "runner_compatibility_migration.json", {
        "status": "validated_and_migrated", "sequence": config["sequence"],
        "reason": "resume after strict forced-pair input validation fix",
        "old_runner_sha256": software["runner_sha256"],
        "new_runner_sha256": migrated_software["runner_sha256"],
        "old_config_sha256": old_fingerprint, "new_config_sha256": fingerprint,
        "map_stage_started": False, "preserved_map_artifacts": preserved_artifacts})
    return True


def _migrate_hybrid_v2_geometry_serialization_failure(out: Path, config: dict, fingerprint: str,
                                                      old_metadata: dict) -> bool:
    """Resume the exact post-verification v2 failure while retaining saved work."""
    software = old_metadata.get("software", {})
    if (config.get("sequence") != "02_rocket_earth_light"
            or config.get("pair_generation") != "hybrid"
            or config.get("initial_pair_images") != ["frame_0000001345.png", "frame_0000001535.png"]
            or software.get("runner_sha256") != HYBRID_V2_GEOMETRY_SERIALIZATION_FAILURE_RUNNER_SHA256
            or old_metadata.get("config") != config):
        return False
    current_hloc = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                                  check=False, capture_output=True, text=True).stdout.strip()
    if software.get("hloc_revision") != current_hloc:
        return False
    state_dir = out / "stage_state"
    if not (state_dir / "prepare.json").is_file() or (state_dir / "map.json").exists():
        return False
    if any(marker.name != "prepare.json" for marker in state_dir.glob("*.json")):
        return False

    map_dir = out / "map"
    expected_map_entries = {"map_netvlad.h5", "map_superpoint.h5", "superpoint_reuse_validation.json",
                            "map_pairs.txt", "pair_generation_metadata.json",
                            "pair_generation_statistics.json", "map_matches_lightglue.h5", "reconstruction"}
    if (not map_dir.is_dir() or {path.name for path in map_dir.iterdir()} != expected_map_entries
            or any(path.is_dir() and path.name != "reconstruction" for path in map_dir.iterdir())):
        return False
    reconstruction_dir = map_dir / "reconstruction"
    reconstruction_entries = list(reconstruction_dir.iterdir())
    if (not (reconstruction_dir / "database.db").is_file()
            or not any(path.name.startswith("colmap.LOG.") for path in reconstruction_entries)
            or any(path.name != "database.db" and not path.name.startswith("colmap.LOG.")
                   for path in reconstruction_entries)):
        return False

    old_fingerprint = old_metadata.get("config_sha256")
    _validate_stage_record(out, "prepare", old_fingerprint)
    _verify_prepare_sources(config, Path(config["data_root"]).expanduser().resolve(), out)
    refs = [row["image"] for row in csv.DictReader((out / "reference_selection.csv").open())]
    baseline = Path(config["reuse_prepared_from"]).expanduser().resolve()
    baseline_metadata = json.loads((baseline / "run_metadata.json").read_text())
    baseline_audit = json.loads((baseline / "protocol_validation.json").read_text())
    if baseline_audit.get("status") != "passed":
        return False
    for key in ("sequence", "data_root", "camera_calibration_sha256", "query_count", "map_stride",
                "event_window_ms", "time_surface_tau_ms", "ransac_threshold_px"):
        if baseline_metadata.get("config", {}).get(key) != config.get(key):
            return False
    _validate_stage_record(baseline, "prepare", baseline_metadata["config_sha256"])
    for name in ("reference_selection.csv", "query_selection.csv"):
        if (baseline / name).read_bytes() != (out / name).read_bytes():
            return False

    initial_pair = tuple(config["initial_pair_images"])
    if len(refs) != 476 or len(set(refs)) != len(refs) or not set(initial_pair) <= set(refs):
        return False
    pairs_path = map_dir / "map_pairs.txt"
    pairs = [tuple(line.split()) for line in pairs_path.read_text().splitlines() if line.strip()]
    pair_stats = json.loads((map_dir / "pair_generation_statistics.json").read_text())
    if (len(pairs) != 7845 or len(set(pairs)) != len(pairs)
            or pair_stats.get("final_unique_pairs") != len(pairs)
            or pair_stats.get("additional_pairs") != [list(initial_pair)]):
        return False
    order = {name: index for index, name in enumerate(refs)}
    canonical_pair = (initial_pair if order[initial_pair[0]] < order[initial_pair[1]]
                      else initial_pair[::-1])
    if canonical_pair not in set(pairs):
        return False
    match_path = map_dir / "map_matches_lightglue.h5"
    if len(match_features.find_unique_new_pairs(pairs, match_path)) != 0:
        return False
    with h5py.File(match_path, "r") as matches:
        for first, second in pairs:
            key, _ = find_pair(matches, first, second)
            if "matches0" not in matches[key] or matches[key]["matches0"].ndim != 1:
                return False
            if ("matching_scores0" in matches[key]
                    and matches[key]["matching_scores0"].shape != matches[key]["matches0"].shape):
                return False

    feature_source = Path(config["reuse_superpoint_features_from"]).expanduser().resolve()
    feature_link = map_dir / "map_superpoint.h5"
    if not feature_link.is_symlink() or feature_link.resolve() != feature_source:
        return False
    reuse_record = json.loads((map_dir / "superpoint_reuse_validation.json").read_text())
    if (reuse_record.get("status") != "validated"
            or _sha256(feature_source) != reuse_record.get("source_sha256_at_validation")):
        return False
    validate_netvlad_file(map_dir / "map_netvlad.h5", refs)
    snapshot = json.loads((out / "isolation_snapshot.json").read_text())
    validate_isolation_snapshot(snapshot, config.get("isolation_roots", {}), out)
    verify_isolation_snapshot(snapshot)
    failure_log = out / "logs/map.log"
    failure_text = failure_log.read_text(errors="replace") if failure_log.is_file() else ""
    if ("Performing geometric verification of the matches" not in failure_text
            or "Processing block [7/7]" not in failure_text
            or "geometry_config.name" not in failure_text):
        return False

    preserved_artifacts = {}
    for path in sorted(map_dir.rglob("*")):
        if path.is_file():
            preserved_artifacts[path.relative_to(out).as_posix()] = {
                "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
    backup = out / "run_metadata_pre_geometry_serialization_fix.json"
    if not backup.exists():
        backup.write_text(json.dumps(old_metadata, indent=2, sort_keys=True) + "\n")
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    prepared["config_sha256"] = fingerprint
    _write_json(out / "prepared_sequence.json", prepared)
    _mark_stage(out, "prepare", fingerprint,
                [out / "prepared_sequence.json", out / "query_selection.csv",
                 out / "reference_selection.csv", out / "camera_calibration_resolved.json"],
                {"migrated_for_validated_hybrid_v2_geometry_resume": True})
    migrated_metadata = dict(old_metadata)
    migrated_metadata["config_sha256"] = fingerprint
    migrated_software = dict(software)
    migrated_software["runner_sha256"] = _sha256(Path(__file__).resolve())
    migrated_metadata["software"] = migrated_software
    _write_json(out / "run_metadata.json", migrated_metadata)
    _write_json(out / "runner_compatibility_migration_geometry_serialization.json", {
        "status": "validated_and_migrated", "sequence": config["sequence"],
        "reason": "resume after PyCOLMAP geometry enum serialization compatibility fix",
        "old_runner_sha256": software["runner_sha256"],
        "new_runner_sha256": migrated_software["runner_sha256"],
        "old_config_sha256": old_fingerprint, "new_config_sha256": fingerprint,
        "map_stage_started": False, "preserved_map_artifacts": preserved_artifacts})
    return True


def _migrate_completed_hybrid_v2_for_postmap_stages(out: Path, config: dict, fingerprint: str,
                                                    old_metadata: dict) -> bool:
    """Promote only the audited completed v2 map to the current runner fingerprint."""
    old_software = old_metadata.get("software", {})
    if (config.get("sequence") != "02_rocket_earth_light"
            or config.get("pair_generation") != "hybrid"
            or config.get("initial_pair_images") != ["frame_0000001345.png", "frame_0000001535.png"]
            or old_software.get("runner_sha256") not in {
                HYBRID_V2_GEOMETRY_SERIALIZATION_FAILURE_RUNNER_SHA256,
                HYBRID_V2_COMPLETED_MAP_RUNNER_SHA256}
            or old_metadata.get("config") != config):
        return False
    current_hloc = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                                  check=False, capture_output=True, text=True).stdout.strip()
    if old_software.get("hloc_revision") != current_hloc:
        return False
    prepare_path, map_path = out / "stage_state/prepare.json", out / "stage_state/map.json"
    if not prepare_path.is_file() or not map_path.is_file():
        return False
    old_fingerprint = old_metadata.get("config_sha256")
    _validate_stage_record(out, "prepare", old_fingerprint)
    _validate_stage_record(out, "map", old_fingerprint)
    map_state = json.loads(map_path.read_text())
    if map_state.get("details", {}).get("registered") != 455:
        return False
    if json.loads((out / "map/hybrid_v2_audit.json").read_text()).get("status") != "passed":
        return False
    if json.loads((out / "map/map_statistics.json").read_text()).get("registered_reference_images") != 455:
        return False
    protocol = out / "protocol_validation.json"
    # The current map is complete; the full protocol audit will be generated
    # only after the user completes the remaining WP1/WP2 stages.
    if protocol.exists() and json.loads(protocol.read_text()).get("status") != "passed":
        return False
    snapshot = json.loads((out / "isolation_snapshot.json").read_text())
    validate_isolation_snapshot(snapshot, config.get("isolation_roots", {}), out)
    verify_isolation_snapshot(snapshot)
    # Audit from a temporary report path so compatibility migration itself does
    # not rewrite the user's existing hybrid_v2 audit artifact.
    audit_hybrid_v2_map(out, Path(tempfile.gettempdir()) /
                        f"hybrid_v2_pre_stage_audit_{os.getpid()}.json")
    for state_path in (prepare_path, map_path):
        state = json.loads(state_path.read_text())
        state["config_sha256"] = fingerprint
        _write_json(state_path, state)
    migrated = dict(old_metadata)
    migrated["config_sha256"] = fingerprint
    software = dict(old_software)
    software["runner_sha256"] = _sha256(Path(__file__).resolve())
    migrated["software"] = software
    _write_json(out / "run_metadata.json", migrated)
    _write_json(out / "runner_compatibility_migration_postmap.json", {
        "status": "validated_and_migrated", "reason": "reuse audited hybrid_v2 map for remaining WP1/WP2 stages",
        "map_rebuilt": False, "new_runner_sha256": software["runner_sha256"],
        "old_runner_sha256": old_software["runner_sha256"],
        "preserved_map_stage_outputs": len(map_state["outputs"])})
    return True


def _inspect_known_alignment_failure(out: Path, config: dict, old_metadata: dict) -> dict | None:
    """Read-only eligibility check for the one supported metadata migration."""
    old_software = old_metadata.get("software", {})
    if (old_software.get("runner_sha256") != ALIGNMENT_FAILURE_RUNNER_SHA256
            or old_metadata.get("config") != config):
        return None
    current_hloc = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                                  check=False, capture_output=True, text=True).stdout.strip()
    if old_software.get("hloc_revision") != current_hloc:
        return None
    status_path = out / "status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    log_path = out / "execution.log"
    log = log_path.read_text(errors="replace") if log_path.is_file() else ""
    if (status.get("state") != "failed" or status.get("current_stage") != "map"
            or status.get("exit_code") != 1
            or "Reference camera centers are nearly collinear; frame alignment is ambiguous" not in log
            or (out / "stage_state/map.json").exists()):
        return None
    old_fingerprint = old_metadata.get("config_sha256")
    _validate_stage_record(out, "prepare", old_fingerprint)
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    map_info = _validate_reusable_map_inputs(out, prepared)
    return {"old_fingerprint": old_fingerprint, "map_inputs": map_info}


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _load_config(path: Path) -> tuple[dict, Path, Path, str]:
    config = json.loads(path.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported config schema_version")
    normalize_event_window_config(config)
    config.setdefault("released_ground_truth_frame", "rgb_cam0")
    config.setdefault("ground_truth_max_gap_factor", 3.0)
    if config["released_ground_truth_frame"] not in ("rgb_cam0", "event_cam1"):
        raise ValueError(
            "released_ground_truth_frame must be exactly 'rgb_cam0' or 'event_cam1'"
        )
    if "initial_pair_images" in config:
        value = config["initial_pair_images"]
        try:
            # This singular field is one ordered pair: [filename1, filename2].
            normalize_additional_pairs([value])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid configuration value initial_pair_images={value!r}: {exc}") from exc
    calibration_path = Path(config["camera_calibration_zip"]).expanduser().resolve()
    config["camera_calibration_zip"] = str(calibration_path)
    config["camera_calibration_sha256"] = _sha256(calibration_path)
    data_root = Path(config["data_root"]).expanduser().resolve()
    output_root = Path(config["output_root"]).expanduser().resolve()
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    code_hash = _sha256(Path(__file__).resolve())
    hloc_rev = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                              check=False, capture_output=True, text=True).stdout.strip()
    fingerprint = hashlib.sha256(canonical + code_hash.encode() + hloc_rev.encode()).hexdigest()
    return config, data_root, output_root, fingerprint


def _initialize_run(config_path: Path, config: dict, data_root: Path,
                    out: Path, fingerprint: str) -> None:
    normalize_event_window_config(config)
    if float(config.get("event_window_ms", 10)) <= 0 or float(config.get("time_surface_tau_ms", 5)) <= 0:
        raise ValueError("event_window_ms and time_surface_tau_ms must be positive")
    if int(config.get("ransac_threshold_px", 12)) != 12:
        raise ValueError("This pilot fixes the HLoc/PyCOLMAP RANSAC threshold at 12 px")
    if int(config.get("map_stride", 0)) < 1 or int(config.get("query_count", 0)) < 3:
        raise ValueError("map_stride must be positive and query_count must be at least 3")
    if not data_root.is_dir():
        raise FileNotFoundError(f"Extracted sequence directory is missing: {data_root}")
    required = [data_root / "events.h5", data_root / "images_timestamps.txt",
                data_root / "stamped_groundtruth.txt", data_root / "images"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing sequence inputs:\n" + "\n".join(missing))
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run_metadata.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("config_sha256") != fingerprint:
            if (not _migrate_subject00_auto_map_manifest_failure(out, config, fingerprint, old)
                    and not _migrate_sequence01_hloc_options_resume(out, config, fingerprint, old)
                    and not _migrate_subject04_finalize_compatibility(out, config, fingerprint, old)
                    and not _migrate_subject04_pair_metadata_recovery(out, config, fingerprint, old)
                    and not _migrate_known_alignment_failure(out, config, fingerprint, old)
                    and not _migrate_hybrid_prepare_for_feature_reuse(out, config, fingerprint, old)
                    and not _migrate_hybrid_v2_pair_generation_failure(out, config, fingerprint, old)
                    and not _migrate_hybrid_v2_geometry_serialization_failure(
                        out, config, fingerprint, old)
                    and not _migrate_completed_hybrid_v2_for_postmap_stages(out, config, fingerprint, old)):
                raise RuntimeError(
                    f"Output belongs to a different configuration: {out}. Use a new versioned output root."
                )
            old = json.loads(manifest.read_text())
        if old.get("software", {}).get("runner_sha256") != _sha256(Path(__file__).resolve()):
            raise RuntimeError(f"Runner changed since this run was created: {out}. Use a new versioned output root.")
        return
    hloc_rev = subprocess.run(["git", "-C", str(ROOT / "hloc"), "rev-parse", "HEAD"],
                              check=False, capture_output=True, text=True).stdout.strip()
    _write_json(manifest, {
        "sequence": config["sequence"], "config": config,
        "config_path": str(config_path.resolve()), "config_sha256": fingerprint,
        "data_root": str(data_root), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "pycolmap": getattr(pycolmap, "__version__", "unknown"),
                     "hloc_revision": hloc_rev,
                     "opencv": __import__("cv2").__version__,
                     "cuda_available": bool(torch.cuda.is_available()),
                     "runner_sha256": _sha256(Path(__file__).resolve())},
    })


def _stage_done(out: Path, stage: str, fingerprint: str) -> bool:
    path = out / "stage_state" / f"{stage}.json"
    if not path.is_file():
        return False
    state = json.loads(path.read_text())
    if state.get("stage") != stage or state.get("completed_utc") is None:
        return False
    if state.get("config_sha256") != fingerprint:
        raise RuntimeError(f"Stage {stage} was created with another config; use a new output version")
    if state.get("stage") != stage or state.get("completed_utc") is None:
        return False
    for item in state.get("outputs", []):
        p = out / item["path"]
        if not p.is_file() or p.stat().st_size != item["size_bytes"]:
            return False
        if item.get("sha256") and _sha256(p) != item["sha256"]:
            return False
    return bool(state.get("outputs"))


def _mark_stage(out: Path, stage: str, fingerprint: str,
                outputs: list[Path], extra: dict | None = None) -> None:
    if not outputs:
        raise ValueError(f"Refusing to complete stage {stage} without validated outputs")
    records = []
    for path in outputs:
        if not path.is_file():
            raise FileNotFoundError(f"Stage output missing: {path}")
        record = {"path": str(path.relative_to(out)), "size_bytes": path.stat().st_size}
        if path.suffix.lower() in {".json", ".csv", ".txt", ".db"}:
            record["sha256"] = _sha256(path)
        records.append(record)
    _write_json(out / "stage_state" / f"{stage}.json", {
        "stage": stage, "config_sha256": fingerprint, "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "outputs": records, "details": extra or {},
    })


def _frame_index(name: str) -> int:
    return int(Path(name).stem.split("_")[-1])


def _load_camera_calibration(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(path) as zf:
        candidates = [n for n in zf.namelist() if n.endswith(".yaml") and "camchain" in n]
        if not candidates:
            raise ValueError(f"No official camchain YAML found in {path}")
        source_text = zf.read(candidates[0]).decode("utf-8")
    params = {}
    for cam in ("cam0", "cam1"):
        section = re.search(rf"(?ms)^{cam}:.*?(?=^cam[0-9]+:|\Z)", source_text)
        if not section:
            raise ValueError(f"Missing {cam} section in official calibration")
        block = section.group(0)
        model = re.search(r"(?m)^\s+camera_model:\s*(\S+)", block)
        resolution = re.search(r"(?m)^\s+resolution:\s*\[([^]]+)\]", block)
        intrinsics = re.search(r"(?m)^\s+intrinsics:\s*\[([^]]+)\]", block)
        distortion = re.search(r"(?m)^\s+distortion_coeffs:\s*\[([^]]+)\]", block)
        if not all((model, resolution, intrinsics, distortion)):
            raise ValueError(f"Incomplete official {cam} calibration block")
        resolution_values = [int(x.strip()) for x in resolution.group(1).split(",")]
        if resolution_values != [WIDTH, HEIGHT] or model.group(1) != "pinhole":
            raise ValueError(f"Unexpected {cam} model/resolution: {model.group(1)}, {resolution_values}")
        fx, fy, cx, cy = map(float, intrinsics.group(1).split(","))
        k1, k2, p1, p2 = map(float, distortion.group(1).split(","))
        values = np.array([fx, fy, cx, cy, k1, k2, p1, p2])
        if not np.all(np.isfinite(values)) or min(fx, fy) <= 0:
            raise ValueError(f"Invalid {cam} calibration parameters")
        params[cam] = values.tolist()
    T, _ = load_official_T_E_R(path)
    return {"cam0_opencv": params["cam0"], "cam1_opencv": params["cam1"],
            "T_event_rgb": T.tolist(), "source_yaml": candidates[0]}


def _read_gt(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trajectory = GroundTruth.from_file(path)
    return trajectory.timestamps_us, trajectory.centers_W_R, trajectory.rotations_W_R.as_quat()


def _validate_events(path: Path, check_order: bool = True) -> tuple[int, int, int]:
    with h5py.File(path, "r") as h5:
        if not {"t", "x", "y", "p"}.issubset(h5.keys()):
            raise ValueError(f"Expected HDF5 event datasets t/x/y/p in {path}")
        n = len(h5["t"])
        if any(len(h5[k]) != n for k in ("x", "y", "p")) or not n:
            raise ValueError("Event arrays must be nonempty and have identical lengths")
        tds = h5["t"]
        if tds.dtype.kind not in "iu":
            raise ValueError(f"Event timestamps must be integer-valued, found {tds.dtype}")
        first, last = int(tds[0]), int(tds[-1])
        if check_order:
            chunk = 4_000_000
            prev = first
            for lo in range(0, n, chunk):
                values = np.asarray(tds[lo:min(lo + chunk, n)], dtype=np.int64)
                if np.any(np.diff(values) < 0) or (lo and values[0] < prev):
                    raise ValueError(f"Event timestamps are not ordered near index {lo}")
                prev = int(values[-1])
        return n, first, last


def _eligible_frames(data: Path, rgb_ts: np.ndarray, gt_ts: np.ndarray,
                     event_start: int, event_last: int) -> tuple[list[int], list[int]]:
    names = sorted((p.name for p in (data / "images").glob("frame_*.png")), key=_frame_index)
    if len(rgb_ts) != len(names):
        raise ValueError(f"RGB timestamp/image count mismatch: {len(rgb_ts)} timestamps, {len(names)} images")
    indices = [_frame_index(n) for n in names]
    if indices != list(range(len(indices))):
        raise ValueError("RGB image frame IDs must cover a contiguous 0-based timestamp index")
    # Decode all image headers (not pixel payloads) to verify the complete set.
    for name in names:
        with Image.open(data / "images" / name) as image:
            if image.size != (WIDTH, HEIGHT):
                raise ValueError(f"RGB image {name} is {image.size}, expected {(WIDTH, HEIGHT)}")
    gt_eligible, event_eligible = [], []
    gt = GroundTruth.from_arrays(gt_ts, np.zeros((len(gt_ts), 3)),
                                 np.tile([0., 0., 0., 1.], (len(gt_ts), 1)),
                                 max_gap_factor=3.0)
    for frame, t in enumerate(rgb_ts):
        if int(t) < int(gt_ts[0]) or int(t) > int(gt_ts[-1]):
            continue
        try:
            gt.interpolate_rgb(int(t))
        except GroundTruthError:
            pass
        else:
            gt_eligible.append(frame)
        start, end = int(t) - WINDOW_US // 2, int(t) + WINDOW_US // 2
        # Keep timestamps inside large GT gaps in the query cohort so they are
        # explicitly reported as rejected by evaluation, never silently omitted.
        if start >= event_start and end - 1 <= event_last:
            event_eligible.append(frame)
    return gt_eligible, event_eligible


def _prepare_from_legacy_matched_lists(config: dict, data: Path, out: Path,
                                       fingerprint: str) -> None:
    """Import the exact legacy 01 query/reference lists into the shared runner format."""
    query_list_path = Path(config["legacy_query_list"]).expanduser().resolve()
    reference_list_path = Path(config["legacy_reference_list"]).expanduser().resolve()
    query_names = [line.strip() for line in query_list_path.read_text().splitlines() if line.strip()]
    reference_names = [line.strip() for line in reference_list_path.read_text().splitlines() if line.strip()]
    if (not query_names or not reference_names or len(query_names) != len(set(query_names))
            or len(reference_names) != len(set(reference_names))):
        raise ValueError("Legacy matched split lists must be nonempty and contain unique filenames")
    rgb_ts = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    gt_ts, _, _ = _read_gt(data / "stamped_groundtruth.txt")
    n_events, event_start, event_last = _validate_events(data / "events.h5")
    calibration_zip = Path(config["camera_calibration_zip"]).expanduser().resolve()
    calibration = _load_camera_calibration(calibration_zip)
    all_images = {path.name for path in (data / "images").glob("frame_*.png")}
    if not set(query_names + reference_names) <= all_images:
        raise ValueError("Legacy query/reference list contains images missing from configured data_root")
    qframes = [int(Path(name).stem.split("_")[-1]) for name in query_names]
    rframes = [int(Path(name).stem.split("_")[-1]) for name in reference_names]
    if any(frame < 0 or frame >= len(rgb_ts) for frame in qframes + rframes):
        raise ValueError("Legacy split frame index is outside the configured RGB timestamp sequence")
    if set(query_names) & set(reference_names):
        raise ValueError("Legacy WP2 query names overlap the matched common-map references")
    if len(query_names) != int(config.get("query_count", len(query_names))):
        raise ValueError("legacy_query_list count differs from configured query_count")
    if qframes != sorted(qframes) or rframes != sorted(rframes):
        raise ValueError("Legacy query and reference lists must be ordered by source frame index")
    query_windows = []
    for name, frame in zip(query_names, qframes):
        timestamp = int(rgb_ts[frame])
        start, end = event_window_bounds(timestamp, config.get("event_window_ms", 10),
                                         config.get("event_window_alignment", "trailing"))
        if timestamp < int(gt_ts[0]) or timestamp > int(gt_ts[-1]) or start < event_start or end - 1 > event_last:
            raise ValueError(f"Legacy query {name} lacks complete GT/event-window support")
        query_windows.append({"frame": frame, "query": name, "timestamp_us": timestamp,
            "window_start_us": start, "window_end_us_exclusive": end,
            "window_alignment": config.get("event_window_alignment", "trailing"),
            "window_duration_ms": config.get("event_window_ms", 10)})
    source_integrity = {"camera_calibration_sha256": _sha256(calibration_zip),
        "events_h5_bytes": (data / "events.h5").stat().st_size,
        "rgb_timestamps_sha256": _sha256(data / "images_timestamps.txt"),
        "groundtruth_sha256": _sha256(data / "stamped_groundtruth.txt")}
    prepared = {"sequence": config["sequence"], "config_sha256": fingerprint,
        "archive_data_root": str(data), "rgb_images": len(rgb_ts),
        "rgb_timestamp_range_us": [int(rgb_ts[0]), int(rgb_ts[-1])],
        "event_count": n_events, "event_timestamp_range_us": [event_start, event_last],
        "groundtruth_count": len(gt_ts), "groundtruth_timestamp_range_us": [int(gt_ts[0]), int(gt_ts[-1])],
        "camera_calibration": calibration, "source_integrity": source_integrity,
        "legacy_matched_split_sources": {"query_list": str(query_list_path),
            "query_list_sha256": _sha256(query_list_path), "reference_list": str(reference_list_path),
            "reference_list_sha256": _sha256(reference_list_path)},
        "hand_eye_policy": "never reapply; official calibration README says released GT already includes site-specific hand-eye",
        "window_alignment": config.get("event_window_alignment", "trailing"),
        "event_window_ms": config.get("event_window_ms", 10),
        "released_ground_truth_frame_assumption": config.get("released_ground_truth_frame", "rgb_cam0"),
        "target_pose_frame": "event_cam1",
        "split": {"protocol": "imported exact legacy matched WP1/WP2 query and common-map reference lists",
            "map_stride": int(config["map_stride"]), "query_frames": qframes,
            "reference_frames": rframes, "query_absent_from_reference_list": True},
        "query_windows": query_windows}
    _write_json(out / "prepared_sequence.json", prepared)
    _write_csv(out / "query_selection.csv", query_windows)
    _write_csv(out / "reference_selection.csv",
               [{"frame": frame, "image": name} for frame, name in zip(rframes, reference_names)])
    _write_json(out / "camera_calibration_resolved.json", calibration)
    _verify_prepare_sources(config, data, out)
    _mark_stage(out, "prepare", fingerprint,
        [out / "prepared_sequence.json", out / "query_selection.csv",
         out / "reference_selection.csv", out / "camera_calibration_resolved.json"],
        {"query_count": len(query_names), "reference_count": len(reference_names),
         "reused_exact_legacy_matched_split": True})


def _prepare(config: dict, data: Path, out: Path, fingerprint: str) -> None:
    if _stage_done(out, "prepare", fingerprint):
        _verify_prepare_sources(config, data, out)
        print("prepare: verified outputs already complete; skipped")
        return
    reusable_root_value = config.get("reuse_prepared_from")
    if reusable_root_value:
        reusable_root = Path(reusable_root_value).expanduser().resolve()
        target_files = [out / "prepared_sequence.json", out / "query_selection.csv",
                        out / "reference_selection.csv", out / "camera_calibration_resolved.json"]
        if any(path.exists() for path in target_files):
            raise RuntimeError("Partial prepare outputs exist; preserving them rather than replacing them")
        metadata_path = reusable_root / "run_metadata.json"
        baseline_meta = json.loads(metadata_path.read_text())
        baseline_config = baseline_meta.get("config", {})
        compatible_fields = ("sequence", "data_root", "camera_calibration_zip", "camera_calibration_sha256",
            "query_count", "map_stride", "event_window_ms", "time_surface_tau_ms", "ransac_threshold_px",
            "success_position_m", "success_rotation_deg", "map_min_registered_images")
        if any(baseline_config.get(key) != config.get(key) for key in compatible_fields):
            raise RuntimeError("Prepared baseline differs in a selection, calibration, or evaluation protocol field")
        baseline_audit_path = reusable_root / "protocol_validation.json"
        configured_audit = config.get("reuse_prepared_audit_output")
        if not baseline_audit_path.is_file() and configured_audit:
            baseline_audit_path = Path(configured_audit).expanduser().resolve()
            if not baseline_audit_path.is_file():
                baseline_audit_path.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable,
                    str(ROOT / "scripts/analysis/dataset/audit_matched_sequence_wp1_wp2.py"),
                    "--run-root", str(reusable_root), "--output", str(baseline_audit_path)], check=True)
        if not baseline_audit_path.is_file():
            raise RuntimeError("Prepared baseline requires a passing read-only prepare-split audit")
        baseline_audit = json.loads(baseline_audit_path.read_text())
        audit_scope = _validate_reuse_audit(baseline_audit, int(config.get("query_count", 0)))
        _validate_stage_record(reusable_root, "prepare", baseline_meta["config_sha256"])
        _verify_prepare_sources(config, data, reusable_root)
        for source_name, target in zip(("prepared_sequence.json", "query_selection.csv",
                                        "reference_selection.csv", "camera_calibration_resolved.json"), target_files):
            shutil.copy2(reusable_root / source_name, target)
        prepared_reused = json.loads(target_files[0].read_text())
        prepared_reused = apply_query_window_metadata(prepared_reused, config)
        prepared_reused["config_sha256"] = fingerprint
        _write_json(target_files[0], prepared_reused)
        _write_csv(out / "query_selection.csv", prepared_reused["query_windows"])
        _verify_prepare_sources(config, data, out)
        _mark_stage(out, "prepare", fingerprint, target_files,
                    {"reused_from_audited_run": str(reusable_root),
                     "query_count": len(prepared_reused["query_windows"]),
                     "reference_count": len(prepared_reused["split"]["reference_frames"]),
                     "baseline_audit": str(baseline_audit_path),
                     "baseline_audit_scope_validated_as": audit_scope})
        print(f"prepare: reused audited split with {len(prepared_reused['query_windows'])} queries and "
              f"{len(prepared_reused['split']['reference_frames'])} references")
        return
    if config.get("legacy_query_list") or config.get("legacy_reference_list"):
        if not config.get("legacy_query_list") or not config.get("legacy_reference_list"):
            raise ValueError("legacy_query_list and legacy_reference_list must be configured together")
        _prepare_from_legacy_matched_lists(config, data, out, fingerprint)
        return
    calibration_zip = Path(config["camera_calibration_zip"]).expanduser().resolve()
    expected_calibration_hash = config.get("camera_calibration_sha256")
    if expected_calibration_hash and _sha256(calibration_zip) != expected_calibration_hash:
        raise ValueError("Official camera calibration archive hash does not match config")
    calibration = _load_camera_calibration(calibration_zip)
    rgb_ts = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    if rgb_ts.ndim != 1 or not len(rgb_ts) or np.any(np.diff(rgb_ts) <= 0):
        raise ValueError("RGB timestamps must be strictly increasing integer microseconds")
    gt_ts, gt_pos, gt_q = _read_gt(data / "stamped_groundtruth.txt")
    n_events, event_start, event_last = _validate_events(data / "events.h5")
    gt_frames, event_frames = _eligible_frames(data, rgb_ts, gt_ts, event_start, event_last)
    candidate_frames = [i for i in event_frames if i not in set(range(0, len(rgb_ts), int(config["map_stride"]))) ]
    query_count = min(int(config["query_count"]), len(candidate_frames))
    if query_count < 3:
        raise ValueError(f"Only {query_count} eligible non-reference frames; need at least 3 for a pilot")
    picks = np.linspace(0, len(candidate_frames) - 1, query_count).round().astype(int)
    query_frames = sorted({candidate_frames[i] for i in picks})
    ref_set = set(range(0, len(rgb_ts), int(config["map_stride"]))) & set(gt_frames)
    ref_frames = sorted(ref_set - set(query_frames))
    if len(ref_frames) < int(config.get("map_min_registered_images", 30)):
        raise ValueError(f"Only {len(ref_frames)} GT-covered reference images before SfM")
    query_names = [f"frame_{i:010d}.png" for i in query_frames]
    ref_names = [f"frame_{i:010d}.png" for i in ref_frames]
    if set(query_names) & set(ref_names):
        raise AssertionError("Query/map image leakage in deterministic split")
    windows = []
    for i in query_frames:
        start, end = event_window_bounds(int(rgb_ts[i]), config.get("event_window_ms", 10),
                                         config.get("event_window_alignment", "trailing"))
        windows.append({"frame": i, "query": f"frame_{i:010d}.png", "timestamp_us": int(rgb_ts[i]),
            "window_start_us": start, "window_end_us_exclusive": end,
            "window_alignment": config.get("event_window_alignment", "trailing"),
            "window_duration_ms": config.get("event_window_ms", 10)})
    metadata = {
        "sequence": config["sequence"], "config_sha256": fingerprint,
        "archive_data_root": str(data), "rgb_images": len(rgb_ts), "rgb_timestamp_range_us": [int(rgb_ts[0]), int(rgb_ts[-1])],
        "event_count": n_events, "event_timestamp_range_us": [event_start, event_last],
        "window_alignment": config.get("event_window_alignment", "trailing"),
        "event_window_ms": config.get("event_window_ms", 10),
        "groundtruth_count": len(gt_ts), "groundtruth_timestamp_range_us": [int(gt_ts[0]), int(gt_ts[-1])],
        "gt_covered_rgb_frames": len(gt_frames), "event_window_eligible_frames": len(event_frames),
        "camera_calibration": calibration,
        "source_integrity": {"camera_calibration_sha256": _sha256(calibration_zip),
                              "events_h5_bytes": (data / "events.h5").stat().st_size,
                              "rgb_timestamps_sha256": _sha256(data / "images_timestamps.txt"),
                              "groundtruth_sha256": _sha256(data / "stamped_groundtruth.txt")},
        "hand_eye_policy": "never reapply; official calibration README says released GT already includes site-specific hand-eye",
        "released_ground_truth_frame_assumption": config.get("released_ground_truth_frame", "rgb_cam0"),
        "target_pose_frame": "event_cam1",
        "split": {"protocol": "12 (configurable) evenly spaced event/GT-eligible RGB frames, excluding the strided reference list; map references sampled every map_stride index from GT-covered frames",
                  "map_stride": int(config["map_stride"]), "query_frames": query_frames,
                  "reference_frames": ref_frames, "query_absent_from_reference_list": True},
        "query_windows": windows,
    }
    _write_json(out / "prepared_sequence.json", metadata)
    _write_csv(out / "query_selection.csv", windows)
    _write_csv(out / "reference_selection.csv", [{"frame": i, "image": name} for i, name in zip(ref_frames, ref_names)])
    _write_json(out / "camera_calibration_resolved.json", calibration)
    _mark_stage(out, "prepare", fingerprint,
                [out / "prepared_sequence.json", out / "query_selection.csv",
                 out / "reference_selection.csv", out / "camera_calibration_resolved.json"],
                {"query_count": len(query_frames), "reference_count": len(ref_frames), "event_count": n_events})
    print(f"prepare: {len(query_frames)} queries, {len(ref_frames)} map references, {n_events:,} events")


def _verify_prepare_sources(config: dict, data: Path, out: Path) -> None:
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    source = prepared["source_integrity"]
    calibration = Path(config["camera_calibration_zip"])
    checks = {
        "camera_calibration_sha256": _sha256(calibration),
        "events_h5_bytes": (data / "events.h5").stat().st_size,
        "rgb_timestamps_sha256": _sha256(data / "images_timestamps.txt"),
        "groundtruth_sha256": _sha256(data / "stamped_groundtruth.txt"),
    }
    if source != checks:
        raise RuntimeError("Source inputs changed since prepare; use a new versioned output root")
    legacy_sources = prepared.get("legacy_matched_split_sources")
    if legacy_sources:
        for key, path_key in (("query_list_sha256", "query_list"),
                              ("reference_list_sha256", "reference_list")):
            source_path = Path(legacy_sources[path_key])
            if not source_path.is_file() or _sha256(source_path) != legacy_sources.get(key):
                raise RuntimeError(f"Legacy matched split source changed since prepare: {source_path}")


def _sim3(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    if source.ndim != 2 or source.shape != target.shape or source.shape[0] < 3 or source.shape[1] != 3:
        raise ValueError("Sim(3) needs at least three paired 3D camera centers")
    ms, mt = source.mean(axis=0), target.mean(axis=0)
    x, y = source - ms, target - mt
    cov = x.T @ y / len(source)
    u, s, vt = np.linalg.svd(cov)
    corr = np.eye(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        corr[-1, -1] = -1
    rot = vt.T @ corr @ u.T
    var = np.mean(np.sum(x * x, axis=1))
    if not np.isfinite(var) or var < 1e-12:
        raise ValueError("Degenerate reference-camera trajectory cannot support Sim(3)")
    scale = float(np.sum(s * np.diag(corr)) / var)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid Sim(3) scale {scale}")
    return float(scale), rot, mt - scale * rot @ ms


def _interpolate_gt(frame: int, rgb_ts: np.ndarray, gt_ts: np.ndarray,
                    gt_pos: np.ndarray, gt_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trajectory = GroundTruth.from_arrays(gt_ts, gt_pos, gt_q)
    pos, rot = trajectory.interpolate_rgb(int(rgb_ts[frame]))
    return pos, rot.as_matrix()


def _map_camera_pose(image) -> tuple[np.ndarray, np.ndarray]:
    pose = image.cam_from_world()
    R_wc = pose.rotation.matrix().T
    center = -R_wc @ np.asarray(pose.translation, dtype=float)
    return center, R_wc


def _map_quality_metrics(reconstruction_obj) -> dict:
    tracks = [int(point.track.length()) for point in reconstruction_obj.points3D.values()]
    errors = [float(point.error) for point in reconstruction_obj.points3D.values()
              if bool(point.has_error()) and np.isfinite(float(point.error))]
    return {"observations": int(reconstruction_obj.compute_num_observations()),
            "mean_track_length": float(reconstruction_obj.compute_mean_track_length()),
            "mean_observations_per_registered_image": float(
                reconstruction_obj.compute_mean_observations_per_reg_image()),
            "mean_reprojection_error_px": float(reconstruction_obj.compute_mean_reprojection_error()),
            "track_length_min_median_p95_max": ([int(min(tracks)), float(np.median(tracks)),
                float(np.percentile(tracks, 95)), int(max(tracks))] if tracks else []),
            "point_reprojection_error_px_median_p95": ([float(np.median(errors)),
                float(np.percentile(errors, 95))] if errors else [])}


def _alignment_unavailable_record(reason_code: str, reason: str,
                                  camera_count: int, singular_values=None,
                                  released_gt_frame: str = "rgb_cam0") -> dict:
    """Represent a failed GT diagnostic without implying an alignment exists."""
    if released_gt_frame not in ("rgb_cam0", "event_cam1"):
        raise ValueError(f"Unsupported released GT frame: {released_gt_frame}")
    result = {
        "schema_version": 1,
        "alignment_geometry_version": 2,
        "status": "unavailable",
        "alignment_available": False,
        "reason_code": reason_code,
        "reason": reason,
        "map_registered_reference_cameras": camera_count,
        "released_gt_frame_assumption": released_gt_frame,
        "target_localization_frame": "event_cam1",
        "interpretation": (
            f"released GT assumed {released_gt_frame}; reference alignment "
            "is evaluated in event_cam1 coordinates; unavailable alignment "
            "is not a localization failure"
        ),
        "gt_accuracy_and_recall": "withheld; no valid alignment available",
    }
    if singular_values is not None:
        result["camera_center_singular_values"] = [float(x) for x in singular_values]
    return result


def _gt_world_rgb(frame: int, frame_kind: str, rgb_ts: np.ndarray,
                  gt_ts: np.ndarray, gt_pos: np.ndarray, gt_q: np.ndarray,
                  T_event_rgb: np.ndarray,
                  released_gt_frame: str) -> tuple[np.ndarray, np.ndarray]:
    """Return a released GT pose expressed in RGB or event camera coordinates.

    The raw released trajectory is interpreted according to
    released_gt_frame. Extrinsic translation is applied only in metric world
    coordinates, never to arbitrary-scale COLMAP map coordinates.
    """
    if released_gt_frame not in ("rgb_cam0", "event_cam1"):
        raise ValueError(f"Unsupported released GT frame: {released_gt_frame}")

    center_raw, R_raw = _interpolate_gt(frame, rgb_ts, gt_ts, gt_pos, gt_q)
    rotation_raw = Rotation.from_matrix(R_raw)

    if frame_kind == "rgb":
        if released_gt_frame == "rgb_cam0":
            return center_raw, R_raw
        center_rgb, rotation_rgb = event_pose_to_rgb(
            center_raw, rotation_raw, T_event_rgb
        )
        return center_rgb, rotation_rgb.as_matrix()

    if frame_kind == "event":
        if released_gt_frame == "event_cam1":
            return center_raw, R_raw
        center_event, rotation_event = rgb_pose_to_event(
            center_raw, rotation_raw, T_event_rgb
        )
        return center_event, rotation_event.as_matrix()

    raise ValueError(f"Unsupported requested GT frame kind: {frame_kind}")


def _chordal_mean_rotation(rotations: list[np.ndarray]) -> np.ndarray:
    """Project the mean of SO(3) matrices onto SO(3) via SVD."""
    M = np.sum(rotations, axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def _frame_alignment_hypotheses(map_dir: Path, prepared: dict, data: Path,
                                calibration: dict, out: Path,
                                released_gt_frame: str = "rgb_cam0") -> None:
    """Fit map-to-world Sim(3) in RGB coordinates and assess alignment in event coordinates."""
    if released_gt_frame not in ("rgb_cam0", "event_cam1"):
        raise ValueError(f"Unsupported released GT frame: {released_gt_frame}")

    rgb_ts = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    gt_ts, gt_pos, gt_q = _read_gt(data / "stamped_groundtruth.txt")
    T = np.asarray(calibration["T_event_rgb"], dtype=float)

    rec = pycolmap.Reconstruction(str(map_dir))
    names, map_centers, map_rotations = [], [], []
    for im in rec.images.values():
        center, rot = _map_camera_pose(im)
        names.append(im.name)
        map_centers.append(center)
        map_rotations.append(rot)

    if set(names) & {q["query"] for q in prepared["query_windows"]}:
        raise RuntimeError("Held-out query image registered in shared map")

    ref_frames = {int(x) for x in prepared["split"]["reference_frames"]}
    unexpected = {_frame_index(name) for name in names} - ref_frames
    if unexpected:
        raise RuntimeError(
            f"Map registered images outside the reference-frame split: "
            f"{sorted(unexpected)[:10]}"
        )

    source = np.asarray(map_centers, dtype=float)
    rotations = np.asarray(map_rotations, dtype=float)

    def unavailable(reason_code: str, reason: str, singular_values=None) -> None:
        _write_json(
            out / "frame_alignment_hypotheses.json",
            _alignment_unavailable_record(
                reason_code, reason, len(names), singular_values,
                released_gt_frame=released_gt_frame,
            ),
        )

    if len(names) < 3:
        unavailable(
            "insufficient_reference_cameras",
            "Fewer than three registered reference cameras; "
            "reference-only GT alignment is unavailable",
        )
        return

    try:
        singular = np.linalg.svd(source - source.mean(axis=0), compute_uv=False)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
        unavailable(
            "alignment_numerical_failure",
            f"Reference-only GT alignment could not be computed: "
            f"{type(exc).__name__}: {exc}",
        )
        return

    if singular[0] <= 1e-9 or singular[1] / singular[0] < 1e-3:
        unavailable(
            "nearly_collinear_reference_camera_centers",
            "Reference camera centers are nearly collinear; "
            "reference-only GT alignment is ambiguous",
            singular,
        )
        return

    try:
        valid = []
        for i, name in enumerate(names):
            frame = _frame_index(name)
            try:
                # Sim(3) must map COLMAP RGB camera centres to metric RGB GT
                # centres. In particular, do not apply the metric extrinsic
                # translation to arbitrary-scale map coordinates.
                c_rgb, R_rgb = _gt_world_rgb(
                    frame, "rgb", rgb_ts, gt_ts, gt_pos, gt_q, T,
                    released_gt_frame,
                )
                # Independently retain the GT pose in the target event frame
                # for the reference residual and R_off calculation.
                c_event, R_event = _gt_world_rgb(
                    frame, "event", rgb_ts, gt_ts, gt_pos, gt_q, T,
                    released_gt_frame,
                )
            except GroundTruthError:
                continue
            valid.append((i, c_rgb, R_rgb, c_event, R_event))

        if len(valid) < 3:
            raise ValueError(
                "Fewer than three registered reference cameras have valid, gap-safe GT"
            )

        indices = np.asarray([x[0] for x in valid], dtype=int)
        targets_rgb = np.asarray([x[1] for x in valid], dtype=float)
        target_rot_rgb = np.asarray([x[2] for x in valid], dtype=float)
        targets_event = np.asarray([x[3] for x in valid], dtype=float)
        target_rot_event = np.asarray([x[4] for x in valid], dtype=float)

        # Map coordinates are arbitrary-scale RGB camera coordinates.
        # The target is metric RGB GT, not event GT.
        scale, R_align, translation = _sim3(source[indices], targets_rgb)

        aligned_centers_rgb = (
            scale * (R_align @ source[indices].T)
        ).T + translation
        aligned_rotations_rgb = np.einsum(
            "ij,njk->nik", R_align, rotations[indices]
        )

        # Convert aligned metric RGB reference poses into event-camera poses.
        aligned_centers_event = []
        aligned_rotations_event = []
        for center_rgb, rotation_rgb in zip(
            aligned_centers_rgb, aligned_rotations_rgb
        ):
            center_event, rotation_event = rgb_pose_to_event(
                center_rgb, Rotation.from_matrix(rotation_rgb), T
            )
            aligned_centers_event.append(center_event)
            aligned_rotations_event.append(rotation_event.as_matrix())

        aligned_centers_event = np.asarray(aligned_centers_event)
        aligned_rotations_event = np.asarray(aligned_rotations_event)

        # Estimate orientation offset only from registered reference cameras.
        R_off = _chordal_mean_rotation([
            target.T @ aligned
            for target, aligned in zip(
                target_rot_event, aligned_rotations_event
            )
        ])
        corrected_rotations_event = np.einsum(
            "nij,jk->nik", aligned_rotations_event, R_off.T
        )

        # The quality gate is evaluated in the target event-camera frame.
        pos_err = np.linalg.norm(
            aligned_centers_event - targets_event, axis=1
        )
        rot_err = np.degrees([
            Rotation.from_matrix(target.T @ aligned).magnitude()
            for target, aligned in zip(
                target_rot_event, corrected_rotations_event
            )
        ])

        rows = {
            "rgb": {
                "map_registered_reference_cameras": len(valid),
                "excluded_reference_cameras_invalid_gt": len(names) - len(valid),
                "sim3_scale": float(scale),
                "sim3_rotation": R_align.tolist(),
                "rotation_offset_R_off": R_off.tolist(),
                "sim3_translation_m": translation.tolist(),
                "position_residual_median_p95": [
                    float(np.median(pos_err)),
                    float(np.percentile(pos_err, 95)),
                ],
                "rotation_residual_deg_median_p95": [
                    float(np.median(rot_err)),
                    float(np.percentile(rot_err, 95)),
                ],
            }
        }

    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
        unavailable(
            "alignment_numerical_failure",
            f"Reference-only GT alignment could not be computed: "
            f"{type(exc).__name__}: {exc}",
            singular,
        )
        return

    _write_json(out / "frame_alignment_hypotheses.json", {
        "schema_version": 1,
        "alignment_geometry_version": 2,
        "status": "available",
        "alignment_available": True,
        "interpretation": (
            "map-to-world Sim(3) fitted from COLMAP RGB reference poses to "
            "metric RGB GT poses; reference residuals and R_off evaluated "
            "in event_cam1 coordinates; only registered reference cameras "
            "are used"
        ),
        "released_gt_frame_assumption": released_gt_frame,
        "target_localization_frame": "event_cam1",
        "rgb_gt_hypothesis": rows["rgb"],
        "review_required": False,
    })


def _build_map(config: dict, data: Path, out: Path, fingerprint: str) -> None:
    if not _stage_done(out, "prepare", fingerprint):
        raise RuntimeError("Run --stage prepare before map")
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    camera = json.loads((out / "camera_calibration_resolved.json").read_text())
    ref_names = [r["image"] for r in csv.DictReader((out / "reference_selection.csv").open())]
    initial_pair_names = config.get("initial_pair_images")
    auto_initialization = config.get("initial_pair_strategy") == "automatic_verified_geometry"
    if initial_pair_names and auto_initialization:
        raise ValueError("Configure either initial_pair_images or initial_pair_strategy, not both")
    if config.get("initial_pair_strategy") not in (None, "automatic_verified_geometry"):
        raise ValueError(f"Unsupported initial_pair_strategy: {config.get('initial_pair_strategy')!r}")
    if auto_initialization and config.get("pair_generation", "exhaustive") != "hybrid":
        raise ValueError("Automatic verified-geometry initialization requires hybrid pair generation")
    if initial_pair_names and config.get("pair_generation", "exhaustive") != "hybrid":
        raise ValueError("initial_pair_images is supported only for the hybrid pair strategy")
    isolation_snapshot_path = out / "isolation_snapshot.json"
    if initial_pair_names or auto_initialization:
        if (not isinstance(initial_pair_names, list) or len(initial_pair_names) != 2
                or initial_pair_names[0] == initial_pair_names[1]
                or any(not isinstance(name, str) for name in initial_pair_names)) if initial_pair_names else False:
            raise ValueError("initial_pair_images must be an ordered list of two distinct filenames")
        protected_roots = config.get("isolation_roots", {})
        if not protected_roots:
            raise ValueError("Automatic/forced hybrid initialization requires isolation_roots")
        if initial_pair_names and set(protected_roots) != {"exhaustive_baseline", "hybrid_v1"}:
            raise ValueError("Forced-pair hybrid config must snapshot the exhaustive baseline and hybrid_v1")
        if isolation_snapshot_path.exists():
            existing_snapshot = json.loads(isolation_snapshot_path.read_text())
            validate_isolation_snapshot(existing_snapshot, protected_roots, out)
            verify_isolation_snapshot(existing_snapshot)
        else:
            snapshot = capture_isolation_snapshot(protected_roots, out)
            validate_isolation_snapshot(snapshot, protected_roots, out)
            _write_json(isolation_snapshot_path, snapshot)
            validate_isolation_snapshot(json.loads(isolation_snapshot_path.read_text()), protected_roots, out)
            verify_isolation_snapshot(json.loads(isolation_snapshot_path.read_text()))
        if initial_pair_names and (out / "map/reconstruction/images.bin").is_file() and not (
                out / "map/initialization_options.json").is_file():
            raise RuntimeError("Existing hybrid_v2 reconstruction lacks forced-initialization evidence; "
                               "preserve it and use a clean hybrid_v2 output root")
    if initial_pair_names:
        if not set(initial_pair_names) <= set(ref_names):
            raise ValueError("initial_pair_images must refer to selected map reference filenames")
        if ref_names.index(initial_pair_names[0]) == ref_names.index(initial_pair_names[1]):
            raise ValueError("initial_pair_images must name two distinct selected references")
    if _stage_done(out, "map", fingerprint):
        if initial_pair_names:
            audit_hybrid_v2_map(out)
        elif auto_initialization:
            audit_hybrid_auto_map(out)
        print("map: verified outputs already complete; skipped")
        return
    stage = out / "map"
    stage.mkdir(parents=True, exist_ok=True)
    features, pairs, matches = stage / "map_superpoint.h5", stage / "map_pairs.txt", stage / "map_matches_lightglue.h5"
    map_dir = stage / "reconstruction"
    if map_dir.exists() and any(map_dir.iterdir()):
        required_map = [map_dir / "images.bin", map_dir / "cameras.bin", map_dir / "points3D.bin"]
        if not all(p.is_file() for p in required_map):
            stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
            archive = stage / f"reconstruction_incomplete_{stamp}"
            suffix = 1
            while archive.exists():
                archive = stage / f"reconstruction_incomplete_{stamp}_{suffix}"
                suffix += 1
            map_dir.rename(archive)
            print(f"map: preserved incomplete COLMAP output at {archive}; restarting reconstruction stage", flush=True)
            return _build_map(config, data, out, fingerprint)
        try:
            rec_existing = pycolmap.Reconstruction(str(map_dir))
        except Exception as exc:
            raise RuntimeError(f"Could not validate existing map at {map_dir}; use a new run version") from exc
        registered_existing = {im.name for im in rec_existing.images.values()}
        if registered_existing & {q["query"] for q in prepared["query_windows"]}:
            raise RuntimeError("Existing map contains held-out query images")
        if registered_existing - set(ref_names):
            raise RuntimeError("Existing map registered an image outside the selected reference set")
        if len(registered_existing) < int(config.get("map_min_registered_images", 30)) or rec_existing.num_points3D() == 0:
            raise RuntimeError("Existing map fails minimum registration/point validation; use a new run version")
        if auto_initialization:
            reuse_info = _validate_interrupted_hybrid_auto_map(out, config, prepared)
            if registered_existing != set(
                    line.strip() for line in (stage / "registered_reference_images.txt").read_text().splitlines()
                    if line.strip()):
                raise RuntimeError("Saved registered-reference list disagrees with the COLMAP reconstruction")
        else:
            reuse_info = _validate_reusable_map_inputs(out, prepared, registered_existing)
        registered_file = stage / "registered_reference_images.txt"
        if not registered_file.exists():
            registered_file.write_text("".join(f"{n}\n" for n in sorted(registered_existing)))
        stats = stage / "map_statistics.json"
        if not stats.exists():
            recovered_minimum = int(config.get("map_min_registered_images", 30))
            _write_json(stats, {"registered_reference_images": len(registered_existing),
                                "input_reference_images": len(ref_names), "points3D": rec_existing.num_points3D(),
                                "map_quality": _map_quality_metrics(rec_existing),
                                "registered_query_overlap": 0, "map_path": str(map_dir),
                                "reconstruction_summary": str(rec_existing.summary()),
                                "minimum_registered_images": recovered_minimum,
                                "minimum_registration_passed": len(registered_existing) >= recovered_minimum
                                    and rec_existing.num_points3D() > 0,
                                "resumed_from_existing_validated_reconstruction": True})
        existing_alignment_path = out / "frame_alignment_hypotheses.json"
        existing_alignment = (
            json.loads(existing_alignment_path.read_text())
            if existing_alignment_path.is_file() else {}
        )
        if (
            existing_alignment.get("released_gt_frame_assumption")
            != config.get("released_ground_truth_frame", "rgb_cam0")
            or existing_alignment.get("alignment_geometry_version") != 2
        ):
            _frame_alignment_hypotheses(
                map_dir, prepared, data, camera, out,
                config.get('released_ground_truth_frame', 'rgb_cam0')
            )
        # Legacy runs may not have these bookkeeping JSON files. The saved
        # pair list, matches, reconstruction, and statistics are validated
        # independently above; never fabricate missing metadata or timings.
        recovered_outputs = [features, pairs, matches, *required_map, registered_file,
                             map_dir / "database.db", stats, out / "frame_alignment_hypotheses.json"]
        recovered_outputs.extend(path for path in (map_dir / "rigs.bin", map_dir / "frames.bin")
                                 if path.is_file())
        recovered_outputs.extend(path for path in (
            stage / "pair_generation_metadata.json",
            stage / "pair_generation_statistics.json") if path.is_file())
        recovered_outputs.extend(_hybrid_map_additional_outputs(config, stage))
        if initial_pair_names:
            # The audit validates the option record, verified database geometry,
            # LightGlue match, and COLMAP log against this exact reconstruction.
            audit_hybrid_v2_map(out)
            recovered_outputs.extend([stage / "initialization_options.json",
                stage / "hybrid_v2_audit.json", isolation_snapshot_path])
        elif auto_initialization:
            recovered_outputs.extend([stage / "initialization_selection.json",
                stage / "initialization_options.json", stage / "hybrid_auto_initialization_audit.json",
                isolation_snapshot_path])
        _mark_stage(out, "map", fingerprint, recovered_outputs,
                    {"registered": len(registered_existing), "points3D": rec_existing.num_points3D(),
                     "resumed_from_existing_validated_reconstruction": True,
                     "reused_existing_map_inputs": reuse_info})
        print(f"map: resumed validated {config.get('pair_generation', 'exhaustive')} reconstruction with "
              f"{len(registered_existing)} images and {reuse_info['map_pair_count']} saved pairs")
        return
    for intermediate in (features, matches):
        if intermediate.exists():
            try:
                with h5py.File(intermediate, "r") as h5:
                    if len(h5) == 0:
                        intermediate.unlink()
            except OSError:
                intermediate.unlink()
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    feature_start = time.perf_counter()
    reused_feature_source = config.get("reuse_superpoint_features_from")
    reuse_validation_path = stage / "superpoint_reuse_validation.json"
    if reused_feature_source:
        source = Path(reused_feature_source).expanduser().resolve()
        current_metadata = json.loads((out / "run_metadata.json").read_text())
        reuse_validation = _validate_reusable_superpoint_source(
            source, ref_names, prepared, current_metadata.get("software", {}).get("hloc_revision", ""),
            Path(config["reuse_prepared_audit_output"]) if config.get("reuse_prepared_audit_output") else None)
        if features.is_symlink():
            if features.resolve() != source:
                raise RuntimeError("Existing SuperPoint feature symlink points to a different source")
        elif features.exists():
            raise RuntimeError("A local SuperPoint feature file conflicts with the configured reusable source")
        else:
            features.symlink_to(source)
        reuse_validation["hybrid_feature_path"] = str(features)
        _write_json(reuse_validation_path, reuse_validation)
        print(f"map: reused validated SuperPoint file via symlink: {source}", flush=True)
    else:
        extract_features.main(extract_features.confs["superpoint_aachen"], data / "images", stage,
                              image_list=ref_names, feature_path=features, overwrite=False)
    feature_seconds = time.perf_counter() - feature_start
    with h5py.File(features, "r") as h5:
        absent = sorted(set(ref_names) - set(h5.keys()))
    if absent:
        raise RuntimeError(f"Missing reference features: {absent[:8]}")
    pair_stats = {"strategy": "exhaustive"}
    pair_start = time.perf_counter()
    strategy = config.get("pair_generation", "exhaustive")
    if strategy == "exhaustive":
        pairs_from_exhaustive.main(pairs, image_list=ref_names)
        pair_stats.update({"exhaustive_possible_pairs": len(ref_names) * (len(ref_names) - 1) // 2,
                           "final_unique_pairs": len(ref_names) * (len(ref_names) - 1) // 2,
                           "pair_generation_seconds": time.perf_counter() - pair_start})
    elif strategy == "hybrid":
        pair_stats = generate_pairs(ref_names, int(config.get("temporal_neighbors", 10)),
                                    int(config.get("retrieval_top_k", 20)), data / "images", stage,
                                    additional_pairs=[initial_pair_names] if initial_pair_names else [])
    else:
        raise ValueError(f"Unsupported pair_generation strategy: {strategy}")
    pair_stats["superpoint_feature_seconds"] = 0.0 if reused_feature_source else feature_seconds
    pair_stats["superpoint_reuse_validation_seconds"] = feature_seconds if reused_feature_source else 0.0
    pair_stats["superpoint_features_reused"] = bool(reused_feature_source and features.is_symlink())
    _write_json(stage / "pair_generation_metadata.json", pair_stats)
    _write_json(stage / "pair_generation_statistics.json", pair_stats)
    expected_pair_set = set()
    with pairs.open() as stream:
        for line in stream:
            fields = line.split()
            if len(fields) != 2 or fields[0] == fields[1] or not set(fields) <= set(ref_names):
                raise RuntimeError(f"Invalid reference pair row: {line.rstrip()}")
            pair = tuple(fields)
            if pair in expected_pair_set:
                raise RuntimeError(f"Duplicate pair in generated file: {pair}")
            expected_pair_set.add(pair)
    if len(expected_pair_set) != pair_stats.get("final_unique_pairs"):
        raise RuntimeError("Pair file count disagrees with pair-generation metadata")
    match_start = time.perf_counter()
    match_features.main(match_features.confs["superpoint+lightglue"], pairs, features,
                        matches=matches, features_ref=features, overwrite=False)
    matching_seconds = time.perf_counter() - match_start
    image_options = {"camera_model": "OPENCV", "camera_params": ",".join(f"{x:.12g}" for x in camera["cam0_opencv"])}
    mapper_options = {"num_threads": 8, "min_num_matches": 15,
                      "ba_refine_focal_length": False, "ba_refine_principal_point": False,
                      "ba_refine_extra_params": False, "multiple_models": False, "max_num_models": 1,
                      "random_seed": int(config.get("mapper_seed", 42))}
    map_dir.mkdir(parents=True, exist_ok=True)
    database = map_dir / "database.db"
    pycolmap.logging.set_log_destination(pycolmap.logging.INFO, map_dir / "colmap.LOG.")
    db_start = time.perf_counter()
    reconstruction.create_empty_db(database)
    reconstruction.import_images(data / "images", database, pycolmap.CameraMode.SINGLE,
                                 ref_names, image_options)
    image_ids = reconstruction.get_image_ids(database)
    with pycolmap.Database.open(database) as db:
        reconstruction.import_features(image_ids, db, features)
        reconstruction.import_matches(image_ids, db, pairs, matches, None, False)
    database_import_seconds = time.perf_counter() - db_start
    verification_start = time.perf_counter()
    reconstruction.estimation_and_geometric_verification(database, pairs, True)
    verification_seconds = time.perf_counter() - verification_start
    mapper_start = time.perf_counter()
    reconstruction_options: dict | pycolmap.IncrementalPipelineOptions = mapper_options
    auto_selection_path = stage / "initialization_selection.json"
    auto_options_path = stage / "initialization_options.json"
    selected_initial_pair: list[str] | None = None
    if initial_pair_names:
        if len(initial_pair_names) != 2 or initial_pair_names[0] == initial_pair_names[1]:
            raise ValueError("initial_pair_images must contain exactly two distinct selected references")
        initial_pair = tuple(initial_pair_names)
        canonical_initial_pair = (initial_pair if ref_names.index(initial_pair[0]) < ref_names.index(initial_pair[1])
                                  else (initial_pair[1], initial_pair[0]))
        if canonical_initial_pair not in expected_pair_set:
            raise RuntimeError(f"Forced COLMAP initialization pair is absent from map pairs: {canonical_initial_pair}")
        image_ids = reconstruction.get_image_ids(database)
        pipeline_options, resolved_ids = _pipeline_options_with_initial_pair(
            mapper_options, list(initial_pair), image_ids)
        with pycolmap.Database.open(database) as db:
            geometry = db.read_two_view_geometry(resolved_ids[initial_pair[0]], resolved_ids[initial_pair[1]])
            verified_inliers = len(geometry.inlier_matches)
            geometry_config = geometry.config
        minimum_init_inliers = int(pipeline_options.mapper.init_min_num_inliers)
        geometry_config_name = two_view_geometry_configuration_name(geometry_config)
        if (geometry_config_name != "CALIBRATED"
                or verified_inliers < minimum_init_inliers):
            raise RuntimeError("Forced initialization pair did not pass calibrated COLMAP verification "
                               f"with the unchanged mapper minimum ({geometry_config_name}, {verified_inliers}; "
                               f"minimum {minimum_init_inliers})")
        with h5py.File(matches, "r") as match_file:
            match_key, _ = find_pair(match_file, *initial_pair)
            if match_key not in match_file or "matches0" not in match_file[match_key]:
                raise RuntimeError("LightGlue match group is absent for the forced initialization pair")
            initial_lightglue_count = int(np.count_nonzero(
                match_file[match_key]["matches0"][:] >= 0))
        if initial_lightglue_count < 1:
            raise RuntimeError("LightGlue produced no matches for the forced initialization pair")
        pipeline_options_snapshot = pipeline_options.todict()
        _write_json(stage / "initialization_options.json", {
            "option_container": "pycolmap.IncrementalPipelineOptions",
            "initial_pair": {"image_names": list(initial_pair), "database_image_ids": resolved_ids,
                "canonical_pair": list(canonical_initial_pair), "lightglue_matches": initial_lightglue_count,
                "colmap_verified_inliers": verified_inliers,
                "geometry_configuration": geometry_config_name},
            "pipeline_options": {"init_image_id1": int(pipeline_options.init_image_id1),
                "init_image_id2": int(pipeline_options.init_image_id2),
                "min_num_matches": int(pipeline_options.min_num_matches),
                "num_threads": int(pipeline_options.num_threads),
                "multiple_models": bool(pipeline_options.multiple_models),
                "max_num_models": int(pipeline_options.max_num_models),
                "random_seed": int(pipeline_options.random_seed),
                "ba_refine_focal_length": bool(pipeline_options.ba_refine_focal_length),
                "ba_refine_principal_point": bool(pipeline_options.ba_refine_principal_point),
                "ba_refine_extra_params": bool(pipeline_options.ba_refine_extra_params),
                "mapper_init_min_num_inliers": minimum_init_inliers},
            "settings_passed_unchanged": True,
            "database_created_fresh_and_pair_reverified": True,
            "pipeline_options_todict_initial_pair_ids": {
                "init_image_id1": int(pipeline_options_snapshot["init_image_id1"]),
                "init_image_id2": int(pipeline_options_snapshot["init_image_id2"])}})
        reconstruction_options = pipeline_options
    if auto_initialization:
        pair_rows = [tuple(line.split()) for line in pairs.read_text().splitlines() if line.strip()]
        image_ids = reconstruction.get_image_ids(database)
        mapper_init_minimum = int(pycolmap.IncrementalMapperOptions().init_min_num_inliers)
        thresholds = InitializationThresholds(
            minimum_verified_inliers=max(int(config.get("initialization_min_verified_inliers", 100)),
                                         mapper_init_minimum),
            minimum_cheirality_fraction=float(config.get("initialization_min_cheirality_fraction", 0.60)),
            minimum_median_parallax_deg=float(config.get("initialization_min_median_parallax_deg", 1.0)),
            maximum_median_parallax_deg=float(config.get("initialization_max_median_parallax_deg", 60.0)),
            minimum_grid_cells_per_image=int(config.get("initialization_min_grid_cells", 4)))
        with pycolmap.Database.open(database) as db:
            ranked, evaluated = rank_fresh_database_candidates(pair_rows, db, image_ids,
                features, matches, camera["cam0_opencv"], thresholds)
        fallback_limit = int(config.get("initialization_fallback_limit", 8))
        if fallback_limit < 1:
            raise ValueError("initialization_fallback_limit must be positive")
        if not ranked:
            _write_json(auto_selection_path, {"schema_version": 1, "status": "no_eligible_pair",
                "selection_source": "hybrid_candidate_graph_and_fresh_verified_database",
                "baseline_results_used": False, "baseline_matches_or_geometry_used": False,
                "candidate_count": len(pair_rows), "evaluated_pair_count": len(evaluated),
                "evaluated": evaluated})
            raise RuntimeError("No hybrid candidate pair met automatic initialization geometry thresholds")
        candidates = ranked[:fallback_limit]
        selection = {"schema_version": 1, "status": "ranking_complete",
            "selection_source": "hybrid_candidate_graph_and_fresh_verified_database",
            "baseline_results_used": False, "baseline_matches_or_geometry_used": False,
            "candidate_count": len(pair_rows), "evaluated_pair_count": len(evaluated),
            "eligible_candidate_count": len(ranked), "fallback_limit": fallback_limit,
            "quality_model": {"components": {"verified_support": 0.30,
                "verified_to_lightglue_ratio": 0.20, "two_image_spatial_coverage": 0.20,
                "triangulation_parallax": 0.20, "cheirality_fraction": 0.10},
                "eligibility_thresholds": thresholds.__dict__,
                "ordering": "score desc, match ratio desc, verified inliers desc, median parallax desc, image filenames asc"},
            "ranked_candidates": candidates, "evaluated": evaluated, "attempts": []}
        _write_json(auto_selection_path, selection)
        min_init_inliers = mapper_init_minimum
        rec = None
        for rank, candidate in enumerate(candidates, start=1):
            names = list(candidate["image_names"])
            options, resolved_ids = _pipeline_options_with_initial_pair(mapper_options, names, image_ids)
            attempt_dir = stage / "initialization_attempts" / f"attempt_{rank:02d}"
            if attempt_dir.exists():
                suffix = 1
                while (attempt_dir.parent / f"attempt_{rank:02d}_retry_{suffix:02d}").exists():
                    suffix += 1
                attempt_dir = attempt_dir.parent / f"attempt_{rank:02d}_retry_{suffix:02d}"
            hloc_options = options.todict()
            attempt_rec = reconstruction.run_reconstruction(
                attempt_dir, database, data / "images", True, hloc_options
            )
            attempt_registered = ({image.name for image in attempt_rec.images.values()}
                                  if attempt_rec is not None else set())
            succeeded = (attempt_rec is not None and set(names) <= attempt_registered
                and attempt_rec.num_reg_images() >= int(config.get("map_min_registered_images", 30))
                and attempt_rec.num_points3D() > 0)
            selection["attempts"].append({"rank": rank, "image_names": names,
                "database_image_ids": resolved_ids, "quality_score": candidate["quality_score"],
                "verified_inliers": candidate["verified_inliers"], "success": bool(succeeded),
                "registered_images": len(attempt_registered),
                "points3D": int(attempt_rec.num_points3D()) if attempt_rec is not None else 0,
                "failure_reason": (None if succeeded else
                    "no_model" if attempt_rec is None else
                    "selected_pair_not_registered" if not set(names) <= attempt_registered else
                    "map_below_minimum_registration_or_points"),
                "attempt_directory": str(attempt_dir)})
            if succeeded:
                rec, selected_initial_pair, pipeline_options = attempt_rec, names, options
                selected_candidate, selected_ids = candidate, resolved_ids
                break
        if rec is None:
            selection["status"] = "all_attempts_failed"
            _write_json(auto_selection_path, selection)
            raise RuntimeError(f"COLMAP initialization failed for all {len(selection['attempts'])} ranked hybrid pairs")
        selection.update({"status": "selected", "selected_pair": selected_candidate,
                          "selected_rank": len(selection["attempts"])})
        _write_json(auto_selection_path, selection)
        rec.write_binary(str(map_dir))
        with pycolmap.Database.open(database) as db:
            geometry = db.read_two_view_geometry(selected_ids[selected_initial_pair[0]],
                                                  selected_ids[selected_initial_pair[1]])
            init_geometry_name = two_view_geometry_configuration_name(geometry.config)
            init_verified_inliers = len(geometry.inlier_matches)
        _write_json(auto_options_path, {"option_container": "pycolmap.IncrementalPipelineOptions",
            "database_image_ids": selected_ids,
            "initial_pair": {"image_names": selected_initial_pair,
                "database_image_ids": selected_ids, "geometry_configuration": init_geometry_name,
                "colmap_verified_inliers": init_verified_inliers,
                "quality_metrics": selected_candidate},
            "pipeline_options": {"init_image_id1": int(pipeline_options.init_image_id1),
                "init_image_id2": int(pipeline_options.init_image_id2),
                "min_num_matches": int(pipeline_options.min_num_matches),
                "num_threads": int(pipeline_options.num_threads),
                "multiple_models": bool(pipeline_options.multiple_models),
                "max_num_models": int(pipeline_options.max_num_models),
                "random_seed": int(pipeline_options.random_seed),
                "ba_refine_focal_length": bool(pipeline_options.ba_refine_focal_length),
                "ba_refine_principal_point": bool(pipeline_options.ba_refine_principal_point),
                "ba_refine_extra_params": bool(pipeline_options.ba_refine_extra_params),
                "mapper_init_min_num_inliers": min_init_inliers},
            "database_created_fresh_and_pair_reverified": True})
    else:
        hloc_options = (
            reconstruction_options.todict()
            if isinstance(reconstruction_options, pycolmap.IncrementalPipelineOptions)
            else reconstruction_options
        )
        rec = reconstruction.run_reconstruction(
            map_dir, database, data / "images", True, hloc_options
        )
    mapper_seconds = time.perf_counter() - mapper_start
    if rec is None:
        raise RuntimeError("COLMAP failed to reconstruct a reference map")
    registered = {im.name for im in rec.images.values()}
    queries = {q["query"] for q in prepared["query_windows"]}
    if registered & queries:
        raise RuntimeError("Held-out query leakage into reconstruction")
    if registered - set(ref_names):
        raise RuntimeError("Reconstruction registered an image outside the selected reference set")
    min_registered = int(config.get("map_min_registered_images", 30))
    registered_file = stage / "registered_reference_images.txt"
    registered_file.write_text("".join(f"{n}\n" for n in sorted(registered)))
    stats = stage / "map_statistics.json"
    _write_json(stats, {"registered_reference_images": len(registered), "input_reference_images": len(ref_names),
                        "points3D": rec.num_points3D(), "registered_query_overlap": 0,
                        "map_quality": _map_quality_metrics(rec),
                        "map_build_seconds": time.perf_counter() - t0,
                        "stage_timings_seconds": {"superpoint_feature_extraction":
                                0.0 if reused_feature_source else feature_seconds,
                            "superpoint_reuse_validation": feature_seconds if reused_feature_source else 0.0,
                            "retrieval_and_pair_generation": pair_stats.get("retrieval_and_pair_generation_seconds",
                                pair_stats.get("pair_generation_seconds", 0.0)),
                            "netvlad_descriptor_extraction": pair_stats.get("descriptor_seconds", 0.0),
                            "lightglue_matching": matching_seconds,
                            "colmap_database_import": database_import_seconds,
                            "colmap_geometric_verification": verification_seconds,
                            "colmap_mapper_reconstruction": mapper_seconds},
                        "peak_gpu_allocated_bytes": (int(torch.cuda.max_memory_allocated())
                            if torch.cuda.is_available() else None),
                        "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                            * (1024 if sys.platform != "darwin" else 1)),
                        "superpoint_features_reused": bool(reused_feature_source and features.is_symlink()),
                        "minimum_registered_images": min_registered,
                        "minimum_registration_passed": len(registered) >= min_registered and rec.num_points3D() > 0,
                        "map_path": str(map_dir), "reconstruction_summary": str(rec.summary())})
    _frame_alignment_hypotheses(
        map_dir, prepared, data, camera, out,
        config.get('released_ground_truth_frame', 'rgb_cam0')
    )
    audit_path = None
    if initial_pair_names:
        audit_path = stage / "hybrid_v2_audit.json"
        audit_hybrid_v2_map(out, audit_path)
    elif auto_initialization:
        audit_path = stage / "hybrid_auto_initialization_audit.json"
        audit_hybrid_auto_map(out, audit_path)
    if len(registered) < min_registered or rec.num_points3D() == 0:
        raise RuntimeError(f"Insufficient map: {len(registered)} registered, {rec.num_points3D()} points")
    map_outputs = [features, pairs, matches, stage / "pair_generation_metadata.json",
                   stage / "pair_generation_statistics.json", map_dir / "cameras.bin",
                   map_dir / "images.bin", map_dir / "points3D.bin", map_dir / "database.db", registered_file,
                   stats, out / "frame_alignment_hypotheses.json"]
    map_outputs.extend(path for path in (map_dir / "rigs.bin", map_dir / "frames.bin")
                       if path.is_file())
    map_outputs.extend(_hybrid_map_additional_outputs(config, stage))
    if initial_pair_names:
        map_outputs.extend([stage / "initialization_options.json", audit_path, isolation_snapshot_path])
    elif auto_initialization:
        map_outputs.extend([auto_selection_path, auto_options_path, audit_path, isolation_snapshot_path])
    _mark_stage(out, "map", fingerprint,
                map_outputs,
                {"registered": len(registered), "points3D": rec.num_points3D()})
    print(f"map: {len(registered)}/{len(ref_names)} registered; {rec.num_points3D()} points")


def _lower_bound(ds, value: int) -> int:
    lo, hi = 0, len(ds)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(ds[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _pipeline_options_with_initial_pair(mapper_settings: dict, image_names: list[str],
                                        database_image_ids: dict[str, int]
                                        ) -> tuple[pycolmap.IncrementalPipelineOptions, dict[str, int]]:
    if len(image_names) != 2 or image_names[0] == image_names[1]:
        raise ValueError("A forced initialization pair must contain two distinct image names")
    if not set(image_names) <= set(database_image_ids):
        raise RuntimeError("Forced initial-pair names are missing from the COLMAP database image IDs")
    resolved_ids = {name: int(database_image_ids[name]) for name in image_names}
    if resolved_ids[image_names[0]] == resolved_ids[image_names[1]]:
        raise RuntimeError("Distinct initial-pair names resolved to the same COLMAP image ID")
    options = pycolmap.IncrementalPipelineOptions()
    options.mergedict(mapper_settings)
    options.init_image_id1 = resolved_ids[image_names[0]]
    options.init_image_id2 = resolved_ids[image_names[1]]
    return options, resolved_ids


def _make_event_images(config: dict, data: Path, out: Path, fingerprint: str) -> None:
    if _stage_done(out, "event_images", fingerprint):
        print("event_images: verified outputs already complete; skipped")
        return
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    rgb_ts = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    rows = {"count": [], "time_surface": []}
    dirs = {"count": out / "representations" / "count",
            "time_surface": out / "representations" / "time_surface"}
    for d in dirs.values(): d.mkdir(parents=True, exist_ok=True)
    start_total = time.perf_counter()
    with h5py.File(data / "events.h5", "r") as h5:
        for q in prepared["query_windows"]:
            query_started = time.perf_counter()
            frame, t = int(q["frame"]), int(rgb_ts[int(q["frame"])])
            start, end = event_window_bounds(t, config.get("event_window_ms", 10),
                                             config.get("event_window_alignment", "centered"))
            lo, hi = _lower_bound(h5["t"], start), _lower_bound(h5["t"], end)
            ts = np.asarray(h5["t"][lo:hi], dtype=np.int64)
            x = np.asarray(h5["x"][lo:hi], dtype=np.int64)
            y = np.asarray(h5["y"][lo:hi], dtype=np.int64)
            if len(ts) == 0:
                raise ValueError(f"Empty event window for query frame {frame}")
            if np.any((x < 0) | (x >= WIDTH) | (y < 0) | (y >= HEIGHT)):
                raise ValueError(f"Event coordinates outside 640x480 for frame {frame}")
            counts = np.zeros((HEIGHT, WIDTH), dtype=np.uint32)
            np.add.at(counts, (y, x), 1)
            nz = counts[counts > 0]
            scale = max(float(np.percentile(nz, 99.5)), 1.0)
            count_img = (np.clip(np.sqrt(counts.astype(np.float32) / scale), 0, 1) * 255).astype(np.uint8)
            last = np.full((HEIGHT, WIDTH), -1, dtype=np.int64)
            np.maximum.at(last, (y, x), ts)
            surface = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
            active = last >= 0
            tau_us = int(round(float(config.get("time_surface_tau_ms", 5)) * 1000))
            # Keep the historical centered convention's old decay reference
            # (exclusive window end). New trailing windows decay to query time.
            decay_reference = (t if config.get("event_window_alignment", "centered") == "trailing" else end)
            surface[active] = (np.exp(-(decay_reference - last[active]).astype(np.float32) / tau_us) * 255).astype(np.uint8)
            for method, image, name in (("count", count_img, f"count_{frame:04d}.png"),
                                        ("time_surface", surface, f"time_{frame:04d}.png")):
                Image.fromarray(image, mode="L").save(dirs[method] / name)
                rows[method].append({"frame": frame, "query": q["query"], "timestamp_us": t,
                                     "window_start_us": start, "window_end_us_exclusive": end,
                                     "event_count": len(ts), "representation": method,
                                     "generation_seconds": time.perf_counter() - query_started,
                                     "feature_image": name})
    outputs = []
    for method in rows:
        csv_path = dirs[method] / f"{method}_reconstruction_per_query.csv"
        _write_csv(csv_path, rows[method]); outputs.append(csv_path)
    elapsed = time.perf_counter() - start_total
    meta = out / "representations" / "event_image_metadata.json"
    duration_ms = config.get("event_window_ms", 10)
    alignment = config.get("event_window_alignment", "centered")
    _write_json(meta, {"window_ms": duration_ms, "alignment": alignment,
                       "interval": "[t-duration,t)" if alignment == "trailing" else "[t-duration/2,t+duration/2)",
                       "count": "combined polarity; sqrt(count/max(p99.5(nonzero),1)); clipped uint8",
                       "time_surface": ("latest event; exp(-(query_timestamp-latest)/tau); tau_ms from configuration"
                           if alignment == "trailing" else
                           "historical centered convention: exp(-(exclusive_window_end-latest)/tau); tau_ms from configuration"),
                       "total_generation_seconds": elapsed})
    outputs.extend(dirs[m] / row["feature_image"] for m in rows for row in rows[m])
    outputs.append(meta)
    if (len(rows["count"]) != len(prepared["query_windows"])
            or len(rows["time_surface"]) != len(prepared["query_windows"])):
        raise RuntimeError("Event representation row count differs from prepared query count")
    for method in rows:
        if any(not (dirs[method] / row["feature_image"]).is_file() for row in rows[method]):
            raise RuntimeError(f"Missing generated {method} representation")
    _mark_stage(out, "event_images", fingerprint, outputs,
                {"queries": len(prepared["query_windows"]), "generation_seconds": elapsed})
    print(f"event_images: {len(prepared['query_windows'])} count and time-surface images")


def _e2vid_images(config: dict, data: Path, out: Path, fingerprint: str) -> None:
    if _stage_done(out, "e2vid_images", fingerprint):
        print("e2vid_images: verified outputs already complete; skipped")
        return
    repo, checkpoint = Path(config["e2vid_repo"]), Path(config["e2vid_checkpoint"])
    if not repo.is_dir() or not checkpoint.is_file():
        raise FileNotFoundError("E2VID repo/checkpoint missing; see config fields e2vid_repo/e2vid_checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("E2VID pilot requires CUDA, but CUDA is not available")
    from run_e2vid_wp2_pilot import build_model, make_voxel, read_events
    from types import SimpleNamespace
    sys.path.insert(0, str(repo.resolve()))
    from utils.inference_utils import CropParameters, EventPreprocessor
    device = torch.device("cuda:0")
    model, model_cfg = build_model(repo.resolve(), checkpoint.resolve(), device)
    pre = EventPreprocessor(SimpleNamespace(no_normalize=False, hot_pixels_file=None, flip=False))
    crop = CropParameters(WIDTH, HEIGHT, model.num_encoders)
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    rgb_ts = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    rep_dir = out / "representations" / "e2vid"
    rep_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows, outputs = [], []
    query_input_signature = hashlib.sha256((fingerprint + _sha256(checkpoint)).encode()).hexdigest()
    with h5py.File(data / "events.h5", "r") as h5:
        source_start = int(h5["t"][0])
        for q in prepared["query_windows"]:
            frame, timestamp = int(q["frame"]), int(rgb_ts[int(q["frame"])])
            name = f"e2vid_{frame:04d}.png"
            image_path = rep_dir / name
            query_state = rep_dir / f"e2vid_{frame:04d}.json"
            if query_state.is_file():
                cached = json.loads(query_state.read_text())
                if (cached.get("query_signature") == query_input_signature and image_path.is_file()
                        and image_path.stat().st_size == cached.get("image_size_bytes")):
                    metadata_rows.append(cached["result"])
                    outputs.extend([image_path, query_state])
                    print(f"E2VID frame {frame}: verified reconstruction; skipped")
                    continue
            target_start, target_end = event_window_bounds(
                timestamp, config.get("event_window_ms", 10),
                config.get("event_window_alignment", "centered"))
            context_start = max(source_start, target_start - int(config.get("e2vid_warmup_ms", 1000)) * 1000)
            state = None
            event_count = warmup_count = 0
            started = time.perf_counter()
            with torch.inference_mode():
                step = int(config.get("e2vid_step_ms", 10)) * 1000
                for a in range(context_start, target_start, step):
                    b = min(a + step, target_start)
                    events = read_events(h5, a, b)
                    if not len(events):
                        continue
                    voxel = pre(make_voxel(events, model.num_bins, repo, device).unsqueeze(0))
                    _, state = model(crop.pad(voxel), state)
                    warmup_count += len(events)
                events = read_events(h5, target_start, target_end)
                if not len(events):
                    raise ValueError(f"Empty E2VID target window for frame {frame}")
                event_count = len(events)
                voxel = pre(make_voxel(events, model.num_bins, repo, device).unsqueeze(0))
                pred, state = model(crop.pad(voxel), state)
                image = pred[0, 0, crop.iy0:crop.iy1, crop.ix0:crop.ix1].clamp(0, 1).cpu().numpy()
            elapsed = time.perf_counter() - started
            Image.fromarray(np.round(image * 255).astype(np.uint8), mode="L").save(image_path)
            row = {"frame": frame, "query": q["query"], "timestamp_us": timestamp,
                   "target_start_us": target_start, "target_end_us_exclusive": target_end,
                   "target_event_count": event_count, "warmup_event_count": warmup_count,
                   "runtime_seconds": elapsed, "image": name,
                   "output_min": float(image.min()), "output_max": float(image.max()),
                   "output_mean": float(image.mean())}
            metadata_rows.append(row); outputs.extend([image_path, query_state])
            _write_json(query_state, {"query_signature": query_input_signature, "result": row,
                                      "image_size_bytes": image_path.stat().st_size})
    csv_path = rep_dir / "e2vid_reconstruction_per_query.csv"
    _write_csv(csv_path, metadata_rows)
    meta = rep_dir / "e2vid_metadata.json"
    revision = subprocess.run(["git", "-C", str(repo.resolve()), "rev-parse", "HEAD"],
                              check=False, capture_output=True, text=True).stdout.strip()
    _write_json(meta, {"repo": str(repo.resolve()), "repo_revision": revision,
                       "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": _sha256(checkpoint),
                       "model_config": model_cfg, "device": str(device), "warmup_ms": config.get("e2vid_warmup_ms", 1000),
                       "target_window_ms": 10, "independent_recurrent_state_per_query": True})
    outputs += [csv_path, meta]
    if len(metadata_rows) != len(prepared["query_windows"]):
        raise RuntimeError("E2VID representation row count differs from prepared query count")
    if any(not (rep_dir / row["image"]).is_file() for row in metadata_rows):
        raise RuntimeError("Missing generated E2VID representation")
    _mark_stage(out, "e2vid_images", fingerprint, outputs, {"queries": len(metadata_rows)})
    print(f"e2vid_images: {len(metadata_rows)} reconstructed queries")


def _localize_method(config: dict, method: str, image_dir: Path, query_names: list[str],
                     camera_params: list[float], data: Path, out: Path,
                     fingerprint: str) -> None:
    stage_name = f"localize_{method}"
    if _stage_done(out, stage_name, fingerprint):
        print(f"{stage_name}: verified outputs already complete; skipped")
        return
    map_stage = out / "map"
    map_dir = map_stage / "reconstruction"
    map_features = map_stage / "map_superpoint.h5"
    map_names = [x.strip() for x in (map_stage / "registered_reference_images.txt").read_text().splitlines() if x.strip()]
    qdir = out / "localization" / method
    qdir.mkdir(parents=True, exist_ok=True)
    per_query_rows, final_pose_lines, outputs = [], [], []
    t_stage = time.perf_counter()
    for query in query_names:
        frame = _frame_index(query) if method == "WP1_RGB" else int(Path(query).stem.split("_")[-1])
        query_stage = qdir / f"query_{frame:010d}"
        query_stage.mkdir(exist_ok=True)
        image_features = query_stage / "query_superpoint.h5"
        pairs = query_stage / "query_to_map_pairs.txt"
        matches = query_stage / "query_to_map_matches.h5"
        camera_file = query_stage / "query_camera.txt"
        pose_file = query_stage / "localization_results.txt"
        log_file = Path(str(pose_file) + "_logs.pkl")
        marker = query_stage / "query_result.json"
        reuse_features = False
        if marker.is_file():
            cached = json.loads(marker.read_text())
            intact = cached.get("config_sha256") == fingerprint
            for item in cached.get("artifacts", []):
                artifact = query_stage / item["name"]
                intact &= artifact.is_file() and artifact.stat().st_size == item["size_bytes"]
            if intact:
                row = cached["result"]
                per_query_rows.append(row)
                if cached.get("pose_line"):
                    final_pose_lines.append(cached["pose_line"])
                outputs.extend([query_stage / n for n in
                                ("query_to_map_pairs.txt", "query_camera.txt", "query_superpoint.h5",
                                 "query_to_map_matches.h5", "localization_results.txt",
                                 "localization_results.txt_logs.pkl", "query_result.json")])
                print(f"{method} frame {frame}: verified query outputs; skipped")
                continue
        # Use NetVLAD top-10 retrieval candidates to match WP3's candidate strategy.
        map_global = map_dir.parent / "global-feats-netvlad.h5"
        if not map_global.is_file():
            extract_features.main(extract_features.confs["netvlad"], data / "images",
                                  image_list=map_names, feature_path=map_global)
        query_global = query_stage / "query_netvlad.h5"
        extract_features.main(extract_features.confs["netvlad"], image_dir,
                              image_list=[query], feature_path=query_global, overwrite=True)
        pairs_from_retrieval.main(query_global, pairs, num_matched=min(10, len(map_names)),
                                  db_descriptors=map_global, db_list=map_names)
        paired_refs = [line.split()[1] for line in pairs.read_text().splitlines() if line.strip()]
        camera_file.write_text(f"{query} OPENCV {WIDTH} {HEIGHT} " + " ".join(f"{x:.12g}" for x in camera_params) + "\n")
        if image_features.is_file():
            try:
                with h5py.File(image_features, "r") as h5:
                    reuse_features = query in h5 and "keypoints" in h5[query]
            except OSError:
                reuse_features = False
        if reuse_features:
            feature_s = 0.0
        else:
            image_features.unlink(missing_ok=True)
            t0 = time.perf_counter()
            extract_features.main(extract_features.confs["superpoint_aachen"], image_dir, query_stage,
                                  image_list=[query], feature_path=image_features, overwrite=True)
            feature_s = time.perf_counter() - t0
        with h5py.File(image_features, "r") as h5:
            feature_count = int(h5[query]["keypoints"].shape[0])
        t0 = time.perf_counter()
        match_features.main(match_features.confs["superpoint+lightglue"], pairs, image_features,
                            matches=matches, features_ref=map_features, overwrite=True)
        matching_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        raw_matches = 0
        with h5py.File(matches, "r", libver="latest") as match_h5:
            for ref in paired_refs:
                pair_key, _ = find_pair(match_h5, query, ref)
                raw_matches += int(np.count_nonzero(np.asarray(match_h5[pair_key]["matches0"]) != -1))
        diagnostic_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        localize_sfm.main(map_dir, camera_file, pairs, image_features, matches, pose_file,
                          ransac_thresh=int(config["ransac_threshold_px"]), covisibility_clustering=True,
                          config={"estimation": {"ransac": {
                              "max_error": int(config["ransac_threshold_px"]),
                              "random_seed": int(config.get("ransac_seed", 42))}}})
        localization_s = time.perf_counter() - t0
        with log_file.open("rb") as f:
            logs = pickle.load(f)
        entry = logs.get("loc", {}).get(query, {})
        clusters = entry.get("log_clusters", [])
        best_index = entry.get("best_cluster")
        selected = (clusters[best_index] if best_index is not None and 0 <= best_index < len(clusters)
                    else (max(clusters, key=lambda c: c.get("num_matches", 0)) if clusters else None))
        cluster_correspondences = int(selected.get("num_matches", 0)) if selected else 0
        pnp = selected.get("PnP_ret") if selected and isinstance(selected.get("PnP_ret"), dict) else None
        inlier_mask = np.asarray(pnp.get("inlier_mask", []), dtype=bool) if pnp else np.empty(0, bool)
        inliers = int(inlier_mask.sum())
        pnp_pose = pnp.get("cam_from_world") if pnp else None
        inlier_grid_cells, inlier_bbox_fraction = 0, ""
        if selected and len(inlier_mask):
            pixels = np.asarray(selected.get("keypoints_query", []), dtype=float)
            if len(pixels) == len(inlier_mask):
                inlier_xy = pixels[inlier_mask]
                if len(inlier_xy):
                    gx = np.clip((inlier_xy[:, 0] / WIDTH * 4).astype(int), 0, 3)
                    gy = np.clip((inlier_xy[:, 1] / HEIGHT * 4).astype(int), 0, 3)
                    inlier_grid_cells = len(set(zip(gx.tolist(), gy.tolist())))
                    inlier_bbox_fraction = float(np.ptp(inlier_xy[:, 0]) * np.ptp(inlier_xy[:, 1]) / (WIDTH * HEIGHT))
        # HLoc writes a nearest-reference fallback even when PnP fails. Count a
        # pose only when its selected covisibility cluster has a successful PnP.
        pose_line = next((line for line in pose_file.read_text().splitlines() if line.split() and line.split()[0] == query), None) if pose_file.exists() else None
        returned = best_index is not None and pose_line is not None
        if returned and pnp_pose is not None:
            q = np.asarray(pnp_pose.rotation.quat, dtype=float)
            t = np.asarray(pnp_pose.translation, dtype=float)
            canonical = f"{query} {q[3]:.17g} {q[0]:.17g} {q[1]:.17g} {q[2]:.17g} {t[0]:.17g} {t[1]:.17g} {t[2]:.17g}"
            if not np.allclose(np.asarray(pose_line.split()[1:], dtype=float), np.asarray(canonical.split()[1:], dtype=float), rtol=1e-6, atol=1e-8):
                raise RuntimeError(f"Saved HLoc pose disagrees with PnP result for {query}")
            pose_line = canonical
        if returned and pose_line:
            final_pose_lines.append(pose_line)
        row = {"method": method, "query_image": query, "frame": frame, "feature_count": feature_count,
               "window_alignment": config.get("event_window_alignment", "centered") if method != "WP1_RGB" else "not_applicable",
               "window_duration_ms": config.get("event_window_ms", 10) if method != "WP1_RGB" else "",
               "raw_lightglue_matches": raw_matches, "cluster_3d_correspondences": cluster_correspondences,
               "pnp_candidates": len(inlier_mask), "pnp_inliers": inliers,
               "inlier_ratio": inliers / len(inlier_mask) if len(inlier_mask) else "",
               "inlier_grid_cells_4x4": inlier_grid_cells,
               "inlier_bbox_fraction": inlier_bbox_fraction,
               "localization_returned": bool(returned), "feature_seconds": feature_s,
               "matching_seconds": matching_s, "localization_seconds": localization_s,
               "diagnostic_seconds": diagnostic_s,
               "runtime_seconds": feature_s + matching_s + localization_s + diagnostic_s,
               "failure_reason": "" if returned else "no_pose_returned"}
        per_query_rows.append(row)
        artifact_paths = [pairs, camera_file, image_features, matches, pose_file, log_file]
        _write_json(marker, {"config_sha256": fingerprint, "result": row,
                             "pose_line": pose_line if returned else None,
                             "artifacts": [{"name": p.name, "size_bytes": p.stat().st_size}
                                           for p in artifact_paths]})
        outputs.extend(artifact_paths + [marker])
    summary_path = qdir / "localization_per_query.csv"
    _write_csv(summary_path, per_query_rows)
    combined_pose = qdir / "localization_results.txt"
    combined_pose.write_text("".join(line.rstrip() + "\n" for line in final_pose_lines))
    timing = qdir / "localization_stage.json"
    _write_json(timing, {"stage_runtime_seconds": time.perf_counter() - t_stage,
                         "query_runtimes_are_individually_measured": True,
                         "query_count": len(query_names), "map_registered_images": len(map_names)})
    outputs += [summary_path, combined_pose, timing]
    if len(per_query_rows) != len(query_names) or len(final_pose_lines) != sum(
            bool(row["localization_returned"]) for row in per_query_rows):
        raise RuntimeError(f"{stage_name} outputs do not cover every planned query")
    for row in per_query_rows:
        if not row.get("localization_returned") and row.get("pose_line"):
            raise RuntimeError(f"{stage_name} has a pose line for a failed localization")
    _mark_stage(out, stage_name, fingerprint, outputs, {"query_count": len(query_names)})
    print(f"{stage_name}: {sum(r['localization_returned'] for r in per_query_rows)}/{len(per_query_rows)} poses")


def _representations(config: dict, data: Path, out: Path, fingerprint: str) -> None:
    if (_stage_done(out, "representations", fingerprint)
            and _stage_done(out, "event_images", fingerprint)
            and _stage_done(out, "e2vid_images", fingerprint)):
        print("representations: verified aggregate and constituent outputs complete; skipped")
        return
    _make_event_images(config, data, out, fingerprint)
    _e2vid_images(config, data, out, fingerprint)
    if _stage_done(out, "event_images", fingerprint) and _stage_done(out, "e2vid_images", fingerprint):
        record = json.loads((out / "stage_state/event_images.json").read_text())
        e2vid = json.loads((out / "stage_state/e2vid_images.json").read_text())
        paths = [out / item["path"] for item in record["outputs"] + e2vid["outputs"]]
        _mark_stage(out, "representations", fingerprint, paths,
                    {"constituent_stages": ["event_images", "e2vid_images"]})


def _localize_all(config: dict, data: Path, out: Path, fingerprint: str) -> None:
    if not _stage_done(out, "prepare", fingerprint):
        raise RuntimeError("Run --stage prepare before localization")
    if not _stage_done(out, "map", fingerprint):
        raise RuntimeError("Run --stage map before localization")
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    cal = json.loads((out / "camera_calibration_resolved.json").read_text())
    q_rgb = [q["query"] for q in prepared["query_windows"]]
    methods = ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")
    if (_stage_done(out, "localize", fingerprint)
            and all(_stage_done(out, f"localize_{method}", fingerprint) for method in methods)):
        print("localize: verified aggregate and constituent outputs complete; skipped")
        return
    _localize_method(config, "WP1_RGB", data / "images", q_rgb, cal["cam0_opencv"], data, out, fingerprint)
    _localize_method(config, "WP2_count", out / "representations/count", [f"count_{q['frame']:04d}.png" for q in prepared["query_windows"]], cal["cam1_opencv"], data, out, fingerprint)
    _localize_method(config, "WP2_time_surface", out / "representations/time_surface", [f"time_{q['frame']:04d}.png" for q in prepared["query_windows"]], cal["cam1_opencv"], data, out, fingerprint)
    _localize_method(config, "WP2_E2VID", out / "representations/e2vid", [f"e2vid_{q['frame']:04d}.png" for q in prepared["query_windows"]], cal["cam1_opencv"], data, out, fingerprint)
    if all(_stage_done(out, f"localize_{method}", fingerprint) for method in methods):
        records = [json.loads((out / "stage_state" / f"localize_{method}.json").read_text())
                   for method in methods]
        _mark_stage(out, "localize", fingerprint,
                    [out / item["path"] for record in records for item in record["outputs"]],
                    {"constituent_stages": [f"localize_{method}" for method in methods]})


def _finalize_hybrid(config: dict, out: Path, fingerprint: str) -> None:
    if config.get("pair_generation", "exhaustive") != "hybrid":
        return
    required = ["prepare", "map", "event_images", "e2vid_images"] + [
        f"localize_{method}" for method in ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")]
    missing = [stage for stage in required if not _stage_done(out, stage, fingerprint)]
    if missing:
        raise RuntimeError("Cannot finalize incomplete hybrid run; missing or invalid stages: " + ", ".join(missing))
    for stage in ("prepare", "map"):
        _validate_stage_record(out, stage, fingerprint)
    map_audit = out / "map/hybrid_auto_initialization_audit.json"
    if config.get("initial_pair_strategy") == "automatic_verified_geometry":
        if not map_audit.is_file() or json.loads(map_audit.read_text()).get("status") != "passed":
            raise RuntimeError("Cannot finalize without a passing automatic-initialization audit")
    # The aggregate files are derived indexes. Rebuild them only after their
    # constituent output manifests and files have passed validation.
    representation_outputs = [out / "representations/event_image_metadata.json",
        out / "representations/e2vid/e2vid_reconstruction_per_query.csv"]
    localization_outputs = [out / "localization" / method / "localization_per_query.csv"
        for method in ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")]
    for path in representation_outputs + localization_outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Cannot finalize: required aggregate output is missing or empty: {path}")
    def stage_manifest(stage: str) -> list[Path]:
        record = json.loads((out / "stage_state" / f"{stage}.json").read_text())
        return [out / item["path"] for item in record["outputs"]]
    aggregate_path = out / "stage_state" / "representations.json"
    aggregate_expected = [out / "representations/event_image_metadata.json",
        out / "representations/count/count_reconstruction_per_query.csv",
        out / "representations/time_surface/time_surface_reconstruction_per_query.csv",
        out / "representations/e2vid/e2vid_reconstruction_per_query.csv"]
    if any(not path.is_file() or path.stat().st_size == 0 for path in aggregate_expected):
        raise RuntimeError("Cannot finalize: required representation summaries are missing or empty")
    _mark_stage(out, "representations", fingerprint,
                stage_manifest("event_images") + stage_manifest("e2vid_images"),
                {"constituent_stages": ["event_images", "e2vid_images"], "reused_or_resumed": True})
    _mark_stage(out, "localize", fingerprint,
                sum((stage_manifest(f"localize_{method}") for method in
                     ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")), []),
                {"constituent_stages": ["localize_WP1_RGB", "localize_WP2_count",
                    "localize_WP2_time_surface", "localize_WP2_E2VID"], "reused_or_resumed": True})
    audit_path = out / "protocol_validation.json"
    if not audit_path.is_file():
        subprocess.run([sys.executable, str(ROOT / "scripts/analysis/dataset/audit_matched_sequence_wp1_wp2.py"),
                        "--run-root", str(out), "--output", str(audit_path)], check=True)
    elif json.loads(audit_path.read_text()).get("status") != "passed":
        raise RuntimeError("Saved protocol audit is not passing; refusing to generate a comparison report")
    evaluation_status = "not_run"
    evaluation_detail = None
    if (out / "stage_state/evaluate.json").is_file():
        evaluate_state = json.loads((out / "stage_state/evaluate.json").read_text())
        if evaluate_state.get("config_sha256") == fingerprint and _stage_done(out, "evaluate", fingerprint):
            evaluation_detail = json.loads((out / "absolute_pose_evaluation_v1/status.json").read_text())
            evaluation_status = evaluation_detail.get("status", "unavailable")
    withheld_path = out / "ground_truth_accuracy_status.json"
    _write_json(withheld_path, {"status": evaluation_status,
        "ground_truth_pose_accuracy": "computed" if evaluation_status == "completed" else "partial_or_unavailable",
        "released_ground_truth_frame_assumption": config.get(
            "released_ground_truth_frame", "rgb_cam0"
        ),
        "target_pose_frame": "event_cam1",
        "provenance": (
            "released trajectory frame is an explicit evaluation assumption; "
            "not independently verified from EDS source documentation"
        ),
        "reason": (evaluation_detail or {}).get("reason"),
        "evaluate_stage_is_required_after_localization": True})
    baseline = config.get("comparison_baseline")
    if baseline:
        comparison_script = ROOT / "scripts/analysis/dataset/compare_hybrid_generalization.py"
        subprocess.run([sys.executable, str(comparison_script), "--baseline", str(baseline),
                        "--hybrid", str(out)], check=True)
    elif not config.get("skip_baseline_comparison", False):
        subprocess.run([sys.executable, str(ROOT / "scripts/analysis/dataset/compare_hybrid_map.py"),
                        "--baseline", "/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1/runs/02_rocket_earth_light/matched_v1",
                        "--hybrid", str(out)], check=True)
    else:
        _write_json(out / "comparison_report.json", {
            "status": "not_applicable", "reason": "hybrid-only generalization cohort has no exhaustive baseline dependency"})
        (out / "comparison_report.md").write_text(
            "# Baseline comparison\n\nNot run: this hybrid-only generalization cohort does not depend on exhaustive baselines.\n")
    _mark_stage(out, "finalize", fingerprint,
                [out / "protocol_validation.json", out / "comparison_report.json",
                 out / "comparison_report.md", withheld_path, aggregate_path,
                 out / "stage_state/localize.json"],
                {"reused_or_resumed": True, "audit_passed": True,
                 "ground_truth_accuracy": evaluation_status})


def _read_pose_file(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) != 8:
            continue
        name = f[0]
        qw, qx, qy, qz, tx, ty, tz = map(float, f[1:])
        q = np.asarray([qx, qy, qz, qw], dtype=float)
        qnorm = float(np.linalg.norm(q))
        if not np.all(np.isfinite(q)) or abs(qnorm - 1.0) > 1e-3:
            raise ValueError(f"Invalid/non-unit returned quaternion for {name}: norm={qnorm}")
        R_cw = Rotation.from_quat(q).as_matrix()
        if not np.all(np.isfinite(R_cw)) or not np.allclose(R_cw.T @ R_cw, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R_cw), 1, atol=1e-5):
            raise ValueError(f"Invalid returned rotation for {name}")
        R_wc = R_cw.T
        center = -R_wc @ np.array([tx, ty, tz])
        if not np.all(np.isfinite(center)):
            raise ValueError(f"Non-finite returned pose for {name}")
        out[name] = (center, R_wc)
    return out


def _evaluate(config: dict, data: Path, out: Path, fingerprint: str,
              gt_frame_override: str | None = None) -> None:
    if _stage_done(out, "evaluate", fingerprint) and (out / "absolute_pose_evaluation_v1/status.json").is_file():
        print("evaluate: validated evaluation stage already exists; preserving it")
        return
    if gt_frame_override not in (None, "rgb", "event"):
        raise RuntimeError("gt_frame_override must be None, 'rgb', or 'event'")
    eval_out = out / "absolute_pose_evaluation_v1"
    eval_out.mkdir(parents=True, exist_ok=True)
    frame = config.get("released_ground_truth_frame", "rgb_cam0")
    if gt_frame_override == "rgb":
        frame = "rgb_cam0"
    elif gt_frame_override == "event":
        frame = "event_cam1"
    if frame not in ("rgb_cam0", "event_cam1"):
        raise RuntimeError(f"Unsupported released GT frame assumption: {frame}")
    for method in ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID"):
        if not _stage_done(out, f"localize_{method}", fingerprint):
            raise RuntimeError(f"Missing completed localization stage {method}")
    if not _stage_done(out, "event_images", fingerprint) or not _stage_done(out, "e2vid_images", fingerprint):
        raise RuntimeError("Representation generation stages are incomplete")
    prepared = json.loads((out / "prepared_sequence.json").read_text())
    camera = json.loads((out / "camera_calibration_resolved.json").read_text())
    T_ev_rgb = np.asarray(camera["T_event_rgb"], dtype=float)
    rgb_ts = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    gt_ts, gt_pos, gt_q = _read_gt(data / "stamped_groundtruth.txt")
    trajectory = GroundTruth.from_arrays(gt_ts, gt_pos, gt_q)
    alignment_path = out / "frame_alignment_hypotheses.json"
    if alignment_path.is_file():
        alignment_record = json.loads(alignment_path.read_text())
    else:
        alignment_record = {}
    alignment_is_current = (
        alignment_record.get("released_gt_frame_assumption") == frame
        and alignment_record.get("alignment_geometry_version") == 2
        and alignment_record.get("target_localization_frame") == "event_cam1"
        and "rgb_gt_hypothesis" in alignment_record
        and "rotation_offset_R_off" in alignment_record.get("rgb_gt_hypothesis", {})
    )
    if not alignment_is_current:
        print(
            f"Regenerating reference-only alignment for {frame} -> event_cam1 "
            "with R_off."
        )
        _frame_alignment_hypotheses(
            out / "map/reconstruction", prepared, data, camera, eval_out, frame
        )
        alignment_path = eval_out / "frame_alignment_hypotheses.json"
        alignment_record = json.loads(alignment_path.read_text())
    if alignment_record.get("alignment_available") is not True or alignment_record.get("status") != "available":
        reason = alignment_record.get("reason", "reference-only alignment unavailable")
        _write_unavailable_gt_evaluation(config, out, eval_out, fingerprint, prepared, reason)
        return
    if (
        alignment_record.get("released_gt_frame_assumption") != frame
        or alignment_record.get("alignment_geometry_version") != 2
        or alignment_record.get("target_localization_frame") != "event_cam1"
        or "rgb_gt_hypothesis" not in alignment_record
    ):
        _write_unavailable_gt_evaluation(
            {**config, "released_ground_truth_frame": frame},
            out, eval_out, fingerprint, prepared,
            f"saved alignment does not use the required {frame} -> event_cam1 convention"
        )
        return
    alignment = alignment_record["rgb_gt_hypothesis"]
    position_p95 = float(alignment["position_residual_median_p95"][1])
    rotation_p95 = float(alignment["rotation_residual_deg_median_p95"][1])
    if position_p95 > 0.20 or rotation_p95 > 10.0:
        _write_unavailable_gt_evaluation(
            config, out, eval_out, fingerprint, prepared,
            f"reference-only alignment quality gate failed: position P95={position_p95:.6g} m "
            f"(limit 0.20 m), rotation P95={rotation_p95:.6g} deg (limit 10 deg)")
        return
    scale, R_align, translation = alignment["sim3_scale"], np.asarray(alignment["sim3_rotation"]), np.asarray(alignment["sim3_translation_m"])
    if "rotation_offset_R_off" not in alignment:
        raise RuntimeError("Current alignment is missing its reference-derived R_off.")

    R_off = np.asarray(alignment["rotation_offset_R_off"], dtype=float)
    if (
        R_off.shape != (3, 3)
        or not np.all(np.isfinite(R_off))
        or not np.allclose(R_off.T @ R_off, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(R_off), 1.0, atol=1e-5)
    ):
        raise RuntimeError("Reference-derived R_off is not a valid SO(3) rotation.")
    query_meta = {int(r["frame"]): r for r in csv.DictReader((out / "query_selection.csv").open())}
    representation_meta: dict[str, dict[int, dict[str, str]]] = {}
    for method, path in {
        "WP2_count": out / "representations/count/count_reconstruction_per_query.csv",
        "WP2_time_surface": out / "representations/time_surface/time_surface_reconstruction_per_query.csv",
        "WP2_E2VID": out / "representations/e2vid/e2vid_reconstruction_per_query.csv",
    }.items():
        representation_meta[method] = {int(r["frame"]): r for r in csv.DictReader(path.open())}
        if set(representation_meta[method]) != {int(q["frame"]) for q in prepared["query_windows"]}:
            raise RuntimeError(f"Representation rows do not match planned timestamps for {method}")
    rows, summaries = [], []
    source_names = {"WP1_RGB": "localization/WP1_RGB", "WP2_count": "localization/WP2_count",
                    "WP2_time_surface": "localization/WP2_time_surface", "WP2_E2VID": "localization/WP2_E2VID"}
    image_query_names = {"WP2_count": "count", "WP2_time_surface": "time", "WP2_E2VID": "e2vid"}
    for method, rel in source_names.items():
        qdir = out / rel
        poses = _read_pose_file(qdir / "localization_results.txt")
        raw_rows = list(csv.DictReader((qdir / "localization_per_query.csv").open()))
        byframe = {int(r["frame"]): r for r in raw_rows}
        if set(byframe) != {int(q["frame"]) for q in prepared["query_windows"]}:
            raise RuntimeError(f"Localization rows do not match planned timestamps for {method}")
        for q in prepared["query_windows"]:
            f, rgb_name = int(q["frame"]), q["query"]
            name = rgb_name if method == "WP1_RGB" else f"{image_query_names[method]}_{f:04d}.png"
            rejection_reason = ""
            try:
                if frame == "event_cam1":
                    gt_center, gt_rotation_obj = trajectory.interpolate_rgb(
                        int(rgb_ts[f])
                    )
                else:
                    gt_center, gt_rotation_obj = trajectory.interpolate_event(
                        int(rgb_ts[f]), T_ev_rgb
                    )
                gt_rotation = gt_rotation_obj.as_matrix()
            except GroundTruthError as exc:
                gt_center = gt_rotation = None
                rejection_reason = str(exc)
            est = poses.get(name)
            pe = re = ""
            est_center_event = est_rotation_event = None
            if est is not None and not rejection_reason:
                est_center = scale * (R_align @ est[0]) + translation
                est_rotation_aligned = R_align @ est[1]

                if method == "WP1_RGB":
                    # Convert the RGB prediction to event_cam1 first.
                    est_center_event, R_event = rgb_pose_to_event(
                        est_center, Rotation.from_matrix(est_rotation_aligned), T_ev_rgb
                    )
                    est_rotation_event = R_event.as_matrix() @ R_off.T
                else:
                    # WP2 predictions already use event_cam1.
                    est_center_event = est_center
                    est_rotation_event = est_rotation_aligned @ R_off.T
                pe = float(np.linalg.norm(est_center_event - gt_center))
                re = float(np.degrees(Rotation.from_matrix(gt_rotation.T @ est_rotation_event).magnitude()))
            success = bool(est is not None and not rejection_reason and pe != "" and
                           pe <= float(config["success_position_m"]) and re <= float(config["success_rotation_deg"]))
            base = dict(byframe[f])
            rep = representation_meta.get(method, {}).get(f, {})
            representation_seconds = float(rep.get("runtime_seconds", rep.get("generation_seconds", 0)) or 0)
            base_runtime = float(base.get("runtime_seconds", 0) or 0)
            base.update({"sequence": config["sequence"], "method": method, "query_rgb": rgb_name,
                         "event_representation_query": "" if method == "WP1_RGB" else name,
                         "timestamp_us": int(query_meta[f]["timestamp_us"]),
                         "window_start_us": int(query_meta[f]["window_start_us"]),
                         "window_end_us_exclusive": int(query_meta[f]["window_end_us_exclusive"]),
                         "window_alignment": ("not_applicable" if method == "WP1_RGB" else
                            query_meta[f].get("window_alignment", saved_window_alignment(config))),
                         "window_duration_ms": "" if method == "WP1_RGB" else
                            query_meta[f].get("window_duration_ms", config.get("event_window_ms", 10)),
                         "event_count": rep.get("event_count", rep.get("target_event_count", "")),
                         "representation_seconds": representation_seconds if method != "WP1_RGB" else "",
                         "runtime_seconds": base_runtime + representation_seconds,
                         "groundtruth_source_frame_assumption": frame,
                         "comparison_camera_frame": "event_cam1",
                         "groundtruth_valid": not bool(rejection_reason),
                         "groundtruth_rejection_reason": rejection_reason,
                         "estimated_event_center_m": "" if est_center_event is None else json.dumps(est_center_event.tolist()),
                         "estimated_event_rotation_W_E": "" if est_rotation_event is None else json.dumps(est_rotation_event.tolist()),
                         "groundtruth_event_center_m": "" if gt_center is None else json.dumps(gt_center.tolist()),
                         "groundtruth_event_rotation_W_E": "" if gt_rotation is None else json.dumps(gt_rotation.tolist()),
                         "sim3_scale": scale, "sim3_rotation_W_M": json.dumps(R_align.tolist()),
                         "sim3_translation_W_m": json.dumps(translation.tolist()),
                         "valid_reference_poses_used_for_alignment": alignment["map_registered_reference_cameras"],
                         "position_error_m": pe,
                         "position_error_cm": "" if pe == "" else pe * 100,
                         "rotation_error_deg": re,
                         "success_0p10m_5deg": success,
                         "failure_reason": ("no_pose_returned" if est is None else
                                            "pose_outside_threshold" if not success else "")})
            rows.append(base)
        group = [r for r in rows if r["method"] == method]
        ret = [r for r in group if r["position_error_m"] != ""]
        pos = [float(r["position_error_m"]) for r in ret]
        rot = [float(r["rotation_error_deg"]) for r in ret]
        runtimes = [float(r["runtime_seconds"]) for r in group if r.get("runtime_seconds") not in ("", None)]
        planned = len(group)
        successes = sum(bool(r["success_0p10m_5deg"]) for r in group)
        metrics = summarize_pose_errors(group)
        method_valid = metrics["valid_evaluated_queries"]
        method_rejected = metrics["rejected_queries"]
        summaries.append({"sequence": config["sequence"], "method": method, "planned_queries": planned,
                          "evaluation_status": ("unavailable" if method_valid == 0 else
                              "completed_with_rejections" if method_rejected else "completed"),
                          "poses_returned": sum(str(r.get("localization_returned", "")).lower() == "true" for r in group),
                          "successes_0p10m_5deg": successes,
                          "valid_evaluated_queries": metrics["valid_evaluated_queries"],
                          "rejected_queries": metrics["rejected_queries"],
                          "valid_reference_poses_used_for_alignment": alignment["map_registered_reference_cameras"],
                          "sim3_scale": scale, "sim3_rotation_W_M": json.dumps(R_align.tolist()),
                          "sim3_translation_W_m": json.dumps(translation.tolist()),
                          "recall_0p10m_5deg": successes / planned if planned else "",
                          "median_position_error_m": metrics["position_error_m"]["median"],
                          "mean_position_error_m": metrics["position_error_m"]["mean"],
                          "rmse_position_error_m": metrics["position_error_m"]["rmse"],
                          "p95_position_error_m": metrics["position_error_m"]["p95"],
                          "median_position_error_cm": metrics["position_error_cm"]["median"],
                          "mean_position_error_cm": metrics["position_error_cm"]["mean"],
                          "rmse_position_error_cm": metrics["position_error_cm"]["rmse"],
                          "p95_position_error_cm": metrics["position_error_cm"]["p95"],
                          "median_rotation_error_deg": metrics["rotation_error_deg"]["median"],
                          "mean_rotation_error_deg": metrics["rotation_error_deg"]["mean"],
                          "rmse_rotation_error_deg": metrics["rotation_error_deg"]["rmse"],
                          "p95_rotation_error_deg": metrics["rotation_error_deg"]["p95"],
                          "median_runtime_seconds": float(np.median(runtimes)) if runtimes else "",
                          "p95_runtime_seconds": float(np.percentile(runtimes, 95)) if runtimes else ""})
    _write_csv(eval_out / "per_query_results.csv", rows)
    _write_csv(eval_out / "method_summary.csv", summaries)
    valid_query_count = sum(r["position_error_m"] != "" for r in rows)
    rejected_query_count = sum(not r["groundtruth_valid"] for r in rows)
    gt_status = {"status": ("unavailable" if valid_query_count == 0 else
                             "completed_with_rejections" if rejected_query_count else "completed"),
                 "released_ground_truth_frame_assumption": frame, "target_pose_frame": "event_cam1",
                 "provenance": "explicit assumption, not independently verified by EDS source documentation",
                 "valid_evaluated_queries": valid_query_count, "rejected_queries": rejected_query_count,
                 "valid_reference_poses_used_for_alignment": alignment["map_registered_reference_cameras"],
                 "alignment_scale": scale, "alignment_rotation_W_M": R_align.tolist(),
                 "reason": "no query had both a returned pose and valid ground truth" if valid_query_count == 0 else ""}
    _write_json(eval_out / "status.json", gt_status)
    _write_json(eval_out / "evaluation_metadata.json", {"sequence": config["sequence"],
                "released_ground_truth_frame_assumption": frame,
                "target_pose_frame": "event_cam1",
                "source_provenance_status": "evaluation assumption; not independently verified by EDS source documentation",
                "ground_truth_transformation": (
                    "identity: released GT already event_cam1"
                    if frame == "event_cam1"
                    else "T_W_E = T_W_R @ inverse(T_E_R)"
                ),
                "calibration_source": config["camera_calibration_zip"],
                "calibration_camchain_member": camera.get("source_yaml"), "T_E_R": T_ev_rgb.tolist(),
                "site_hand_eye_policy": "already applied to released poses; never reapplied",
                "median_gt_sample_interval_us": trajectory.median_interval_us,
                "maximum_interpolation_gap_us": trajectory.max_interpolation_gap_us,
                "alignment_quality_gate": {"position_residual_p95_max_m": 0.20,
                                            "rotation_residual_p95_max_deg": 10.0},
                "software_version": "vamr-gt-evaluation-v1", "config_fingerprint": fingerprint,
                "runner_sha256": _sha256(Path(__file__).resolve()),
                "alignment_source": "valid registered map/reference cameras only",
                "map_pose_exports": "localization_results.txt remains in COLMAP map coordinates; per-query CSV contains aligned pose errors",
                "sim3_scale": scale, "sim3_rotation": R_align.tolist(), "sim3_translation_m": translation.tolist(),
                "rotation_offset_R_off": R_off.tolist(),
                "rotation_offset_source": "valid registered reference cameras only",
                "rotation_offset_application_frame": "event_cam1",
                "valid_reference_poses_used_for_alignment": alignment["map_registered_reference_cameras"],
                "alignment_residuals_scope": "in-sample valid registered references; no query poses used",
                "metric_scale_status": "scale supplied by GT-fitted Sim3; independent metric scale recovery is not claimed",
                "threshold": {"position_m": config["success_position_m"], "rotation_deg": config["success_rotation_deg"]}})
    _mark_stage(out, "evaluate", fingerprint,
                [eval_out / "per_query_results.csv", eval_out / "method_summary.csv", eval_out / "evaluation_metadata.json",
                 eval_out / "status.json"],
                {"released_gt_frame_assumption": frame, "query_rows": len(rows),
                 "valid_queries": valid_query_count, "rejected_queries": rejected_query_count,
                 "evaluation_status": gt_status["status"]})
    print(f"evaluate: wrote {len(rows)} query-method rows")


def _write_unavailable_gt_evaluation(config: dict, out: Path, eval_out: Path, fingerprint: str,
                                     prepared: dict, reason: str) -> None:
    """Complete the GT stage explicitly as unavailable without blocking other stages."""
    T_E_R, calibration_member = load_official_T_E_R(Path(config["camera_calibration_zip"]))
    frame = config.get("released_ground_truth_frame", "rgb_cam0")
    if frame not in ("rgb_cam0", "event_cam1"):
        raise ValueError(f"Unsupported released GT frame: {frame}")
    rows = []
    for method in ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID"):
        for query in prepared["query_windows"]:
            rows.append({"sequence": config["sequence"], "method": method,
                         "query_rgb": query["query"], "timestamp_us": query["timestamp_us"],
                         "groundtruth_valid": False, "groundtruth_rejection_reason": reason,
                         "comparison_camera_frame": "event_cam1", "position_error_m": "",
                         "rotation_error_deg": "", "success_0p10m_5deg": False})
    summaries = [{"sequence": config["sequence"], "method": method,
                  "planned_queries": len(prepared["query_windows"]), "valid_evaluated_queries": 0,
                  "rejected_queries": len(prepared["query_windows"]),
                  "evaluation_status": "unavailable",
                  "median_position_error_m": "", "mean_position_error_m": "",
                  "rmse_position_error_m": "", "p95_position_error_m": "",
                  "median_position_error_cm": "", "mean_position_error_cm": "",
                  "rmse_position_error_cm": "", "median_rotation_error_deg": "",
                  "mean_rotation_error_deg": "", "rmse_rotation_error_deg": "",
                  "p95_rotation_error_deg": ""}
                 for method in ("WP1_RGB", "WP2_count", "WP2_time_surface", "WP2_E2VID")]
    _write_csv(eval_out / "per_query_results.csv", rows)
    _write_csv(eval_out / "method_summary.csv", summaries)
    _write_json(eval_out / "evaluation_metadata.json", {
        "sequence": config["sequence"], "released_ground_truth_frame_assumption": frame,
        "target_pose_frame": "event_cam1", "alignment_source": "valid registered references only",
        "ground_truth_transformation": (
            "identity: released GT already event_cam1"
            if frame == "event_cam1"
            else "T_W_E = T_W_R @ inverse(T_E_R)"
        ),
        "calibration_source": config["camera_calibration_zip"],
        "calibration_camchain_member": calibration_member, "T_E_R": T_E_R.tolist(),
        "site_hand_eye_policy": "already applied to released poses; never reapplied",
        "config_fingerprint": fingerprint, "runner_sha256": _sha256(Path(__file__).resolve()),
        "status": "unavailable", "reason": reason,
        "provenance": (
            "released trajectory frame is an explicit assumption; "
            "not independently verified from EDS source documentation"
        )})
    status = {"status": "unavailable", "released_ground_truth_frame_assumption": frame,
              "target_pose_frame": "event_cam1", "valid_evaluated_queries": 0,
              "rejected_queries": len(prepared["query_windows"]),
              "planned_queries": len(prepared["query_windows"]), "reason": reason}
    _write_json(eval_out / "status.json", status)
    _mark_stage(out, "evaluate", fingerprint,
                [eval_out / "per_query_results.csv", eval_out / "method_summary.csv",
                 eval_out / "evaluation_metadata.json", eval_out / "status.json"],
                {"evaluation_status": "unavailable", "reason": reason})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--stage", choices=("prepare", "map", "representations", "localize", "evaluate", "finalize", "all"), required=True)
    args = ap.parse_args()
    config, data, out, fingerprint = _load_config(args.config.resolve())
    if args.stage == "evaluate" and (out / "run_metadata.json").is_file():
        # Post-hoc evaluation is permitted against completed immutable stages
        # produced by an earlier runner revision. Keep their saved fingerprint.
        saved = json.loads((out / "run_metadata.json").read_text())
        saved_config = dict(saved.get("config", {}))
        for key in ("sequence", "data_root", "output_root"):
            if key in saved_config and str(Path(saved_config[key]).resolve()) != str(Path(config[key]).resolve()):
                raise RuntimeError(f"Post-hoc evaluation config mismatch for {key}")
        saved_config.setdefault("released_ground_truth_frame", "rgb_cam0")
        saved_config.setdefault("event_window_alignment", "centered")
        saved_config.setdefault("event_window_ms", 10)
        config.update(saved_config)
        fingerprint = saved["config_sha256"]
    else:
        _initialize_run(args.config, config, data, out, fingerprint)
    if args.stage in {"prepare", "all"}:
        _prepare(config, data, out, fingerprint)
    if args.stage in {"map", "all"}:
        _build_map(config, data, out, fingerprint)
    if args.stage in {"representations", "all"}:
        if not _stage_done(out, "prepare", fingerprint):
            raise RuntimeError("Run --stage prepare before representations")
        _representations(config, data, out, fingerprint)
    if args.stage in {"localize", "all"}:
        if not _stage_done(out, "event_images", fingerprint) or not _stage_done(out, "e2vid_images", fingerprint):
            raise RuntimeError("Run --stage representations before localization")
        _localize_all(config, data, out, fingerprint)
    if args.stage == "evaluate":
        if not _stage_done(out, "prepare", fingerprint) or not _stage_done(out, "map", fingerprint):
            raise RuntimeError("Run --stage prepare and --stage map before GT-dependent evaluation")
        _evaluate(config, data, out, fingerprint)
    if args.stage == "all":
        if not _stage_done(out, "event_images", fingerprint) or not _stage_done(out, "e2vid_images", fingerprint):
            raise RuntimeError("Run --stage representations before localization")
        _localize_all(config, data, out, fingerprint)
        _evaluate(config, data, out, fingerprint)
        _finalize_hybrid(config, out, fingerprint)
    if args.stage == "finalize":
        _finalize_hybrid(config, out, fingerprint)


if __name__ == "__main__":
    main()
