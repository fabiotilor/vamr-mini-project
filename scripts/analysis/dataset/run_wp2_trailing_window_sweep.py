#!/usr/bin/env python3
"""Run resumable WP2 trailing-window duration sweep against immutable run5 maps.

This script performs the full experiment only when explicitly invoked. It never
creates or modifies anything under the run4/run5 source roots.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import time

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_sequence_wp1_wp2 as runner
from event_window import (count_representation, ordered_e2vid_events,
                          time_surface_representation, trailing_bounds)

DATASET = Path("/media/fabio/DATA/VAMR-mini-project/dataset_evaluation_v1")
RUN5 = DATASET / "final_hybrid_evaluation_00_15_run5_cam1_roff"
SUMMARY = RUN5 / "analysis/dataset_summary_20261218_100338/dataset_summary.json"
SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "02_rocket_earth_light",
             "03_rocket_earth_dark", "06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr",
             "08_peanuts_running", "09_ziggy_flying_pieces", "11_all_characters",
             "13_airplane", "14_ziggy_in_the_arena")
DURATIONS_MS = (5, 10, 20, 50, 100)
METHODS = ("WP2_count", "WP2_time_surface", "WP2_E2VID")
DEFAULT_OUT = DATASET / "wp2_event_window_sweep_trailing_5_10_20_50_100ms_cam1"


def validate_eligibility(summary_path: Path = SUMMARY) -> dict:
    summary = json.loads(summary_path.read_text())
    rows = {row["sequence"]: row for row in summary["groundtruth_availability"]}
    for sequence in SEQUENCES:
        row = rows.get(sequence)
        if row is None or row.get("rows") != 88 or row.get("groundtruth_valid_rows") != 88:
            raise RuntimeError(f"run5 eligibility mismatch for {sequence}: {row}")
    excluded = {"04_floor_loop", "05_rpg_building", "10_office", "12_floor_eight_loop", "15_apartment_day"}
    if any(rows.get(name, {}).get("groundtruth_valid_rows") == 88 for name in excluded):
        raise RuntimeError("An explicitly excluded sequence unexpectedly has complete run5 GT")
    return {name: rows[name] for name in (*SEQUENCES, *sorted(excluded))}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def representation_cache_fingerprint(method: str, duration_ms: int, alignment: str,
                                     image_dir: Path, query_names: list[str]) -> str:
    """Bind localization feature caches to both temporal config and exact pixels."""
    digest = hashlib.sha256()
    config = json.dumps({"method": method, "duration_ms": int(duration_ms),
                         "alignment": alignment}, sort_keys=True, separators=(",", ":"))
    digest.update(config.encode())
    for name in sorted(query_names):
        image = image_dir / name
        if not image.is_file():
            raise FileNotFoundError(f"Representation image missing before localization: {image}")
        digest.update(name.encode())
        digest.update(bytes.fromhex(file_sha256(image)))
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def csv_write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def validate_runtime_prerequisites(config: dict | None = None) -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("WP2_E2VID requires CUDA, but torch.cuda.is_available() is false; no output directory was created")
    if config is not None:
        repo = Path(config["e2vid_repo"])
        checkpoint = Path(config["e2vid_checkpoint"])
        if not repo.is_dir() or not checkpoint.is_file():
            raise FileNotFoundError("E2VID repo/checkpoint from run5 provenance is missing")


def preflight(out: Path) -> tuple[list[dict], dict]:
    eligibility = validate_eligibility()
    jobs = []
    for sequence in SEQUENCES:
        source = RUN5 / "runs" / sequence / "hybrid_auto_v1"
        for rel in ("prepared_sequence.json", "camera_calibration_resolved.json",
            "reference_selection.csv", "query_selection.csv", "map/reconstruction/images.bin",
                    "map/reconstruction/cameras.bin", "map/reconstruction/points3D.bin",
                    "map/registered_reference_images.txt", "map/map_superpoint.h5",
                    "map/global-feats-netvlad.h5", "localization/WP1_RGB/localization_per_query.csv",
                    "absolute_pose_evaluation_v1/per_query_results.csv"):
            if not (source / rel).is_file():
                raise FileNotFoundError(f"run5 source artifact missing: {source / rel}")
        prepared = json.loads((source / "prepared_sequence.json").read_text())
        query_count = len(prepared.get("query_windows", []))
        if query_count != 22:
            raise RuntimeError(f"run5 unique query selection does not contain 22 rows: {sequence}")
        eval_rows = _read_csv(source / "absolute_pose_evaluation_v1/per_query_results.csv")
        method_counts = {method: sum(r.get("method") == method and str(r.get("groundtruth_valid")).lower() == "true"
                                     for r in eval_rows)
                         for method in ("WP1_RGB", *METHODS)}
        if method_counts != {method: 22 for method in ("WP1_RGB", *METHODS)}:
            raise RuntimeError(f"run5 per-method query/GT evidence mismatch for {sequence}: {method_counts}")
        run_metadata = json.loads((source / "run_metadata.json").read_text())
        map_state = json.loads((source / "stage_state/map.json").read_text())
        jobs.append({"sequence": sequence, "source": str(source), "unique_query_count": query_count,
                     "valid_method_query_rows": sum(method_counts.values()), "run5_method_counts": method_counts,
                     "run5_config_sha256": run_metadata.get("config_sha256"),
                     "map_stage_config_sha256": map_state.get("config_sha256"),
                     "camera_calibration_sha256": run_metadata.get("config", {}).get("camera_calibration_sha256")})
    return jobs, eligibility


def write_manifest(out: Path, jobs: list[dict], eligibility: dict, resume: bool) -> None:
    manifest_path = out / "experiment_manifest.json"
    first_config = json.loads((Path(jobs[0]["source"]) / "run_metadata.json").read_text())["config"]
    checkpoint = Path(first_config["e2vid_checkpoint"])
    provenance = {"schema_version": 1, "window_alignment": "trailing", "interval": "[t-duration,t)",
        "upper_bound_exclusive": True, "durations_ms": DURATIONS_MS, "methods": METHODS,
        "sequences": SEQUENCES, "wp1_baseline": "WP1_RGB localized once per sequence against reused run5 map",
        "run5_source": str(RUN5), "summary_source": str(SUMMARY),
        "sequence_eligibility": eligibility, "source_artifacts": jobs,
        "query_selection_semantics": "22 unique timestamps per sequence; run5 88/88 means 22 rows for each of four evaluated methods",
        "camera_frame": "cam1 event query; run5 registered RGB reference map; localization in cam1",
        "fixed_localization": {"matching": "SuperPoint + LightGlue", "retrieval": "run5 map NetVLAD, top 10",
            "ransac_threshold_px": 12, "ransac_seed": 42, "query_selection": "run5 prepared_sequence.json"},
        "representation_parameters": {"count": "combined polarity, sqrt scaled at p99.5", "time_surface_tau_ms": 5,
            "time_surface_decay_reference": "query timestamp t", "e2vid_warmup_ms": 1000,
            "e2vid_step_ms": 10, "e2vid_state": "reset for every query-duration; chronological warm-up then target"},
        "e2vid_checkpoint": str(checkpoint), "e2vid_checkpoint_sha256": file_sha256(checkpoint),
        "sweep_code_sha256": file_sha256(Path(__file__).resolve()),
        "resume": resume, "historical_centered_10ms": "run5 source retained as centered historical baseline"}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for key in ("durations_ms", "methods", "sequences", "window_alignment", "run5_source",
                    "source_artifacts", "e2vid_checkpoint_sha256", "sweep_code_sha256",
                    "representation_parameters"):
            if old.get(key) != provenance.get(key):
                raise RuntimeError(f"Resume manifest mismatch for {key}")
        return
    atomic_json(manifest_path, provenance)


def generate_event_images(sequence: str, source: Path, out: Path, prepared: dict,
                          duration_ms: int, tau_ms: int) -> tuple[list[dict], Path]:
    data = DATASET / "sequences" / sequence
    rep_dir = out / "representations" / sequence / f"trailing_{duration_ms}ms"
    count_dir, surface_dir = rep_dir / "count", rep_dir / "time_surface"
    count_dir.mkdir(parents=True, exist_ok=True); surface_dir.mkdir(parents=True, exist_ok=True)
    timestamps = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    rows = []
    with h5py.File(data / "events.h5", "r") as h5:
        g = h5["events"] if "events" in h5 else h5
        for q in prepared["query_windows"]:
            query_started = time.perf_counter()
            frame = int(q["frame"]); t = int(timestamps[frame]); start, end = trailing_bounds(t, duration_ms)
            lo, hi = runner._lower_bound(g["t"], start), runner._lower_bound(g["t"], end)
            ts = np.asarray(g["t"][lo:hi], dtype=np.int64)
            x = np.asarray(g["x"][lo:hi], dtype=np.int64); y = np.asarray(g["y"][lo:hi], dtype=np.int64)
            p = np.asarray(g["p"][lo:hi])
            if len(ts) and (np.any(ts < start) or np.any(ts >= end) or np.any(ts[1:] < ts[:-1])):
                raise RuntimeError("Event reader violated trailing interval or chronology")
            if len(x) and np.any((x < 0) | (x >= 640) | (y < 0) | (y >= 480)):
                raise ValueError(f"Event outside cam1 dimensions in {sequence}/{frame}")
            counts = count_representation(x, y, p)
            nz = counts[counts > 0]; scale = max(float(np.percentile(nz, 99.5)), 1.0) if len(nz) else 1.0
            count_img = (np.clip(np.sqrt(counts.astype(np.float32) / scale), 0, 1) * 255).astype(np.uint8)
            surf = time_surface_representation(x, y, ts, t, tau_ms)
            surface_img = np.round(surf * 255).astype(np.uint8)
            name = f"frame_{frame:010d}.png"
            Image.fromarray(count_img).save(count_dir / name)
            Image.fromarray(surface_img).save(surface_dir / name)
            rows.append({"sequence": sequence, "query": q["query"], "query_id": frame,
                "timestamp_us": t, "window_alignment": "trailing", "window_duration_ms": duration_ms,
                "window_start_us": start, "window_end_us_exclusive": end, "event_count": len(ts),
                "representation_generation_status": "complete", "time_surface_tau_ms": tau_ms,
                "time_surface_decay_reference_us": t, "count_image": str(count_dir / name),
                "time_surface_image": str(surface_dir / name),
                "representation_generation_seconds": time.perf_counter() - query_started})
    return rows, rep_dir


def e2vid_representations(sequence: str, source: Path, out: Path, prepared: dict,
                          duration_ms: int, config: dict) -> list[dict]:
    # A fresh zero state per query-duration; deterministic causal warm-up from
    # max(first event, t-duration-warmup) to target_start, then target interval.
    import torch
    repo, checkpoint = Path(config["e2vid_repo"]), Path(config["e2vid_checkpoint"])
    if not torch.cuda.is_available():
        raise RuntimeError("E2VID sweep requires CUDA; no substitute duration is permitted")
    sys.path.insert(0, str(repo.resolve()))
    from run_e2vid_wp2_pilot import build_model, make_voxel, read_events
    from types import SimpleNamespace
    from utils.inference_utils import CropParameters, EventPreprocessor
    device = torch.device("cuda:0"); model, _ = build_model(repo.resolve(), checkpoint.resolve(), device)
    pre = EventPreprocessor(SimpleNamespace(no_normalize=False, hot_pixels_file=None, flip=False))
    crop = CropParameters(640, 480, model.num_encoders)
    rep_dir = out / "representations" / sequence / f"trailing_{duration_ms}ms" / "e2vid"
    rep_dir.mkdir(parents=True, exist_ok=True)
    data = DATASET / "sequences" / sequence
    timestamps = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    rows = []
    with h5py.File(data / "events.h5", "r") as h5:
        g = h5["events"] if "events" in h5 else h5; source_start = int(g["t"][0])
        for q in prepared["query_windows"]:
            frame = int(q["frame"]); t = int(timestamps[frame]); start, end = trailing_bounds(t, duration_ms)
            image_path = rep_dir / f"frame_{frame:010d}.png"
            started = time.perf_counter(); state = None; warm_count = 0
            context = max(source_start, start - int(config.get("e2vid_warmup_ms", 1000)) * 1000)
            step = int(config.get("e2vid_step_ms", 10)) * 1000
            with torch.inference_mode():
                for a in range(context, start, step):
                    b = min(a + step, start); events = read_events(h5, a, b)
                    if len(events):
                        voxel = pre(make_voxel(events, model.num_bins, repo, device).unsqueeze(0))
                        _, state = model(crop.pad(voxel), state); warm_count += len(events)
                events = read_events(h5, start, end)
                lo, hi = runner._lower_bound(g["t"], start), runner._lower_bound(g["t"], end)
                if len(events) != hi - lo:
                    raise RuntimeError("E2VID input count differs from the trailing half-open slice")
                if not len(events):
                    raise RuntimeError(f"No events for E2VID {sequence}/{frame}/{duration_ms}ms")
                voxel = pre(make_voxel(events, model.num_bins, repo, device).unsqueeze(0))
                pred, state = model(crop.pad(voxel), state)
                image = pred[0, 0, crop.iy0:crop.iy1, crop.ix0:crop.ix1].clamp(0, 1).cpu().numpy()
            Image.fromarray(np.round(image * 255).astype(np.uint8)).save(image_path)
            rows.append({"sequence": sequence, "query": q["query"], "query_id": frame,
                "timestamp_us": t, "window_alignment": "trailing", "window_duration_ms": duration_ms,
                "window_start_us": start, "window_end_us_exclusive": end,
                "event_count": len(events), "warmup_event_count": warm_count,
                "warmup_ms": config.get("e2vid_warmup_ms", 1000), "state_reset": True,
                "representation_generation_status": "complete", "representation_generation_seconds": time.perf_counter()-started,
                "e2vid_image": str(image_path)})
            if len(rows) % 5 == 0 or len(rows) == len(prepared["query_windows"]):
                print(f"{sequence} E2VID trailing {duration_ms} ms: {len(rows)}/{len(prepared['query_windows'])} queries",
                      flush=True)
    return rows


def main() -> None:
    global RUN5, SUMMARY
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run5-root", type=Path, default=RUN5)
    args = ap.parse_args()
    RUN5 = args.run5_root.resolve()
    SUMMARY = RUN5 / "analysis/dataset_summary_20261218_100338/dataset_summary.json"
    jobs, eligibility = preflight(args.output_dir)
    first_config = json.loads((Path(jobs[0]["source"]) / "run_metadata.json").read_text())["config"]
    validate_runtime_prerequisites(first_config)
    if args.resume:
        if not args.output_dir.is_dir():
            raise FileNotFoundError("--resume requires an existing sweep output directory")
    else:
        if args.output_dir.exists():
            raise FileExistsError(f"Output directory already exists; choose a new unique path: {args.output_dir}")
        args.output_dir.mkdir(parents=True, exist_ok=False)
    write_manifest(args.output_dir, jobs, eligibility, args.resume)
    run_sweep(args.output_dir, jobs)


def run_sweep(out: Path, jobs: list[dict]) -> None:
    # This code path is reached only by explicit manual CLI invocation.
    sweep_started = time.perf_counter()
    all_rows = []
    historical = []
    from scipy.spatial.transform import Rotation
    for job in jobs:
        seq, source = job["sequence"], Path(job["source"])
        data = DATASET / "sequences" / seq
        prepared = json.loads((source / "prepared_sequence.json").read_text())
        calibration = json.loads((source / "camera_calibration_resolved.json").read_text())
        with (source / "run_metadata.json").open() as f: config = json.load(f)["config"]
        config["event_window_alignment"] = "trailing"
        wp1_target = out / "localization" / seq / "WP1_RGB" / "fixed_baseline"
        if not (wp1_target / "sweep_complete.json").exists():
            rgb_names = [q["query"] for q in prepared["query_windows"]]
            rgb_rows = localize_sweep_method(config, "WP1_RGB", data / "images", rgb_names,
                                             calibration, data, source, wp1_target, 0)
            for row in rgb_rows:
                returned = str(row.get("localization_returned")).lower() == "true"
                row["localization_returned"] = returned
                row.update({"sequence": seq, "window_alignment": "not_applicable",
                            "window_duration_ms": "", "pose_returned": returned,
                            "localization_status": "returned" if returned else "failed"})
            csv_write(wp1_target / "localization_per_query.csv", rgb_rows)
            atomic_json(wp1_target / "sweep_complete.json", {"method": "WP1_RGB", "evaluated_once": True})
        else:
            rgb_rows = _read_csv(wp1_target / "localization_per_query.csv")
            for row in rgb_rows:
                row["localization_returned"] = str(row.get("localization_returned")).lower() == "true"
                row["pose_returned"] = row["localization_returned"]
        wp1_rows = evaluate_context(config, prepared, calibration, data, source,
                                    wp1_target, "WP1_RGB", rgb_rows)
        csv_write(wp1_target / "localization_per_query.csv", wp1_rows)
        all_rows.extend(wp1_rows)
        for duration in DURATIONS_MS:
            print(f"{seq}: generating trailing {duration} ms count/time-surface and E2VID representations", flush=True)
            event_rows, _ = generate_event_images(seq, source, out, prepared, duration,
                                                   int(config.get("time_surface_tau_ms", 5)))
            e2vid_rows = e2vid_representations(seq, source, out, prepared, duration, config)
            repbase = out / "representations" / seq / f"trailing_{duration}ms"
            for method, repdir, names in (
                ("WP2_count", repbase / "count", [f"frame_{int(q['frame']):010d}.png" for q in prepared["query_windows"]]),
                ("WP2_time_surface", repbase / "time_surface", [f"frame_{int(q['frame']):010d}.png" for q in prepared["query_windows"]]),
                ("WP2_E2VID", repbase / "e2vid", [f"frame_{int(q['frame']):010d}.png" for q in prepared["query_windows"]])):
                run_key = out / "localization" / seq / method / f"trailing_{duration}ms"
                done = run_key / "sweep_complete.json"
                if done.exists():
                    cached = json.loads(done.read_text()); all_rows.extend(cached["rows"]); continue
                # The method localizer accepts run-specific outputs. Its proven
                # implementation is invoked with a copied map tree link-free view.
                local_rows = localize_sweep_method(config, method, repdir, names, calibration,
                                                   data, source, run_key, duration)
                rows = []
                for row in local_rows:
                    returned = str(row.get("localization_returned")).lower() == "true"
                    rows.append(dict(row, sequence=seq, window_alignment="trailing",
                        window_duration_ms=duration,
                        localization_status="returned" if returned else "failed",
                        localization_returned=returned, pose_returned=returned))
                event_by_id = {int(r["query_id"]): r for r in (event_rows if method != "WP2_E2VID" else e2vid_rows)}
                for row in rows:
                    row.update({k:v for k,v in event_by_id[int(row["frame"])].items()
                                if k not in {"sequence", "query", "query_id"}})
                    row["total_runtime_seconds"] = float(row.get("runtime_seconds", 0) or 0) + float(
                        row.get("representation_generation_seconds", 0) or 0)
                rows = evaluate_context(config, prepared, calibration, data, source, run_key, method, rows)
                csv_write(run_key / "localization_per_query.csv", rows)
                atomic_json(done, {"rows": rows, "duration_ms": duration, "method": method})
                all_rows.extend(rows)
                print(f"{seq} {method} trailing {duration}ms: {sum(r['pose_returned'] for r in rows)}/{len(rows)} poses", flush=True)
        csv_write(out / "metadata" / f"{seq}_event_representations.csv", event_rows)
        csv_write(out / "metadata" / f"{seq}_e2vid_representations.csv", e2vid_rows)
        historical_path = source / "absolute_pose_evaluation_v1/per_query_results.csv"
        for row in _read_csv(historical_path):
            if row.get("method") in METHODS:
                historical.append({**row, "window_alignment": "centered_historical",
                                   "window_duration_ms": 10, "comparison_source": str(historical_path)})
        print(f"completed sequence {seq}", flush=True)
    csv_write(out / "per_query_results.csv", all_rows)
    csv_write(out / "historical_centered_10ms_reference.csv", historical)
    aggregate_results(out, all_rows)
    csv_write(out / "historical_centered_10ms_summary.csv", aggregate_historical(historical))
    elapsed = time.perf_counter() - sweep_started
    atomic_json(out / "runtime_resource_summary.json", {
        "total_runtime_seconds": elapsed,
        "peak_process_ram_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "python": platform.python_version(), "torch_cuda": "recorded from active environment at runtime",
        "gpu_memory_note": "E2VID is processed sequentially with one model and per-query reset; no configurations run concurrently"})


def localize_sweep_method(config, method, image_dir, query_names, calibration, data, source, out, duration):
    """Run existing HLoc logic against run5 map with all writable artifacts in out."""
    # Create isolated temporary context containing links to read-only map artifacts.
    # _localize_method writes only under `out`; source map reads remain untouched.
    out.mkdir(parents=True, exist_ok=True)
    map_dir = out / "map"
    if not map_dir.exists():
        map_dir.mkdir()
        for name in ("reconstruction", "map_superpoint.h5", "global-feats-netvlad.h5", "registered_reference_images.txt"):
            src = source / "map" / name
            dst = map_dir / name
            if src.is_dir(): os.symlink(src, dst, target_is_directory=True)
            else: os.symlink(src, dst)
    # runner function expects output/map and outputs/localization/method. We pass
    # this isolated context, then collect per-query CSV from its localized area.
    context = out / "context"
    context.mkdir(exist_ok=True)
    if not (context / "map").exists(): os.symlink(map_dir, context / "map", target_is_directory=True)
    link = context / "global-feats-netvlad.h5"
    if not link.exists(): os.symlink(source / "map/global-feats-netvlad.h5", link)
    if not (context / "localization").exists(): (context / "localization").mkdir()
    fingerprint = representation_cache_fingerprint(method,
        duration if duration else int(config.get("event_window_ms", 10)),
        "trailing" if method != "WP1_RGB" else "not_applicable", image_dir, query_names)
    local_config = dict(config)
    local_config["event_window_ms"] = duration if duration else config.get("event_window_ms", 10)
    runner._localize_method(local_config, method, image_dir, query_names,
        calibration["cam0_opencv"] if method == "WP1_RGB" else calibration["cam1_opencv"],
        data, context, fingerprint)
    return _read_csv(context / "localization" / method / "localization_per_query.csv")


def evaluate_context(config, prepared, calibration, data, source, run_key, method, rows):
    """Apply run5 reference-only frame alignment and official GT validity rules."""
    import run_sequence_wp1_wp2 as runner
    from scipy.spatial.transform import Rotation
    context = run_key / "evaluation_context"
    context.mkdir(exist_ok=True)
    if not (context / "map").exists():
        (context / "map").mkdir()
        os.symlink(source / "map/reconstruction", context / "map/reconstruction", target_is_directory=True)
        os.symlink(source / "map/registered_reference_images.txt", context / "map/registered_reference_images.txt")
    atomic_json(context / "prepared_sequence.json", prepared)
    atomic_json(context / "camera_calibration_resolved.json", calibration)
    atomic_json(context / "run_metadata.json", {"config": config, "config_sha256": "sweep"})
    (context / "localization" / method).mkdir(parents=True, exist_ok=True)
    poses_path = context / "localization" / method / "localization_results.txt"
    if not poses_path.exists():
        source_context = run_key / "context" / "localization" / method / "localization_results.txt"
        # localization helper's consolidated pose file is stored in its context.
        shutil.copy2(source_context, poses_path)
    evaluation_dir = run_key / "evaluation"
    evaluation_dir.mkdir(exist_ok=True)
    runner._frame_alignment_hypotheses(context / "map/reconstruction", prepared, data,
                                       calibration, evaluation_dir,
                                       config.get("released_ground_truth_frame", "event_cam1"))
    alignment_record = json.loads((evaluation_dir / "frame_alignment_hypotheses.json").read_text())
    alignment = alignment_record.get("rgb_gt_hypothesis", {})
    if alignment_record.get("alignment_available") is True:
        residual_pos = alignment.get("position_residual_median_p95", [None, None])
        residual_rot = alignment.get("rotation_residual_deg_median_p95", [None, None])
        if (len(residual_pos) < 2 or len(residual_rot) < 2 or residual_pos[1] is None or residual_rot[1] is None
                or float(residual_pos[1]) > 0.20 or float(residual_rot[1]) > 10.0):
            alignment_record["alignment_available"] = False
            alignment_record["reason"] = "reference-only alignment failed the existing 0.20 m / 10 deg P95 quality gate"
    scale = float(alignment.get("sim3_scale", 1.0))
    rotation = np.asarray(alignment.get("sim3_rotation", np.eye(3)))
    translation = np.asarray(alignment.get("sim3_translation_m", np.zeros(3)))
    offset = np.asarray(alignment.get("rotation_offset_R_off", np.eye(3)))
    gt = runner.GroundTruth.from_file(data / "stamped_groundtruth.txt",
        float(config.get("ground_truth_max_gap_factor", 3.0)))
    timestamps = np.loadtxt(data / "images_timestamps.txt", dtype=np.int64)
    pose_map = runner._read_pose_file(run_key / "context" / "localization" / method / "localization_results.txt")
    for row in rows:
        frame = int(row["frame"]); t = int(timestamps[frame]); row["timestamp_us"] = t
        row["groundtruth_valid"] = False; row["groundtruth_rejection_reason"] = ""
        row["position_error_m"] = ""; row["rotation_error_deg"] = ""; row["success_0p10m_5deg"] = False
        row["evaluation_status"] = "pending"
        try:
            center_gt_rgb, rotation_gt_rgb = gt.interpolate_rgb(t)
        except Exception as exc:
            row["groundtruth_rejection_reason"] = str(exc); continue
        row["groundtruth_valid"] = True
        row["evaluation_status"] = "groundtruth_valid"
        qname = row.get("query_image", row.get("query"))
        estimated = pose_map.get(qname)
        if estimated is None:
            row["localization_status"] = "failed"
            row["pose_returned"] = False
            row["evaluation_status"] = "localization_failed"
            continue
        if alignment_record.get("alignment_available") is not True:
            row["evaluation_status"] = "alignment_unavailable"
            row["evaluation_unavailable_reason"] = alignment_record.get("reason", "alignment unavailable")
            continue
        center, rot = estimated
        center = scale * (rotation @ center) + translation
        rot = rotation @ rot
        from ground_truth import rgb_pose_to_event
        if method == "WP1_RGB":
            center, rot_obj = rgb_pose_to_event(center, Rotation.from_matrix(rot),
                                                 np.asarray(calibration["T_event_rgb"]))
            rot = rot_obj.as_matrix()
        if config.get("released_ground_truth_frame", "rgb_cam0") == "event_cam1":
            gt_event_center, gt_event_rot = center_gt_rgb, rotation_gt_rgb
        else:
            gt_event_center, gt_event_rot = rgb_pose_to_event(center_gt_rgb, rotation_gt_rgb,
                                                               np.asarray(calibration["T_event_rgb"]))
        rot = rot @ offset.T
        row["position_error_m"] = float(np.linalg.norm(center - gt_event_center))
        row["rotation_error_deg"] = float(np.degrees(Rotation.from_matrix(gt_event_rot.as_matrix().T @ rot).magnitude()))
        row["success_0p10m_5deg"] = row["position_error_m"] <= float(config["success_position_m"]) and row["rotation_error_deg"] <= float(config["success_rotation_deg"])
        row["evaluation_status"] = "evaluated"
        row["groundtruth_event_center_m"] = json.dumps(gt_event_center.tolist())
    return rows


def _read_csv(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))


def aggregate_results(out: Path, rows: list[dict]) -> None:
    groups = {}
    for row in rows:
        if row.get("method") == "WP1_RGB":
            continue
        key = (row["method"], int(row["window_duration_ms"]))
        groups.setdefault(key, []).append(row)
    aggregates = []
    for (method, duration), group in sorted(groups.items()):
        gt_valid = [r for r in group if str(r.get("groundtruth_valid")).lower() == "true"]
        returned = [r for r in gt_valid if str(r.get("pose_returned")).lower() == "true"]
        successful = [r for r in returned if str(r.get("success_0p10m_5deg")).lower() == "true"]
        positions = [float(r["position_error_m"]) for r in returned if r.get("position_error_m") not in ("", None)]
        rotations = [float(r["rotation_error_deg"]) for r in returned if r.get("rotation_error_deg") not in ("", None)]
        aggregates.append({"method": method, "window_alignment": "trailing", "duration_ms": duration,
            "queries": len(group), "groundtruth_valid": len(gt_valid), "poses_returned": len(returned),
            "groundtruth_rejected": len(group)-len(gt_valid), "localization_failures": len(group)-sum(str(r.get("pose_returned")).lower() == "true" for r in group),
            "successes_0p10m_5deg": len(successful), "success_rate_among_valid_gt": len(successful)/len(gt_valid) if gt_valid else "",
            "median_position_error_m": float(np.median(positions)) if positions else "",
            "p95_position_error_m": float(np.percentile(positions,95)) if positions else "",
            "median_rotation_error_deg": float(np.median(rotations)) if rotations else "",
            "p95_rotation_error_deg": float(np.percentile(rotations,95)) if rotations else ""})
    baseline = [r for r in rows if r.get("method") == "WP1_RGB"]
    valid_baseline = [r for r in baseline if str(r.get("groundtruth_valid")).lower() == "true"]
    successful_baseline = [r for r in valid_baseline if str(r.get("success_0p10m_5deg")).lower() == "true"]
    baseline_rate = len(successful_baseline) / len(valid_baseline) if valid_baseline else ""
    for row in aggregates:
        row["wp1_rgb_baseline_success_rate"] = baseline_rate
        row["success_rate_delta_vs_wp1"] = (row["success_rate_among_valid_gt"] - baseline_rate
            if baseline_rate != "" and row["success_rate_among_valid_gt"] != "" else "")
    csv_write(out / "wp1_rgb_fixed_baseline_summary.csv", [{"method": "WP1_RGB",
        "window_alignment": "not_applicable", "evaluated_once_per_sequence": True,
        "queries": len(baseline), "groundtruth_valid": len(valid_baseline),
        "successes_0p10m_5deg": len(successful_baseline),
        "success_rate_among_valid_gt": baseline_rate}])
    csv_write(out / "method_duration_summary.csv", aggregates)
    atomic_json(out / "method_duration_summary.json", {"window_alignment": "trailing", "aggregates": aggregates})


def aggregate_historical(rows: list[dict]) -> list[dict]:
    result = []
    for method in METHODS:
        group = [r for r in rows if r.get("method") == method]
        valid = [r for r in group if str(r.get("groundtruth_valid")).lower() == "true"]
        successful = [r for r in valid if str(r.get("success_0p10m_5deg")).lower() == "true"]
        result.append({"method": method, "window_alignment": "centered_historical",
            "duration_ms": 10, "queries": len(group), "groundtruth_valid": len(valid),
            "successes_0p10m_5deg": len(successful),
            "success_rate_among_valid_gt": len(successful)/len(valid) if valid else ""})
    return result


if __name__ == "__main__":
    main()
