#!/usr/bin/env python3
"""Validate an extracted EDS sequence and record archive provenance."""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import tarfile
import time

import h5py
import numpy as np
from PIL import Image


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gt_data(path: Path):
    ts, pos, quat = [], [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 8:
            raise ValueError(f"Malformed ground-truth line: {line}")
        ts.append(int((Decimal(fields[0]) * 1_000_000).to_integral_value()))
        pos.append([float(x) for x in fields[1:4]])
        quat.append([float(x) for x in fields[4:8]])
    ts, pos, quat = np.asarray(ts, np.int64), np.asarray(pos, float), np.asarray(quat, float)
    if not len(ts) or np.any(np.diff(ts) <= 0):
        raise ValueError("Ground-truth timestamps must be strictly increasing")
    if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(quat)):
        raise ValueError("Non-finite ground-truth pose data")
    norms = np.linalg.norm(quat, axis=1)
    if np.any(norms < 1e-8) or np.max(np.abs(norms - 1)) > 1e-2:
        raise ValueError("Invalid ground-truth quaternion norms")
    return ts, pos, quat, norms


def event_data(path: Path, width: int, height: int):
    with h5py.File(path, "r") as h5:
        if not {"t", "x", "y", "p"}.issubset(h5.keys()):
            raise ValueError("events.h5 must contain t,x,y,p")
        n = len(h5["t"])
        if not n or any(len(h5[k]) != n for k in ("x", "y", "p")):
            raise ValueError("Event arrays must have equal nonzero lengths")
        if h5["t"].dtype.kind not in "iu":
            raise ValueError("Event timestamps must use an integer dtype")
        t0, t1 = int(h5["t"][0]), int(h5["t"][-1])
        chunk_size = 4_000_000
        polarity_counts = [0, 0]
        # The timestamp column is 1.84 GB for this sequence. Loading it once is
        # bounded by the host's available RAM and avoids thousands of scalar
        # HDF5 reads for the RGB-window audit.
        all_t = np.empty(n, dtype=np.int64)
        for a in range(0, n, chunk_size):
            b = min(a + chunk_size, n)
            t = np.asarray(h5["t"][a:b], dtype=np.int64)
            all_t[a:b] = t
            x = np.asarray(h5["x"][a:b])
            y = np.asarray(h5["y"][a:b])
            p = np.asarray(h5["p"][a:b])
            if np.any(np.diff(t) < 0) or (a and int(t[0]) < previous):
                raise ValueError(f"Event timestamp order violation at index {a}")
            previous = int(t[-1])
            if np.any((x < 0) | (x >= width) | (y < 0) | (y >= height)):
                raise ValueError(f"Event coordinate outside {width}x{height} sensor")
            if not np.all(np.isin(p, [0, 1])):
                raise ValueError("Unexpected event polarity encoding; expected 0/1")
            polarity_counts[0] += int(np.count_nonzero(p == 0))
            polarity_counts[1] += int(np.count_nonzero(p == 1))
    return n, t0, t1, polarity_counts, all_t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--sequence-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--window-ms", type=int, default=10)
    args = ap.parse_args()
    archive, root, output = args.archive.resolve(), args.sequence_root.resolve(), args.output_dir.resolve()
    if not archive.is_file() or not root.is_dir():
        raise FileNotFoundError("Archive and extracted sequence root must exist")
    start_time = time.perf_counter()
    if args.window_ms != 10:
        raise ValueError("This pilot integrity validator expects the fixed 10 ms window")
    archive_hash = sha256(archive)
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        regular = {m.name.lstrip("./"): m.size for m in members if m.isfile()}
        links = [{"path": m.name.lstrip("./"), "linkname": m.linkname, "type": "symlink" if m.issym() else "hardlink"}
                 for m in members if m.issym() or m.islnk()]
    manifest_path = root / "extraction_manifest.json"
    if not manifest_path.exists():
        extracted = {}
        for rel, size in regular.items():
            path = root / rel
            if not path.is_file() or path.stat().st_size != size:
                raise ValueError(f"Extracted file missing/size mismatch: {rel}")
            extracted[rel] = size
        extraction_manifest = {
            "sequence": root.name, "archive_path": str(archive), "archive_size_bytes": archive.stat().st_size,
            "archive_sha256": archive_hash, "extraction_root": str(root),
            "regular_member_count": len(regular), "symlinks": links,
            "regular_file_bytes": sum(regular.values()), "extracted_file_bytes": sum(extracted.values()),
            "member_file_sizes_match": True, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        tmp = root / "extraction_manifest.json.tmp"
        tmp.write_text(json.dumps(extraction_manifest, indent=2, sort_keys=True) + "\n")
        tmp.replace(manifest_path)
    else:
        extraction_manifest = json.loads(manifest_path.read_text())
        if extraction_manifest.get("archive_sha256") != archive_hash:
            raise ValueError("Existing extraction manifest does not match the current archive")
        if extraction_manifest.get("member_file_sizes_match") is not True:
            raise ValueError("Existing extraction manifest does not validate archive member sizes")

    rgb_file = root / "images_timestamps.txt"
    rgb_ts = np.loadtxt(rgb_file, dtype=np.int64)
    if rgb_ts.ndim != 1 or not len(rgb_ts) or np.any(np.diff(rgb_ts) <= 0):
        raise ValueError("RGB timestamps must be strictly increasing int64 microseconds")
    names = sorted((p.name for p in (root / "images").glob("frame_*.png")), key=lambda n: int(Path(n).stem.split("_")[-1]))
    if len(names) != len(rgb_ts) or [int(Path(n).stem.split("_")[-1]) for n in names] != list(range(len(names))):
        raise ValueError("RGB filenames/timestamp rows do not form a complete 0-based sequence")
    dimensions = {}
    for name in names:
        with Image.open(root / "images" / name) as im:
            dimensions[im.size] = dimensions.get(im.size, 0) + 1
    if dimensions != {(640, 480): len(names)}:
        raise ValueError(f"Unexpected RGB image dimensions: {dimensions}")

    gt_ts, gt_pos, gt_quat, quat_norms = gt_data(root / "stamped_groundtruth.txt")
    n_events, event_start, event_end, polarity_counts, event_ts = event_data(root / "events.h5", 640, 480)
    gt_eligible = (rgb_ts >= gt_ts[0]) & (rgb_ts <= gt_ts[-1])
    starts = rgb_ts - (args.window_ms * 1000 // 2)
    ends = rgb_ts + (args.window_ms * 1000 // 2)
    full_windows = (starts >= event_start) & ((ends - 1) <= event_end)
    joint = gt_eligible & full_windows
    event_counts = []
    for t, ok in zip(rgb_ts, joint):
        if ok:
            a = np.searchsorted(event_ts, int(t) - 5000, side="left")
            b = np.searchsorted(event_ts, int(t) + 5000, side="left")
            event_counts.append(int(b - a))
    result = {
        "sequence": root.name, "archive_sha256": archive_hash,
        "archive_manifest": str(manifest_path),
        "rgb_count": len(names), "rgb_dimensions": {f"{w}x{h}": n for (w, h), n in dimensions.items()},
        "rgb_timestamp_range_us": [int(rgb_ts[0]), int(rgb_ts[-1])],
        "events_count": n_events, "events_timestamp_range_us": [event_start, event_end],
        "polarity_counts_0_1": polarity_counts,
        "groundtruth_count": len(gt_ts), "groundtruth_timestamp_range_us": [int(gt_ts[0]), int(gt_ts[-1])],
        "pose_values_finite": True, "groundtruth_quaternion_norm_min_max": [float(quat_norms.min()), float(quat_norms.max())],
        "gt_covered_rgb_count": int(gt_eligible.sum()),
        "complete_10ms_event_window_count": int(full_windows.sum()),
        "joint_gt_and_full_event_window_count": int(joint.sum()),
        "event_count_per_joint_query_min_median_max": ([int(min(event_counts)), int(np.median(event_counts)), int(max(event_counts))] if event_counts else []),
        "gt_extrapolation_used": False, "event_interval_convention": "[t-5000us,t+5000us)",
        "validated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "validation_seconds": time.perf_counter() - start_time,
    }
    output.mkdir(parents=True, exist_ok=True)
    outpath = output / "sequence_integrity_report.json"
    if outpath.exists():
        raise FileExistsError(f"Preserving existing integrity report: {outpath}")
    outpath.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
