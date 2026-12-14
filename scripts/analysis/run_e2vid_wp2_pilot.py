#!/usr/bin/env python3
"""Reconstruct two EDS event-camera query windows with official RPG E2VID.

The official E2VID repository and checkpoint are supplied by command line and
are deliberately kept outside Git. Each target is reconstructed independently:
fresh recurrent state, one second of preceding 10 ms warm-up windows, then the
exact symmetric 10 ms target window centered at the RGB timestamp.
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/01_peanuts_light"
DEFAULT_FRAME_IDS = (500, 1770)
HALF_WINDOW_US = 5_000
WARMUP_US = 1_000_000
STEP_US = 10_000
WIDTH, HEIGHT = 640, 480


def lower_bound(ds, value):
    lo, hi = 0, len(ds)
    while lo < hi:
        mid = (lo + hi) // 2
        if int(ds[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def read_events(group, start, end):
    a, b = lower_bound(group["t"], start), lower_bound(group["t"], end)
    # Keep epoch timestamps integral until after subtracting the window origin.
    # Casting ~1.6e15 us timestamps directly to float32 destroys microsecond
    # ordering before the official voxel builder normalizes them.
    t_abs = np.asarray(group["t"][a:b], dtype=np.int64)
    x = np.asarray(group["x"][a:b], dtype=np.float32)
    y = np.asarray(group["y"][a:b], dtype=np.float32)
    p = np.asarray(group["p"][a:b], dtype=np.float32)
    if not len(t_abs):
        return np.empty((0, 4), dtype=np.float32)
    if np.any(np.diff(t_abs) < 0):
        raise ValueError("Event timestamps in requested window are not ordered")
    if np.any((x < 0) | (x >= WIDTH) | (y < 0) | (y >= HEIGHT)):
        raise ValueError("Event coordinates fall outside 640x480 sensor bounds")
    if np.any(~np.isin(p, (0, 1))):
        raise ValueError("Unexpected EDS polarity encoding; expected 0/1")
    # The exact epoch origin is irrelevant to temporal binning. Relative us
    # retain all timestamp precision when represented by float32.
    t_relative = (t_abs - t_abs[0]).astype(np.float32)
    return np.column_stack((t_relative, x, y, p)).astype(np.float32, copy=False)


def build_model(repo, checkpoint, device):
    sys.path.insert(0, str(repo))
    from model.model import E2VIDRecurrent
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if raw.get("arch") != "E2VIDRecurrent":
        raise ValueError(f"Checkpoint architecture is {raw.get('arch')!r}, expected E2VIDRecurrent")
    model = E2VIDRecurrent(raw["model"])
    model.load_state_dict(raw["state_dict"], strict=True)
    model.to(device).eval()
    return model, raw["model"]


def make_voxel(events, bins, repo, device):
    if len(events) == 0:
        raise ValueError("Empty event window cannot be represented by official voxel builder")
    from utils.inference_utils import events_to_voxel_grid_pytorch
    # Official implementation mutates event timestamp and polarity columns.
    # Pass a disposable copy and retain the HDF5 source unchanged.
    event_copy = events.copy()
    return events_to_voxel_grid_pytorch(
        event_copy, num_bins=bins, width=WIDTH, height=HEIGHT, device=device
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True, help="checkout of uzh-rpg/rpg_e2vid")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA / "e2vid_wp2_pilot")
    parser.add_argument("--frame", type=int, help="run one query")
    parser.add_argument("--frames-file", type=Path, help="text file containing RGB query image names")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")
    if not args.repo.is_dir() or not args.checkpoint.is_file():
        raise FileNotFoundError("Provide the official E2VID repository and checkpoint")
    args.output.mkdir(parents=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This pilot is configured to require CUDA")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    model, model_config = build_model(args.repo.resolve(), args.checkpoint.resolve(), device)
    from utils.inference_utils import CropParameters, EventPreprocessor
    from types import SimpleNamespace

    # Match official E2VID event normalization; leave orientation unchanged.
    preprocessor = EventPreprocessor(SimpleNamespace(
        no_normalize=False, hot_pixels_file=None, flip=False
    ))
    crop = CropParameters(WIDTH, HEIGHT, model.num_encoders)
    timestamps = np.loadtxt(DATA / "images_timestamps.txt", dtype=np.int64)
    results = []
    if args.frames_file:
        selected = tuple(sorted({int(Path(line.strip()).stem.split("_")[-1])
                                 for line in args.frames_file.read_text().splitlines()
                                 if line.strip()}))
    else:
        selected = (args.frame,) if args.frame is not None else DEFAULT_FRAME_IDS
    if not selected:
        raise ValueError("No query frames selected")
    with h5py.File(DATA / "events.h5", "r") as h5:
        for frame in selected:
            target_us = int(timestamps[frame])
            target_start, target_end = target_us - HALF_WINDOW_US, target_us + HALF_WINDOW_US
            context_start = max(int(h5["t"][0]), target_start - WARMUP_US)
            state = None  # independent state reset for each target query
            warmup_count = 0
            event_counts = []
            t0 = time.perf_counter()
            with torch.inference_mode():
                # Process consecutive preceding fixed-duration chunks to warm recurrent state.
                for start in range(context_start, target_start, STEP_US):
                    end = min(start + STEP_US, target_start)
                    ev = read_events(h5, start, end)
                    if not len(ev):
                        continue
                    voxel = make_voxel(ev, model.num_bins, args.repo, device)
                    voxel = preprocessor(voxel.unsqueeze(0))
                    pred, state = model(crop.pad(voxel), state)
                    warmup_count += len(ev)
                    event_counts.append(len(ev))
                target_events = read_events(h5, target_start, target_end)
                voxel = make_voxel(target_events, model.num_bins, args.repo, device)
                voxel = preprocessor(voxel.unsqueeze(0))
                pred, state = model(crop.pad(voxel), state)
                image = pred[0, 0, crop.iy0:crop.iy1, crop.ix0:crop.ix1].clamp(0, 1)
                image_np = image.cpu().numpy()
            elapsed = time.perf_counter() - t0
            out_name = f"e2vid_{frame:04d}.png"
            Image.fromarray(np.round(image_np * 255).astype(np.uint8), mode="L").save(args.output / out_name)
            row = {
                "frame_id": frame,
                "timestamp_us": target_us,
                "target_start_us": target_start,
                "target_end_us_exclusive": target_end,
                "target_window_ms": (target_end-target_start)/1000,
                "target_event_count": len(target_events),
                "warmup_start_us": context_start,
                "warmup_duration_ms": (target_start-context_start)/1000,
                "warmup_event_count": warmup_count,
                "warmup_nonempty_windows": sum(n > 0 for n in event_counts),
                "image": out_name,
                "runtime_seconds": elapsed,
                "output_min": float(image_np.min()),
                "output_max": float(image_np.max()),
                "output_mean": float(image_np.mean()),
                "output_std": float(image_np.std()),
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device),
            }
            results.append(row)
            print(json.dumps(row, indent=2))
            del state, pred, voxel
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    with (args.output / "e2vid_reconstruction_per_query.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    metadata = {
        "implementation": "https://github.com/uzh-rpg/rpg_e2vid",
        "implementation_commit": __import__("subprocess").check_output(
            ["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "checkpoint_source": "https://rpg.ifi.uzh.ch/data/E2VID/models/E2VID_lightweight.pth.tar",
        "checkpoint_filename": args.checkpoint.name,
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "model_architecture": "E2VIDRecurrent",
        "model_config": model_config,
        "device": torch.cuda.get_device_name(device),
        "cuda_version": torch.version.cuda,
        "preprocessing": "Official RPG E2VID five-bin bilinear temporal voxel grid; p=0 maps to -1, p=1 to +1; normalize nonzero voxels to zero mean and unit standard deviation; no flip; 640x480.",
        "timestamp_precision": "Subtract each window's first int64 timestamp before converting relative microseconds to float32.",
        "state": "Fresh state for each query; one second preceding context fed in consecutive 10 ms windows, then centered target window.",
        "target_window": "[RGB timestamp - 5000 us, RGB timestamp + 5000 us), 10 ms total.",
        "target_frames": list(selected),
        "python": sys.version,
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved pilot to {args.output}")


if __name__ == "__main__":
    main()
