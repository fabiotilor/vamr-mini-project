#!/usr/bin/env python3
"""Cross-sequence WP1/WP2: map of a light sequence, RGB frames and events of the dark/HDR sequence of the same scene.

Runs on the GPU machine next to wp2_sweep_harmonized.py (same networks, same harmonized maps, Fabio's sweep code
commit 6a5e609 unchanged). The source view combines the light map (reconstruction, SuperPoint features, NetVLAD
database of the light map images) with the query list, calibration and event/image data of the dark sequence.
The sweep's own scoring is skipped: it would align the light map with the dark GT. Poses are scored on the Mac
by cross_sequence_evaluate.py (light reference-only Sim(3), dark GT; both share one motion-capture frame).
hloc's retrieval drops map images whose file name equals the query name; across sequences equal names are
unrelated frames, so that mask is disabled here.
Usage: python cross_sequence_wp2.py [--pairs 01_peanuts_light:00_peanuts_dark ...]
"""
import argparse, json, os, shutil, sys, time, traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wp2_sweep_harmonized as h          # noqa: E402  (network/map caching, sweep module, paths)
from hloc import pairs_from_retrieval     # noqa: E402

sw = h.sw
PAIRS = ["01_peanuts_light:00_peanuts_dark", "02_rocket_earth_light:03_rocket_earth_dark",
         "06_ziggy_and_fuzz:07_ziggy_and_fuzz_hdr"]
_score = pairs_from_retrieval.pairs_from_score_matrix
pairs_from_retrieval.pairs_from_score_matrix = lambda scores, invalid, *a, **k: _score(scores, np.zeros_like(invalid), *a, **k)
# This PC shows rare transient HDF5 decompression errors on events.h5 (the files read cleanly in full, twice,
# with identical checksums). Retry such a read; every retry is logged. Event counts are checked afterwards.
import h5py  # noqa: E402
_getitem = h5py.Dataset.__getitem__
def _getitem_retry(self, key):
    for attempt in range(4):
        try:
            return _getitem(self, key)
        except OSError as exc:
            if attempt == 3:
                raise
            print(f"HDF5 READ RETRY {attempt + 1}: {self.file.filename} {self.name} {key}: {exc}", flush=True)
h5py.Dataset.__getitem__ = _getitem_retry
sw.evaluate_context = lambda config, prepared, calibration, data, source, run_key, method, rows: rows
sw.aggregate_results = lambda *a, **k: None
sw.aggregate_historical = lambda *a, **k: []


def cross_view(light, dark, root):
    lm, dk = h.MAPS / light / "hybrid_auto_v1", h.MAPS / dark / "hybrid_auto_v1"
    dst = root / dark / "hybrid_auto_v1"
    (dst / "map").mkdir(parents=True, exist_ok=True)
    (dst / "absolute_pose_evaluation_v1").mkdir(exist_ok=True)
    for n in ("prepared_sequence.json", "camera_calibration_resolved.json"):
        shutil.copy2(dk / n, dst / n)
    meta = json.loads((dk / "run_metadata.json").read_text())
    meta["config"]["released_ground_truth_frame"] = "event_cam1"
    sw.atomic_json(dst / "run_metadata.json", meta)
    (dst / "absolute_pose_evaluation_v1/per_query_results.csv").write_text("method\n")
    netvlad = h.DATA / "wp2_sweep_harmonized_00_15/source_view" / light / "hybrid_auto_v1/map/global-feats-netvlad.h5"
    assert netvlad.is_file(), netvlad
    for n, src in (("reconstruction", lm / "map/reconstruction"), ("map_superpoint.h5", lm / "map/map_superpoint.h5"),
                   ("registered_reference_images.txt", lm / "map/registered_reference_images.txt"),
                   ("global-feats-netvlad.h5", netvlad)):
        if not (dst / "map" / n).exists():
            os.symlink(src, dst / "map" / n)
    (dst / "cross_sequence.json").write_text(json.dumps({"map_sequence": light, "query_sequence": dark}) + "\n")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=h.DATA / "cross_light_dark_v1/wp2")
    ap.add_argument("--pairs", nargs="*", default=PAIRS)
    ap.add_argument("--durations", type=int, nargs="*", default=list(sw.DURATIONS_MS))
    a = ap.parse_args()
    sw.DATASET, sw.DURATIONS_MS = h.DATA, tuple(a.durations)
    sw.validate_runtime_prerequisites()
    failed = []
    for p in a.pairs:
        light, dark = p.split(":")
        out = a.out / f"{light}__{dark}"
        if (out / "DONE").exists():
            print(f"{p}: done, skipped", flush=True); continue
        t0 = time.time(); print(f"[{time.strftime('%F %T')}] {p}: start", flush=True)
        try:
            src = cross_view(light, dark, out / "source_view")
            sw.run_sweep(out, [{"sequence": dark, "source": str(src)}])
            (out / "DONE").write_text(f"{time.time() - t0:.0f} s\n")
            print(f"[{time.strftime('%F %T')}] {p}: DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception:
            traceback.print_exc(); failed.append(p)
    print(f"[{time.strftime('%F %T')}] ALL DONE; failed: {failed or 'none'}", flush=True)


if __name__ == "__main__":
    main()
