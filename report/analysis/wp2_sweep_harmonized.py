#!/usr/bin/env python3
"""Fabio's WP1/WP2 trailing-window sweep (commit 6a5e609, code unchanged) on the maps EI-Nexus used, 00-15.

Only paths, the sequence list and the source view are set here; representations, NetVLAD top-10 retrieval,
SuperPoint+LightGlue, hloc PnP and scoring (cam1 GT, R_off) are his functions. One output folder per sequence,
so a rerun after an interruption skips finished sequences. Existing maps are only read (symlinks).
"""
import argparse, csv, json, os, shutil, sys, time, traceback
from pathlib import Path

HOME = Path.home()
CODE = HOME / "vamr_jobs/fabio_6a5e609"
DATA = HOME / "vamr_data"
MAPS = DATA / "own_run4_00_15/runs"
sys.path.insert(0, str(CODE / "scripts/analysis/dataset"))
import run_wp2_trailing_window_sweep as sw   # noqa: E402
from hloc import extract_features, localize_sfm, match_features  # noqa: E402
import pycolmap                              # noqa: E402

# Speed only: hloc reloads every network and the 3D map for each single query. Keep them in memory.
def cached_loader(load):
    models = {}
    def wrapped(root, name):
        cls = load(root, name)
        def build(conf):
            key = (name, json.dumps(conf, sort_keys=True, default=str))
            if key not in models:
                models[key] = cls(conf)
            return models[key]
        return build
    return wrapped

extract_features.dynamic_load = cached_loader(extract_features.dynamic_load)
match_features.dynamic_load = cached_loader(match_features.dynamic_load)
_localize, _rec = localize_sfm.main, {}
def localize_cached(sfm, *args, **kw):
    key = str(Path(sfm).resolve())
    if key not in _rec:
        _rec.clear(); _rec[key] = pycolmap.Reconstruction(key)
    return _localize(_rec[key], *args, **kw)
localize_sfm.main = localize_cached

def source_view(seq, root):
    """Folder shaped like a run5 run: symlinks to our map, GT frame set to cam1."""
    src, dst = MAPS / seq / "hybrid_auto_v1", root / seq / "hybrid_auto_v1"
    (dst / "map").mkdir(parents=True, exist_ok=True)
    (dst / "absolute_pose_evaluation_v1").mkdir(exist_ok=True)
    for n in ("prepared_sequence.json", "camera_calibration_resolved.json"):
        shutil.copy2(src / n, dst / n)
    meta = json.loads((src / "run_metadata.json").read_text())
    meta["config"]["released_ground_truth_frame"] = "event_cam1"
    sw.atomic_json(dst / "run_metadata.json", meta)
    # old centred results used another protocol: leave the historical reference empty
    (dst / "absolute_pose_evaluation_v1/per_query_results.csv").write_text("method\n")
    for n in ("reconstruction", "map_superpoint.h5", "registered_reference_images.txt"):
        if not (dst / "map" / n).exists():
            os.symlink(src / "map" / n, dst / "map" / n)
    glob = dst / "map/global-feats-netvlad.h5"
    if not glob.is_file():                       # exactly as _localize_method would create it
        names = [x for x in (src / "map/registered_reference_images.txt").read_text().split("\n") if x.strip()]
        tmp = glob.with_name("tmp-netvlad.h5"); tmp.unlink(missing_ok=True)
        extract_features.main(extract_features.confs["netvlad"], DATA / "sequences" / seq / "images",
                              image_list=[n.strip() for n in names], feature_path=tmp)
        tmp.rename(glob)
    return dst

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "wp2_sweep_harmonized_00_15")
    ap.add_argument("--seqs", nargs="*", default=sorted(p.name for p in MAPS.iterdir()))
    ap.add_argument("--durations", type=int, nargs="*", default=list(sw.DURATIONS_MS))
    a = ap.parse_args()
    sw.DATASET, sw.DURATIONS_MS = DATA, tuple(a.durations)
    sw.validate_runtime_prerequisites()
    failed = []
    for s in a.seqs:
        out = a.out / "sequences" / s
        if (out / "DONE").exists():
            print(f"{s}: done, skipped", flush=True); continue
        t0 = time.time()
        print(f"[{time.strftime('%F %T')}] {s}: start", flush=True)
        try:
            src = source_view(s, a.out / "source_view")
            sw.run_sweep(out, [{"sequence": s, "source": str(src)}])
            (out / "DONE").write_text(f"{time.time() - t0:.0f} s\n")
            print(f"[{time.strftime('%F %T')}] {s}: DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception:
            traceback.print_exc(); failed.append(s)
    rows = []
    for s in a.seqs:
        f = a.out / "sequences" / s / "per_query_results.csv"
        if (a.out / "sequences" / s / "DONE").exists():
            rows += [{**r, "sequence": s} for r in csv.DictReader(f.open())]
    if rows:
        sw.csv_write(a.out / "per_query_results.csv", rows)
        try: sw.aggregate_results(a.out, rows)
        except Exception: traceback.print_exc()
    print(f"[{time.strftime('%F %T')}] ALL DONE; rows {len(rows)}; failed: {failed or 'none'}", flush=True)

if __name__ == "__main__":
    main()
