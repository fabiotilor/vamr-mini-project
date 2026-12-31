#!/usr/bin/env python3
"""NetVLAD retrieval time per query (01_peanuts_light), measured the same way for every method.

The per-query timers of the WP1/WP2 code start after retrieval, so it is timed here on the images of the timing pass
(timing_run.sh): one NetVLAD extraction plus top-10 search per query, networks in memory, 2 passes, second reported.
EI-Nexus retrieves from a 20 ms count image, i.e. the same operation as the count image. Runs on the GPU machine.
"""
import csv, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wp2_sweep_harmonized as h
from hloc import extract_features, pairs_from_retrieval
import torch

S = "01_peanuts_light"
O = h.DATA / "timing_01_v1"
MAP = h.DATA / f"wp2_sweep_harmonized_00_15/source_view/{S}/hybrid_auto_v1/map"
rep = O / f"wp2/sequences/{S}/representations/{S}"
names = [n.strip() for n in (MAP / "registered_reference_images.txt").read_text().split("\n") if n.strip()]
queries = sorted(p.name for p in (rep / "trailing_20ms/count").glob("*.png"))
assert len(queries) == 22
dirs = {"WP1_RGB": h.DATA / "sequences" / S / "images", "WP2_E2VID": rep / "trailing_5ms/e2vid",
        "WP2_count": rep / "trailing_20ms/count", "WP2_time_surface": rep / "trailing_10ms/time_surface"}
rows, tmp = [], O / "tmp_retrieval"; tmp.mkdir(exist_ok=True)
for p in range(2):
    for m, d in dirs.items():
        for q in queries:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            extract_features.main(extract_features.confs["netvlad"], d, image_list=[q], feature_path=tmp / "q.h5", overwrite=True)
            pairs_from_retrieval.main(tmp / "q.h5", tmp / "pairs.txt", num_matched=10, db_descriptors=MAP / "global-feats-netvlad.h5", db_list=names)
            torch.cuda.synchronize()
            if p:
                rows.append({"method": m, "frame": int(q.split("_")[-1][:-4]), "retrieval_s": time.perf_counter() - t0})
with open(O / "retrieval_timing.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
print("RETRIEVAL TIMING DONE", len(rows))
