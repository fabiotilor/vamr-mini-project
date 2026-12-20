"""Compact export of the harmonized WP1/WP2 window sweep (all 16 sequences, same maps as EI-Nexus).

Usage: python report/analysis/wp2_sweep_export.py <folder with per_query_results.csv and retrieval_pairs.csv>
Writes out/wp2_sweep_queries.csv: one row per sequence, method, trailing window (0 = RGB) and query.
gt_valid follows the EI-Nexus evaluation, which applies the map alignment check (10 and 15 are not scored).
"""
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
src = Path(sys.argv[1])
r = pd.read_csv(src / "per_query_results.csv")
r["window_ms"] = r.window_duration_ms.fillna(0).astype(int)
r["frame"] = r.frame.astype(int)
p = pd.read_csv(src / "retrieval_pairs.csv")
p["gap"] = (p.map_frame - p.frame).abs()
key = ["sequence", "method", "window_ms", "frame"]
g = p.groupby(key).gap.min().rename("nearest_candidate_gap").reset_index()
t = p[p["rank"] == 0][key + ["map_frame"]].rename(columns={"map_frame": "top1_map_frame"})
r = r.merge(g, on=key, validate="1:1").merge(t, on=key, validate="1:1")
e = pd.read_csv(OUT / "einexus_full_queries.csv")
valid = e[(e.label == "EI-Nexus t20ms") & e.gt_valid.astype(bool)][["sequence", "frame"]].assign(gt_valid=True)
r = r.merge(valid, on=["sequence", "frame"], how="left")
r["gt_valid"] = r.gt_valid.eq(True)
r = r.rename(columns={"success_0p10m_5deg": "success"})
r["success"] = r.success.astype(str).eq("True")
cols = key + ["timestamp_us", "gt_valid", "localization_returned", "event_count", "pnp_inliers", "position_error_m",
              "rotation_error_deg", "success", "nearest_candidate_gap", "top1_map_frame"]
assert len(r) == 16 * 22 * 16 and not r.duplicated(key).any()
r[cols].sort_values(key).to_csv(OUT / "wp2_sweep_queries.csv", index=False)
print(len(r), "rows;", int(r[r.method == "WP1_RGB"].gt_valid.sum()), "GT-valid queries")
