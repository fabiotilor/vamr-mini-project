"""Runtime table of report.tex: median seconds per query on 01_peanuts_light, each method at its best window.

Input: data/timing_01_v1/ (timing_run.sh, timing_retrieval.py on the RTX 3070 machine). Writes out/timing_queries.csv.
E2VID: the representation time contains 100 warm-up steps of 10 ms plus the 5 ms window.
Run from the repo root; if data/ is missing, the table is rebuilt from out/timing_queries.csv.
"""
from pathlib import Path
import pandas as pd
D, OUT = Path("data/timing_01_v1"), Path("report/analysis/out/timing_queries.csv")
if D.is_dir():
    w = pd.read_csv(D / "wp2/per_query_results.csv"); w["win"] = w.window_duration_ms.fillna(0).astype(int)
    best = {"WP1_RGB": 0, "WP2_E2VID": 5, "WP2_count": 20, "WP2_time_surface": 10}
    w = w[[best[m] == x for m, x in zip(w.method, w.win)]]
    r = pd.read_csv(D / "retrieval_timing.csv")
    w = w.merge(r, on=["method", "frame"], validate="1:1")
    t = pd.DataFrame({"method": w.method, "frame": w.frame, "representation_s": w.representation_generation_seconds.fillna(0),
                      "retrieval_s": w.retrieval_s, "matching_s": w.feature_seconds + w.matching_seconds, "pose_s": w.localization_seconds})
    e = pd.read_csv(D / "einexus/einexus_timing_t20.csv")
    c = t[t.method == "WP2_count"].set_index("frame")       # count image and retrieval: same operation as WP2 count t20
    t = pd.concat([t, pd.DataFrame({"method": "WP3_EINexus", "frame": e.frame,
        "representation_s": e.voxel_grid_s + c.representation_s.reindex(e.frame).values, "retrieval_s": c.retrieval_s.reindex(e.frame).values,
        "matching_s": e.einexus_matching_s, "pose_s": e.lifting_s + e.pnp_s})])
    t["total_s"] = t.filter(like="_s").sum(axis=1)
    assert len(t) == 110 and not t.isna().any().any()
    t.round(5).to_csv(OUT, index=False)
t = pd.read_csv(OUT)
print(t.groupby("method").median(numeric_only=True).drop(columns="frame").round(3).to_string())
print("E2VID per 10 ms step: %.1f ms" % (1000 * t[t.method == "WP2_E2VID"].representation_s.median() / 101))
