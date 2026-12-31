#!/usr/bin/env bash
# Cross-sequence EI-Nexus: map of a light sequence, events of the dark/HDR sequence (same scene).
# Executes the notebook copy used for the EI-Nexus sweep (~/vamr_jobs/vamr_pipeline_sweep.ipynb, repo f968e77) with one
# extra last cell: the queries and events come from the dark sequence, the map, its NetVLAD database and the map
# images from the light one. wp3_candidates/wp3_localize are the notebook's own functions. Earlier WP3 results are
# reused unchanged (pilot), nothing in the repo or the finished runs is written. Scoring: cross_sequence_evaluate.py.
set -uo pipefail
source ~/miniforge3/bin/activate vamr-project
REPO=$HOME/vamr-mini-project; D=$HOME/vamr_data; OUT=$D/cross_light_dark_v1/wp3
NB=$HOME/vamr_jobs/vamr_pipeline_cross.ipynb
mkdir -p "$OUT"
python - "$HOME/vamr_jobs/vamr_pipeline_sweep.ipynb" "$NB" "$OUT" <<'EOF'
import json, sys
src, dst, out = sys.argv[1:]
nb = json.load(open(src))
cell = f'''# cross-sequence run (cross_sequence_einexus.sh)
import numpy as np, pandas as pd
from hloc import pairs_from_retrieval
_score = pairs_from_retrieval.pairs_from_score_matrix
pairs_from_retrieval.pairs_from_score_matrix = lambda s, inv, *a, **k: _score(s, np.zeros_like(inv), *a, **k)  # equal names = unrelated frames
CROSS = [("01_peanuts_light", "00_peanuts_dark"), ("02_rocket_earth_light", "03_rocket_earth_dark"),
         ("06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr")]
for light, dark in CROSS:
    inp = wp3_inputs(light)                      # light map, NetVLAD db, registered map images, light alignment
    qseq = load_sequence(dark)
    inp["seq"] = dict(qseq, images_dir=load_sequence(light)["images_dir"])   # events/timestamps dark, map images light
    inp["gt"] = EDSGroundTruth(qseq["ground_truth_path"])
    queries = wp3_queries({{"seq": qseq}}, "primary")
    for variant in ("t5ms", "t10ms", "t20ms", "t50ms", "t100ms"):
        out_dir = Path({out!r}) / f"{{light}}__{{dark}}" / variant
        if (out_dir / "DONE").is_file():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        cands = wp3_candidates(inp, queries, variant, out_dir)
        rows, lines = [], []
        for row in tqdm(list(queries.itertuples()), desc=f"{{dark}} in {{light}} {{variant}}"):
            pose, res = wp3_localize(inp, row, variant, cands.get(int(row.frame), []))
            rows.append({{"sequence": dark, "map_sequence": light, "frame": int(row.frame), "timestamp_us": int(row.timestamp_us),
                         "returned": pose is not None, **{{k: v for k, v in res.items() if np.isscalar(v)}}}})
            if pose is not None:
                q, t = pose.rotation.quat, pose.translation
                lines.append(f"{{row.query}} {{q[3]:.17g}} {{q[0]:.17g}} {{q[1]:.17g}} {{q[2]:.17g}} {{t[0]:.17g}} {{t[1]:.17g}} {{t[2]:.17g}}\\n")
        pd.DataFrame(rows).to_csv(out_dir / "per_query_results.csv", index=False)
        (out_dir / "localization_results.txt").write_text("".join(lines))
        (out_dir / "DONE").write_text("ok\\n")
        print(dark, "in", light, variant, sum(r["returned"] for r in rows), "poses", flush=True)
print("CROSS DONE")
'''
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell})
json.dump(nb, open(dst, "w"), indent=1)
print("ok")
EOF
cd "$REPO"
VAMR_DATASET_ROOT="$D" VAMR_RUN4_ROOT="$D/own_run4_00_15" VAMR_WP3_OUTPUT_ROOT="$D/wp3_einexus_00_15" VAMR_SEQUENCE=00_peanuts_dark \
VAMR_RUN_WP3=1 VAMR_RUN_WP3_FULL=0 VAMR_RUN_OWN_BUILD=0 PYTHONPATH="$REPO/hloc" \
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
    --output-dir "$OUT" --output vamr_pipeline_cross_executed.ipynb "$NB"
echo "nbconvert exit $?"
