#!/usr/bin/env bash
# Timing pass on an otherwise idle GPU (RTX 3070), 01_peanuts_light, 22 queries, each method at its best window.
#  WP1/WP2: wp2_sweep_harmonized.py (per-stage times recorded by Fabio's sweep code; networks and map kept in memory)
#  EI-Nexus: the notebook copy used for the EI-Nexus runs plus one timing cell around its own functions
#            (count image + NetVLAD retrieval, voxel grid, EI-Nexus matching, lifting, PnP), CUDA-synchronised.
# Start after the cross-sequence run:  setsid nohup bash ~/vamr_jobs/timing_run.sh >> ~/vamr_jobs/timing.log 2>&1 < /dev/null &
set -uo pipefail
source ~/miniforge3/bin/activate vamr-project
REPO=$HOME/vamr-mini-project; D=$HOME/vamr_data; OUT=$D/timing_01_v1
while pgrep -f "cross_sequence_run.sh" >/dev/null; do sleep 30; done
mkdir -p "$OUT"; cd ~/vamr_jobs
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/gpu.csv"; lscpu | grep "Model name" >> "$OUT/gpu.csv"
echo "[$(date '+%F %T')] WP1/WP2"
python -u wp2_sweep_harmonized.py --seqs 01_peanuts_light --out "$OUT/wp2" --durations 5 10 20
echo "[$(date '+%F %T')] EI-Nexus"
NB=$HOME/vamr_jobs/vamr_pipeline_timing.ipynb
python - "$HOME/vamr_jobs/vamr_pipeline_sweep.ipynb" "$NB" "$OUT/einexus" <<'EOF'
import json, sys
src, dst, out = sys.argv[1:]
nb = json.load(open(src))
cell = f'''# timing pass (timing_run.sh)
import time, numpy as np, pandas as pd, torch
OUTT = Path({out!r}); OUTT.mkdir(parents=True, exist_ok=True)
T = {{}}
def timed(name, fn):
    def w(*a, **k):
        torch.cuda.synchronize(); t0 = time.perf_counter(); r = fn(*a, **k); torch.cuda.synchronize()
        T[name] = T.get(name, 0.0) + time.perf_counter() - t0; return r
    return w
ei_inputs, ei_match, to_3d = timed("voxel_grid", ei_inputs), timed("einexus_matching", ei_match), timed("lifting", to_3d)
pycolmap.estimate_and_refine_absolute_pose = timed("pnp", pycolmap.estimate_and_refine_absolute_pose)
inp = wp3_inputs("01_peanuts_light"); queries = wp3_queries(inp, "primary")
for rep in range(2):                                  # first pass warms up CUDA; the second is reported
    torch.cuda.synchronize(); t0 = time.perf_counter()
    cands = wp3_candidates(inp, queries, "t20ms", OUTT / f"retrieval_{{rep}}")
    torch.cuda.synchronize(); t_ret = (time.perf_counter() - t0) / len(queries)
    rows = []
    for row in queries.itertuples():
        T.clear(); t0 = time.perf_counter()
        pose, res = wp3_localize(inp, row, "t20ms", cands.get(int(row.frame), []))
        torch.cuda.synchronize()
        rows.append({{"frame": int(row.frame), "retrieval_s": t_ret, **{{k + "_s": v for k, v in T.items()}},
                     "localize_total_s": time.perf_counter() - t0, "returned": pose is not None}})
pd.DataFrame(rows).to_csv(OUTT / "einexus_timing_t20.csv", index=False)
print(pd.DataFrame(rows).median(numeric_only=True)); print("TIMING DONE")
'''
nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell})
json.dump(nb, open(dst, "w"), indent=1)
EOF
cd "$REPO"
VAMR_DATASET_ROOT="$D" VAMR_RUN4_ROOT="$D/own_run4_00_15" VAMR_WP3_OUTPUT_ROOT="$D/wp3_einexus_00_15" VAMR_SEQUENCE=00_peanuts_dark \
VAMR_RUN_WP3=1 VAMR_RUN_WP3_FULL=0 VAMR_RUN_OWN_BUILD=0 PYTHONPATH="$REPO/hloc" \
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
    --output-dir "$OUT" --output vamr_pipeline_timing_executed.ipynb "$NB"
echo "[$(date '+%F %T')] TIMING ALL DONE (nbconvert exit $?)"
