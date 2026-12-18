#!/usr/bin/env bash
# EI-Nexus window sweep on 00-15: trailing [t-L, t) with L = 5, 10, 20, 50, 100 ms (+ c10 as the WP2 link).
# Runs a copy of notebook/vamr_pipeline.ipynb (repo untouched) with WP3_VARIANTS extended; finished
# c10ms/t20ms runs of einexus_00_15.sh are reused (same config). Waits for einexus_00_15.sh first.
# Start: setsid nohup bash ~/vamr_jobs/einexus_sweep.sh >> ~/vamr_jobs/einexus_sweep.log 2>&1 < /dev/null &
set -uo pipefail
source ~/miniforge3/bin/activate vamr-project
REPO=$HOME/vamr-mini-project
D=$HOME/vamr_data
ROOT=$D/own_run4_00_15
OUT=$D/wp3_einexus_00_15
NB=$HOME/vamr_jobs/vamr_pipeline_sweep.ipynb
say() { echo "[$(date '+%F %T')] $*"; }

say "waiting for einexus_00_15.sh"
while pgrep -f "bash .*einexus_00_15.sh" >/dev/null; do sleep 60; done
tail -c 3000 ~/vamr_jobs/einexus_00_15.log | grep -aq "ALL DONE" || { say "main job did not finish; abort"; exit 1; }

say "patched notebook copy -> $NB"
python - "$REPO/notebook/vamr_pipeline.ipynb" "$NB" "$REPO" <<'EOF'
import json, sys
src, dst, repo = sys.argv[1:]
nb = json.load(open(src))
old = '''WP3_VARIANTS = {                      # tag -> (window kind, length in us) around the query timestamp t
    "c10ms": ("centred", 10_000),     # [t - 5 ms, t + 5 ms): identical to the WP2 window
    "t20ms": ("trailing", 20_000),    # [t - 20 ms, t): EI-Nexus convention
}'''
new = '''WP3_VARIANTS = {                      # window sweep (einexus_sweep.sh); c10ms/t20ms as in the main run
    "c10ms": ("centred", 10_000),
    "t5ms": ("trailing", 5_000),
    "t10ms": ("trailing", 10_000),
    "t20ms": ("trailing", 20_000),
    "t50ms": ("trailing", 50_000),
    "t100ms": ("trailing", 100_000),
}'''
hits = 0
for c in nb["cells"]:
    s = "".join(c["source"])
    if old in s:
        c["source"] = s.replace(old, new); hits += 1
assert hits == 1, f"WP3_VARIANTS block found {hits}x"
cd = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
      "source": f"import os; os.chdir({repo!r})   # notebook copy lives outside the repo"}
nb["cells"].insert(0, cd)
json.dump(nb, open(dst, "w"), indent=1)
print("ok")
EOF
[ -f "$NB" ] || exit 1

say "sweep: executing $NB"
cd "$REPO"
VAMR_DATASET_ROOT="$D" VAMR_RUN4_ROOT="$ROOT" VAMR_WP3_OUTPUT_ROOT="$OUT" VAMR_SEQUENCE=00_peanuts_dark \
VAMR_RUN_WP3=1 VAMR_RUN_WP3_FULL=1 VAMR_RUN_OWN_BUILD=0 PYTHONPATH="$REPO/hloc" \
jupyter nbconvert --to notebook --execute --allow-errors \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
    --output-dir "$OUT" --output vamr_pipeline_sweep_executed.ipynb "$NB"
say "nbconvert exit $?"
python - "$OUT/vamr_pipeline_sweep_executed.ipynb" <<'EOF'
import json, sys
nb = json.load(open(sys.argv[1]))
errs = [(i, o.get("ename"), o.get("evalue", "")[:200]) for i, c in enumerate(nb["cells"])
        for o in c.get("outputs", []) if o.get("output_type") == "error"]
print("cells with errors:", errs or "none")
EOF
for s in "$OUT"/primary/*/; do echo "$(basename "$s"): $(ls "$s" | tr '\n' ' ')"; done

say "repack"
cp "$NB" "$OUT/"
tar czf "$D/share/einexus_results_00_15.tar.gz" -C "$D" "$(basename "$OUT")"
ls -la "$D/share"
say "SWEEP DONE"
