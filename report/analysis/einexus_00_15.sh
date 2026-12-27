#!/usr/bin/env bash
# EI-Nexus (WP3) on all EDS sequences 00-15, on our own run4-identical maps.
#   1. build 09-15 with run_own_half.sh (Fabio's run4 procedure; 00-08 already in own_run4)
#   2. combined map root own_run4_00_15 (hard links, no extra disk)
#   3. WP3 notebook headless on 00-15 -> wp3_einexus_00_15
#   4. pack results + maps into share/
# Start: setsid nohup bash ~/vamr_jobs/einexus_00_15.sh >> ~/vamr_jobs/einexus_00_15.log 2>&1 < /dev/null &
set -uo pipefail
source ~/miniforge3/bin/activate vamr-project
cd ~/vamr-mini-project
D=$HOME/vamr_data
NEW="09_ziggy_flying_pieces 10_office 11_all_characters 12_floor_eight_loop 13_airplane 14_ziggy_in_the_arena 15_apartment_day"
ROOT=$D/own_run4_00_15
OUT=$D/wp3_einexus_00_15
SHARE=$D/share
say() { echo "[$(date '+%F %T')] $*"; }

# A run is finished when its finalize stage completed. Resumable: every attempt builds only the
# sequences not yet finished anywhere, into a fresh suite root (run_own_half.sh refuses existing ones).
finished() { for r in "$D"/own_run4/runs/$1 "$D"/own_run4_09_15*/runs/$1; do
    [ -f "$r/hybrid_auto_v1/stage_state/finalize.json" ] && { echo "$r"; return 0; }; done; return 1; }

say "1/4 build 09-15"
TODO=""
for s in $NEW; do finished "$s" >/dev/null || TODO="$TODO $s"; done
if [ -n "$TODO" ]; then
    n=1; while [ -e "$D/own_run4_09_15_part$n" ]; do n=$((n+1)); done
    SUITE="$D/own_run4_09_15"; [ -e "$SUITE" ] && SUITE="$D/own_run4_09_15_part$n"
    say "building:$TODO -> $SUITE"
    ONLY="${TODO# }" SUITE_ROOT="$SUITE" bash run_own_half.sh || say "build exited $? (continuing with what finished)"
else
    say "09-15 all built"
fi

say "2/4 combined map root $ROOT"
mkdir -p "$ROOT/runs"
for s in $(ls "$D/sequences"); do
    r=$(finished "$s") || { say "$s: no finished build, not in $ROOT"; continue; }
    [ -d "$ROOT/runs/$s" ] || cp -al "$r" "$ROOT/runs/"
done
ls "$ROOT/runs"

say "3/4 WP3 notebook on 00-15"
mkdir -p "$OUT"
VAMR_DATASET_ROOT="$D" VAMR_RUN4_ROOT="$ROOT" VAMR_WP3_OUTPUT_ROOT="$OUT" VAMR_SEQUENCE=00_peanuts_dark \
VAMR_RUN_WP3=1 VAMR_RUN_WP3_FULL=1 VAMR_RUN_OWN_BUILD=0 PYTHONPATH=hloc \
jupyter nbconvert --to notebook --execute --allow-errors \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
    --output-dir "$OUT" --output vamr_pipeline_executed.ipynb notebook/vamr_pipeline.ipynb
say "nbconvert exit $?"
python - "$OUT/vamr_pipeline_executed.ipynb" <<'EOF'
import json, sys
nb = json.load(open(sys.argv[1]))
errs = [(i, o.get("ename"), o.get("evalue", "")[:200]) for i, c in enumerate(nb["cells"])
        for o in c.get("outputs", []) if o.get("output_type") == "error"]
print("cells with errors:", errs or "none")
EOF
ls "$OUT"/primary

say "4/4 pack"
mkdir -p "$SHARE"
python scripts/analysis/export_run4_wp3_inputs.py --run-root "$ROOT" --output "$SHARE/own_maps_00_15.tar.gz"
tar czf "$SHARE/einexus_results_00_15.tar.gz" -C "$D" "$(basename "$OUT")"
ls -la "$SHARE"
say "ALL DONE"
