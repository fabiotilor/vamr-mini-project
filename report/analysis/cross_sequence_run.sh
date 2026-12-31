#!/usr/bin/env bash
# Both cross-sequence runs one after the other on the GPU machine. Start:
#   setsid nohup bash ~/vamr_jobs/cross_sequence_run.sh >> ~/vamr_jobs/cross_sequence.log 2>&1 < /dev/null &
source ~/miniforge3/bin/activate vamr-project
cd ~/vamr_jobs
echo "[$(date '+%F %T')] WP1/WP2"; python -u cross_sequence_wp2.py
echo "[$(date '+%F %T')] EI-Nexus"; bash cross_sequence_einexus.sh
echo "[$(date '+%F %T')] CROSS ALL DONE"
