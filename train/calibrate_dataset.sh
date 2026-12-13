#!/usr/bin/env bash
# G0 on the D1 dataset (docs/深度条件训练方案.md): the flow calibration of train/flow_units.py on every
# recording, with the metric labels on one GPU and the relative labels on another. On the pod:
#
#   bash bridge/pod_job.sh start d1g0 'cd ~/Penelopeia && bash train/calibrate_dataset.sh'
#   bash bridge/pod_job.sh log d1g0
#
# Writes gauge_flow_metric.json and gauge_flow.json into every recording and two logs, g0_metric.log and
# g0_relative.log, next to them. Measured 2026-12-12: about 2.7 s a rollout, 220 rollouts. METRIC_GPU
# and RELATIVE_GPU are the two GPUs (3 3 for both on the one that is free); PATTERN picks the recordings:
#
#   METRIC_GPU=3 RELATIVE_GPU=3 PATTERN='stonehenge_*back_*' bash train/calibrate_dataset.sh
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate

REC=${REC:-$HOME/d1/recordings}
METRIC_GPU=${METRIC_GPU:-0}
RELATIVE_GPU=${RELATIVE_GPU:-1}
CUDA_VISIBLE_DEVICES=$METRIC_GPU python train/flow_units.py --tag _metric --recording "$REC/${PATTERN:-*}" > "$REC/g0_metric.log" 2>&1 &
CUDA_VISIBLE_DEVICES=$RELATIVE_GPU python train/flow_units.py --recording "$REC/${PATTERN:-*}" > "$REC/g0_relative.log" 2>&1 &
codes=()
for pid in $(jobs -p); do wait "$pid" && codes+=(0) || codes+=($?); done
echo "G0 done, exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
for log in g0_metric g0_relative; do
  echo "== $log: $(grep -ac "pass the gate" "$REC/$log.log") recordings, $(grep -a "pass the gate" "$REC/$log.log" | awk '{s += $2; t += $4} END {print s " of " t " rollouts pass"}')"
done
