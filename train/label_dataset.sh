#!/usr/bin/env bash
# Pseudo-depth labels for the D1 dataset (train/pseudo_depth.py): both estimators, every recording,
# four recordings at a time, one GPU each. On the pod:
#
#   bash bridge/pod_job.sh start d1depth 'cd ~/Penelopeia && bash train/label_dataset.sh'
#
# A chunk that already has its file is skipped (pseudo_depth.py does that), so the script can be
# restarted. Measured 2026-12-12: about 6 chunks a second per GPU for either estimator, so the 4,736
# chunks of 20 recordings take about four minutes per estimator on four GPUs. DEVICES lists the GPUs
# (DEVICES=3 while a training has the others).
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate

OUT=${OUT:-$HOME/d1/recordings}
read -r -a devices <<< "${DEVICES:-0 1 2 3}"
GPUS=${#devices[@]}
MODELS=(
  "depth-anything/Depth-Anything-V2-Small-hf|disparity|"
  "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf|meters|_metric"
)

shopt -s nullglob
recs=("$OUT"/*/)
(( ${#recs[@]} )) || { echo "no recording in $OUT"; exit 1; }
for spec in "${MODELS[@]}"; do
  IFS='|' read -r model units tag <<< "$spec"
  echo "label with $model (units $units, tag '$tag'): ${#recs[@]} recordings  ($(date -u +%H:%M:%S))"
  pids=()
  for ((g = 0; g < GPUS; g++)); do
    group=()
    for ((i = g; i < ${#recs[@]}; i += GPUS)); do group+=("${recs[i]}"); done
    (( ${#group[@]} )) || continue
    CUDA_VISIBLE_DEVICES=${devices[$g]} python train/pseudo_depth.py --model "$model" --units "$units" --tag "$tag" \
      --recording "${group[@]}" 2>&1 | grep -a "DEPTH\|Error\|Traceback" &
    pids+=($!)
  done
  codes=()
  for pid in "${pids[@]}"; do wait "$pid" && codes+=(0) || codes+=($?); done
  echo "  exit codes: ${codes[*]}  ($(date -u +%H:%M:%S))"
done
echo "LABELS done"
