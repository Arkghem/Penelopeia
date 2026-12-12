#!/usr/bin/env bash
# The hyper-parameter pilot of the depth adapter (D1): four configurations, one process on each GPU of the
# 4-GPU pod, then G2 (train/eval_adapter.py) of each on the held-out rollouts and on the unseen scene. On
# the pod:
#
#   bash bridge/pod_job.sh start d1pilot 'cd ~/Penelopeia && bash train/pilot.sh'
#   ONLY=4 bash bridge/pod_job.sh start d1pilot4 'cd ~/Penelopeia && ONLY=4 bash train/pilot.sh'   # one of them again
#   bash bridge/pod_job.sh start d1g2 'cd ~/Penelopeia && G2_ONLY=1 bash train/pilot.sh'            # G2 again, on the adapters there are
#   bash bridge/pod_job.sh log d1pilot
#
# Trains on the rollouts whose calibration held (the wall walked forward and looked back: with --tag
# _metric and --gate-score 0.6 all 33 of them are left, data/metrics/2026-12-12_D1_g0), one process a GPU:
# no gradient checkpointing, 26 GB, 0.7 samples a second (2026-12-12). $STEPS optimiser steps each. G2 then
# runs on the held-out wall rollouts (every sixth) and on stonehenge, the scene nothing was trained on.
# The adapters end up in ~/d1/runs/pilot<N>/adapter.npy, the evaluations in ~/d1/eval/. $ONLY lists the
# configurations to run (1 to 4), for after an interruption.
#
# PYTORCH_CUDA_ALLOC_CONF: the first run's fourth process ran out of memory right after its evaluation at
# step 400 (28.7 GB allocated, 2.0 GB reserved and unused: the held-out rollouts stayed cached beside the
# training cache, and the blocks were fragmented). train_adapter.py releases them now; expandable segments
# keep what is reserved usable.
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

R=~/d1/recordings
RUNS=${RUNS:-$HOME/d1/runs}
EVAL=${EVAL:-$HOME/d1/eval}
STEPS=${STEPS:-1200}
EVERY=${EVERY:-6}
ONLY=${ONLY:-"1 2 3 4"}
TRAIN=("$R/wall_forward_s102" "$R/wall_lookback_s106" "$R/wall_lookback_s118")
UNSEEN=("$R/stonehenge_forward_s119" "$R/stonehenge_sweep_s120")
LR=(1e-3 3e-4 3e-3 1e-3)
DROP=(0.6 0.6 0.6 0.9)
mkdir -p "$RUNS" "$EVAL"

if [ -n "${G2_ONLY:-}" ]; then
  echo "pilot: G2 only, the adapters as they are in $RUNS  ($(date -u +%H:%M:%S))"
else
echo "pilot: $STEPS steps on ${#TRAIN[@]} recordings, configurations $ONLY  ($(date -u +%H:%M:%S))"
pids=()
for n in $ONLY; do
  i=$((n - 1))
  CUDA_VISIBLE_DEVICES=$i python train/train_adapter.py --data "${TRAIN[@]}" --depth gauge --depth-tag _metric \
    --gate-score 0.6 --holdout-every "$EVERY" --out "$RUNS/pilot$n" --steps "$STEPS" --lr "${LR[i]}" \
    --context-drop "${DROP[i]}" --eval-every 400 --eval-samples 24 --save-every 400 --log-every 100 \
    --cache-rollouts 3 --per-rollout 6 --no-checkpoint --dump-weight "$RUNS/pilot$n/adapter.npy" \
    > "$RUNS/pilot$n.log" 2>&1 &
  pids+=($!)
done
codes=()
for pid in "${pids[@]}"; do wait "$pid" && codes+=(0) || codes+=($?); done
echo "pilot training done, exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
for n in $ONLY; do grep -a "RESULT\|Traceback\|Error" "$RUNS/pilot$n.log" | tail -n 3 | sed "s/^/  pilot$n: /"; done

fi

echo "G2 on the held-out wall rollouts and on stonehenge  ($(date -u +%H:%M:%S))"
pids=()
for n in $ONLY; do
  i=$((n - 1))
  [ -f "$RUNS/pilot$n/adapter.npy" ] || continue
  ( CUDA_VISIBLE_DEVICES=$i python train/eval_adapter.py --recording "${TRAIN[@]}" --tag _metric --gate-score 0.6 \
      --holdout-every "$EVERY" --weight "$RUNS/pilot$n/adapter.npy" --samples 18 --chunks-per-rollout 2 \
      --cache-rollouts 2 --out "$EVAL/pilot${n}_heldout.json" > "$EVAL/pilot${n}_heldout.log" 2>&1
    CUDA_VISIBLE_DEVICES=$i python train/eval_adapter.py --recording "${UNSEEN[@]}" --tag _metric --gate-score 0.6 \
      --weight "$RUNS/pilot$n/adapter.npy" --samples 14 --chunks-per-rollout 1 --cache-rollouts 2 \
      --out "$EVAL/pilot${n}_stonehenge.json" > "$EVAL/pilot${n}_stonehenge.log" 2>&1 ) &
  pids+=($!)
done
codes=()
for pid in "${pids[@]}"; do wait "$pid" && codes+=(0) || codes+=($?); done
echo "PILOT done, G2 exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
for n in $ONLY; do for kind in heldout stonehenge; do
  grep -a "^G2 " "$EVAL/pilot${n}_$kind.log" 2>/dev/null | cut -c1-600 | sed "s|^|pilot$n $kind: |"
done; done
