#!/usr/bin/env bash
# The pilot of the wrong-context samples (D1, docs/深度条件训练方案.md): four probabilities, one process on
# each GPU of the 4-GPU pod, 1200 steps each and otherwise the pilot's fourth configuration (learning rate
# 1e-3, context drop 0.9), then G2 (train/eval_adapter.py) of each, then G3 (train/g3_runs.sh) of each on its
# GPU. On the pod:
#
#   bash bridge/pod_job.sh start d1wrong 'cd ~/Penelopeia && bash train/pilot_wrong.sh'
#   ONLY=3 bash bridge/pod_job.sh start d1wrong3 'cd ~/Penelopeia && ONLY=3 bash train/pilot_wrong.sh'   # one of them again
#   G2_ONLY=1 bash bridge/pod_job.sh start d1wrongg2 'cd ~/Penelopeia && G2_ONLY=1 bash train/pilot_wrong.sh'   # G2 and G3 again
#   bash bridge/pod_job.sh log d1wrong
#
# With probability P a sample's context is wrong and its condition is still the chunk's own labels
# (train_adapter.py --wrong-context): the whole rolling context is three other chunks of the rollout, at
# least DISTANCE chunks away. A recording is 22 chunks: at 12 chunks (the flag's default) only 9 of its 21
# chunks have such a block, so even at P = 1 fewer than half the samples would be wrong-context; 8 leaves
# all but the first four, so that is what this pilot uses. The share that comes out is the wrong_context
# column of ~/d1/runs/wrong<N>/samples_rank0.csv.
#
# Trains on the rollouts whose calibration held (the wall walked forward and looked back: with --tag
# _metric and --gate-score 0.6 all 33 of them), one process a GPU: no gradient checkpointing, 26 GB, 0.7
# samples a second (2026-12-12). $STEPS optimiser steps each. G2 then runs on the held-out wall rollouts
# (every sixth) and on stonehenge, the scene nothing was trained on, and G3 on the five sets of train/g3_runs.sh.
# The adapters end up in ~/d1/runs/wrong<N>/adapter.npy, the evaluations in ~/d1/eval/ (wrong<N>_*.json for
# G2, g3_wrong<N>_<set>.json for G3). $ONLY lists the configurations to run (1 to 4).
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
DISTANCE=${DISTANCE:-8}
P=(0.15 0.3 0.6 1.0)
TRAIN=("$R/wall_forward_s102" "$R/wall_lookback_s106" "$R/wall_lookback_s118")
UNSEEN=("$R/stonehenge_forward_s119" "$R/stonehenge_sweep_s120")
mkdir -p "$RUNS" "$EVAL"

if [ -n "${G2_ONLY:-}" ]; then
  echo "wrong-context pilot: G2 and G3 only, the adapters as they are in $RUNS  ($(date -u +%H:%M:%S))"
else
echo "wrong-context pilot: P=${P[*]} DISTANCE=$DISTANCE, $STEPS steps on ${#TRAIN[@]} recordings, configurations $ONLY  ($(date -u +%H:%M:%S))"
pids=()
for n in $ONLY; do
  i=$((n - 1))
  CUDA_VISIBLE_DEVICES=$i python train/train_adapter.py --data "${TRAIN[@]}" --depth gauge --depth-tag _metric \
    --gate-score 0.6 --holdout-every "$EVERY" --out "$RUNS/wrong$n" --steps "$STEPS" --lr 1e-3 \
    --context-drop 0.9 --wrong-context "${P[i]}" --wrong-distance "$DISTANCE" \
    --eval-every 400 --eval-samples 24 --save-every 400 --log-every 100 \
    --cache-rollouts 3 --per-rollout 6 --no-checkpoint --dump-weight "$RUNS/wrong$n/adapter.npy" \
    > "$RUNS/wrong$n.log" 2>&1 &
  pids+=($!)
done
codes=()
for pid in "${pids[@]}"; do wait "$pid" && codes+=(0) || codes+=($?); done
echo "WRONG training done, exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
for n in $ONLY; do grep -a "RESULT\|Traceback\|Error" "$RUNS/wrong$n.log" | tail -n 3 | sed "s/^/  wrong$n: /"; done

fi

echo "G2 on the held-out wall rollouts and on stonehenge  ($(date -u +%H:%M:%S))"
pids=()
for n in $ONLY; do
  i=$((n - 1))
  [ -f "$RUNS/wrong$n/adapter.npy" ] || continue
  ( CUDA_VISIBLE_DEVICES=$i python train/eval_adapter.py --recording "${TRAIN[@]}" --tag _metric --gate-score 0.6 \
      --holdout-every "$EVERY" --weight "$RUNS/wrong$n/adapter.npy" --samples 18 --chunks-per-rollout 2 \
      --cache-rollouts 2 --out "$EVAL/wrong${n}_heldout.json" > "$EVAL/wrong${n}_heldout.log" 2>&1
    CUDA_VISIBLE_DEVICES=$i python train/eval_adapter.py --recording "${UNSEEN[@]}" --tag _metric --gate-score 0.6 \
      --weight "$RUNS/wrong$n/adapter.npy" --samples 14 --chunks-per-rollout 1 --cache-rollouts 2 \
      --out "$EVAL/wrong${n}_stonehenge.json" > "$EVAL/wrong${n}_stonehenge.log" 2>&1 ) &
  pids+=($!)
done
codes=()
for pid in "${pids[@]}"; do wait "$pid" && codes+=(0) || codes+=($?); done
echo "WRONG G2 done, exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
for n in $ONLY; do for kind in heldout stonehenge; do
  grep -a "^G2 " "$EVAL/wrong${n}_$kind.log" 2>/dev/null | cut -c1-600 | sed "s|^|wrong$n $kind: |"
done; done

echo "G3 on the adapters, one GPU each  ($(date -u +%H:%M:%S))"
pids=()
for n in $ONLY; do
  i=$((n - 1))
  [ -f "$RUNS/wrong$n/adapter.npy" ] || continue
  ( GPU=$i WEIGHTS="$RUNS/wrong$n/adapter.npy" bash train/g3_runs.sh > "$EVAL/g3_wrong$n.log" 2>&1 ) &
  pids+=($!)
done
codes=()
for pid in "${pids[@]}"; do wait "$pid" && codes+=(0) || codes+=($?); done
echo "WRONG done, G3 exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
for n in $ONLY; do grep -a ": exit \|G3 on\|G3 done" "$EVAL/g3_wrong$n.log" 2>/dev/null | sed "s|^|wrong$n: |"; done
