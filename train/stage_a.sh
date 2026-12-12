#!/usr/bin/env bash
# Stage A of the depth adapter (D1): the real training run. One process a GPU under torchrun, each with its
# own copy of the frozen model; every step each adds one sample and the adapter's gradients are averaged
# (train_adapter.py: 98 KB over NCCL). $STEPS optimiser steps, so $STEPS x (number of GPUs) samples. The
# adapters are saved every --save-every steps in $OUT (adapter_<step>.npz); G2 on any of them:
#
#   bash bridge/pod_job.sh start d1stageA 'cd ~/Penelopeia && bash train/stage_a.sh'
#   CUDA_VISIBLE_DEVICES=3 python train/eval_adapter.py --recording ~/d1/recordings/wall_forward_s102 ... \
#       --tag _metric --gate-score 0.6 --holdout-every 6 --weight ~/d1/runs/stageA/adapter_004800.npz ...
#
# Three GPUs by default, so that the fourth stays free for G2 on the checkpoints and for the bridge work
# while this runs (GPUS=0,1,2,3 for all four: 25 per cent more samples in the same time). Trains on the
# same rollouts as the pilot (train/pilot.sh: the wall walked forward and looked back, the rollouts whose
# calibration held). One process a GPU: 0.77 samples a second, 26 GB (2026-12-12), so 9600 steps are about
# 3.5 hours whatever the number of GPUs: 28,800 samples on three, 38,400 on four. Held out, every sixth
# rollout: the same six as the pilot's. LR and DROP are the pilot's winners; PYTORCH_CUDA_ALLOC_CONF as in
# train/pilot.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

R=~/d1/recordings
OUT=${OUT:-$HOME/d1/runs/stageA}
GPUS=${GPUS:-0,1,2}
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
STEPS=${STEPS:-9600}
LR=${LR:-1e-3}
DROP=${DROP:-0.6}
EVERY=${EVERY:-800}
TRAIN=("$R/wall_forward_s102" "$R/wall_lookback_s106" "$R/wall_lookback_s118")
if [ ${#EXTRA_TRAIN[@]} -gt 0 ]; then TRAIN+=("${EXTRA_TRAIN[@]}"); fi

echo "stage A: $STEPS steps x $NPROC processes on GPUs $GPUS, lr $LR, context drop $DROP, data ${TRAIN[*]}  ($(date -u +%H:%M:%S))"
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node="$NPROC" --master_port=29512 train/train_adapter.py \
  --data "${TRAIN[@]}" --depth gauge --depth-tag _metric --gate-score 0.6 --holdout-every 6 \
  --out "$OUT" --steps "$STEPS" --lr "$LR" --context-drop "$DROP" \
  --eval-every "$EVERY" --eval-samples 24 --save-every "$EVERY" --log-every 100 \
  --cache-rollouts 3 --per-rollout 6 --no-checkpoint "$@"
code=$?
echo "STAGE A done, exit code $code  ($(date -u +%H:%M:%S))"
ls "$OUT"/adapter_*.npz 2>/dev/null | sed 's/^/  /'
exit $code
