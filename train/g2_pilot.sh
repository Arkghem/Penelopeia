#!/usr/bin/env bash
# G2 on the pilot's adapters with train/eval_adapter.py as it is now, a GPU each: the held-out wall
# rollouts (the trainer's split). Run it again when the evaluation changes: the rows are what the
# evaluation made of the pictures, they cannot be recomputed from a new definition. On the pod:
#
#   bash bridge/pod_job.sh start d1g2b 'cd ~/Penelopeia && bash train/g2_pilot.sh'
#   ONLY="4:2 4:4 1:2" GPUS=3 bash bridge/pod_job.sh start d1alpha 'cd ~/Penelopeia && ONLY="4:2 4:4 1:2" GPUS=3 bash train/g2_pilot.sh'
#
# ONLY is a list of pilot:alpha, alpha the condition's strength (eval_adapter.py --alpha, 1 as trained);
# default the four pilots as trained. With one GPU the evaluations run one after another.
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

R=~/d1/recordings
RUNS=${RUNS:-$HOME/d1/runs}
EVAL=${EVAL:-$HOME/d1/eval}
GPUS=${GPUS:-"0 1 2 3"}
ONLY=${ONLY:-"1:1 2:1 3:1 4:1"}
TRAIN=("$R/wall_forward_s102" "$R/wall_lookback_s106" "$R/wall_lookback_s118")
mkdir -p "$EVAL"
echo "G2 on the pilot's adapters: $ONLY on GPUs $GPUS  ($(date -u +%H:%M:%S))"

one() {
  local n=$1 alpha=$2 gpu=$3 name
  name="pilot${n}_$( [ "$alpha" = 1 ] && echo heldout || echo "a${alpha}_heldout" )"
  CUDA_VISIBLE_DEVICES=$gpu python train/eval_adapter.py --recording "${TRAIN[@]}" --tag _metric --gate-score 0.6 \
      --holdout-every 6 --weight "$RUNS/pilot$n/adapter.npy" --alpha "$alpha" --samples 18 --chunks-per-rollout 2 \
      --cache-rollouts 2 --out "$EVAL/$name.json" > "$EVAL/$name.log" 2>&1
  echo "  pilot$n alpha $alpha: exit $?  ($(date -u +%H:%M:%S))"
}

gpus=($GPUS)
pids=()
i=0
for spec in $ONLY; do
  gpu=${gpus[$((i % ${#gpus[@]}))]}
  one "${spec%%:*}" "${spec##*:}" "$gpu" &
  pids+=($!)
  i=$((i + 1))
  if [ ${#gpus[@]} -eq 1 ]; then wait "$pids"; pids=(); fi      # one GPU: one after another
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "G2 done  ($(date -u +%H:%M:%S))"
for spec in $ONLY; do
  n=${spec%%:*}; alpha=${spec##*:}
  name="pilot${n}_$( [ "$alpha" = 1 ] && echo heldout || echo "a${alpha}_heldout" )"
  grep -a "^G2 " "$EVAL/$name.log" | cut -c1-2400 | sed "s|^|pilot$n alpha $alpha: |"
done
