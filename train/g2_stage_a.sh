#!/usr/bin/env bash
# G2 on stage A's checkpoints (train/stage_a.sh -> train/eval_adapter.py), one after another on one GPU:
# the held-out wall rollouts (the trainer's split) and the scene nothing was trained on. The learning
# curve. On the pod:
#
#   bash bridge/pod_job.sh start d1curve 'cd ~/Penelopeia && bash train/g2_stage_a.sh'
#
# STEPS lists the checkpoints (default: every 800 up to 3200, then every 1600). WAIT=1, the default,
# waits for a checkpoint that is not there yet, so this can run beside the training; SKIP=1, the default,
# leaves the evaluations that are already there, so it can be started again. FRAMES=1 keeps the decoded
# frames and the depth maps of every sample (eval_adapter.py --save-frames: about 40 MB an evaluation).
# RUNS points the same way as stage_a.sh's OUT. Outputs ~/d1/eval/stageA_<step>_<scene>.json.
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

R=~/d1/recordings
RUNS=${RUNS:-$HOME/d1/runs/stageA}
EVAL=${EVAL:-$HOME/d1/eval}
GPU=${GPU:-3}
WAIT=${WAIT:-1}
SKIP=${SKIP:-1}
FRAMES=${FRAMES:-0}
STEPS=${STEPS:-"800 1600 2400 3200 4800 6400 8000 9600"}
WALL=("$R/wall_forward_s102" "$R/wall_lookback_s106" "$R/wall_lookback_s118")
STONE=("$R/stonehenge_forward_s119" "$R/stonehenge_sweep_s120")
mkdir -p "$EVAL"
echo "G2 on stage A's checkpoints $STEPS on GPU $GPU  ($(date -u +%H:%M:%S))"

one() {                                         # step scene
  local step=$1 scene=$2
  local name="stageA_$(printf '%05d' "$step")_$scene"
  local weight="$RUNS/adapter_$(printf '%06d' "$step").npz"
  if [ "$SKIP" = 1 ] && [ -s "$EVAL/$name.json" ]; then echo "  $name: already there"; return 0; fi
  if [ "$WAIT" = 1 ]; then
    until [ -s "$weight" ]; do
      if ! pgrep -f "train/train_adapter.py" > /dev/null; then
        echo "  $name: the training is over and there is no $weight"; return 1
      fi
      sleep 30
    done
    sleep 20                                            # np.savez writes in place: let it finish
  elif [ ! -s "$weight" ]; then echo "  $name: no $weight"; return 1; fi
  local split=(--holdout-every 6) samples=18 recs=("${WALL[@]}")
  if [ "$scene" = stonehenge ]; then split=(--holdout-every 1); samples=28; recs=("${STONE[@]}"); fi
  local frames=()
  [ "$FRAMES" = 1 ] && frames=(--save-frames "$EVAL/frames/$name")
  CUDA_VISIBLE_DEVICES=$GPU python train/eval_adapter.py --recording "${recs[@]}" --tag _metric --gate-score 0.6 \
      "${split[@]}" --weight "$weight" --samples "$samples" --chunks-per-rollout 2 --cache-rollouts 2 \
      "${frames[@]}" --out "$EVAL/$name.json" > "$EVAL/$name.log" 2>&1
  echo "  $name: exit $?  ($(date -u +%H:%M:%S))"
}

for step in $STEPS; do
  one "$step" wall
  one "$step" stonehenge
done
echo "G2 on stage A done  ($(date -u +%H:%M:%S))"
for step in $STEPS; do
  for scene in wall stonehenge; do
    grep -a "^G2 " "$EVAL/stageA_$(printf '%05d' "$step")_$scene.log" 2>/dev/null | cut -c1-2400 | sed "s|^|$step $scene: |"
  done
done
