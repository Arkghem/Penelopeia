#!/usr/bin/env bash
# The camera entry's pilot (D1-d, docs/sessions/D1-d-相机入口.md): four configurations, one process on each
# GPU of the 4-GPU pod, 1200 steps each, then G2 (train/eval_adapter.py --entry cam) of each on the
# held-out wall rollouts and on stonehenge, at the strengths $ALPHAS, with the frames kept. G3 is not in
# here: it runs for the configurations that pass G2's first two criteria (train/g3_runs.sh, ENTRY=cam).
# On the pod:
#
#   bash bridge/pod_job.sh start d1cam 'cd ~/Penelopeia && bash train/pilot_cam.sh'
#   ONLY="1 3" bash bridge/pod_job.sh start d1cam13 'cd ~/Penelopeia && ONLY="1 3" bash train/pilot_cam.sh'
#   G2_ONLY=1 ALPHAS="2 4" bash bridge/pod_job.sh start d1camg24 'cd ~/Penelopeia && G2_ONLY=1 ALPHAS="2 4" bash train/pilot_cam.sh'
#   bash bridge/pod_job.sh log d1cam
#
#   cam1  learning rate 1e-3, context drop 0.9: the pilot's fourth configuration (D1) with the other entry
#   cam2  learning rate 1e-2, the rest as cam1
#   cam3  as cam1 with wrong-context samples at P = 1.0, DISTANCE chunks away (D1-c's fourth configuration)
#   cam4  as cam1, seed 1
#
# Trains on the rollouts whose calibration held (the wall walked forward and looked back: with --tag
# _metric and --gate-score 0.6 all 33 of them), one process a GPU: no gradient checkpointing, 26 GB, 0.7
# samples a second (2026-12-12, the patch entry). $STEPS optimiser steps each. G2 keeps the frames (about
# 1 MB a sample: six pictures, their depth maps and targets) under $EVAL/frames/<name>/, where <name> is
# the evaluation's file name: cam<N> when the strength is 1, cam<N>_a<alpha> otherwise, then _heldout
# (the wall, every sixth rollout: the trainer's split) or _stonehenge (the scene nothing was trained on).
# The adapters end up in ~/d1/runs/cam<N>/adapter.npy, the evaluations in ~/d1/eval/. $ONLY lists the
# configurations to run (1 to 4), for after an interruption.
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate
PY=${PY:-python}                  # PY="echo python": print what would run, run nothing (a dry run, anywhere)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

R=~/d1/recordings
RUNS=${RUNS:-$HOME/d1/runs}
EVAL=${EVAL:-$HOME/d1/eval}
STEPS=${STEPS:-1200}
EVERY=${EVERY:-6}
ONLY=${ONLY:-"1 2 3 4"}
DISTANCE=${DISTANCE:-8}
ALPHAS=${ALPHAS:-"1 2 4"}
LR=(1e-3 1e-2 1e-3 1e-3)
P=(0 0 1.0 0)
SEED=(0 0 0 1)
TRAIN=("$R/wall_forward_s102" "$R/wall_lookback_s106" "$R/wall_lookback_s118")
UNSEEN=("$R/stonehenge_forward_s119" "$R/stonehenge_sweep_s120")
mkdir -p "$RUNS" "$EVAL"

name_of() {   # $1 configuration, $2 strength, $3 heldout | stonehenge
  local suffix=""
  [ "$2" != 1 ] && suffix="_a$2"
  echo "cam$1${suffix}_$3"            # ${suffix}: "suffix_" would be read as a variable of that name (2026-12-13, set -u: empty names, every run written over the others)
}

if [ -n "${G2_ONLY:-}" ]; then
  echo "camera pilot: G2 only, the adapters as they are in $RUNS  ($(date -u +%H:%M:%S))"
else
echo "camera pilot: entry=cam LR=${LR[*]} P=${P[*]} SEED=${SEED[*]} DISTANCE=$DISTANCE, $STEPS steps on ${#TRAIN[@]} recordings, configurations $ONLY  ($(date -u +%H:%M:%S))"
pids=()
for n in $ONLY; do
  i=$((n - 1))
  CUDA_VISIBLE_DEVICES=$i $PY train/train_adapter.py --data "${TRAIN[@]}" --depth gauge --depth-tag _metric \
    --gate-score 0.6 --holdout-every "$EVERY" --out "$RUNS/cam$n" --steps "$STEPS" --entry cam --lr "${LR[i]}" \
    --context-drop 0.9 --wrong-context "${P[i]}" --wrong-distance "$DISTANCE" --seed "${SEED[i]}" \
    --eval-every 400 --eval-samples 24 --save-every 400 --log-every 100 \
    --cache-rollouts 3 --per-rollout 6 --no-checkpoint --dump-weight "$RUNS/cam$n/adapter.npy" \
    > "$RUNS/cam$n.log" 2>&1 &
  pids+=($!)
done
codes=()
for pid in "${pids[@]}"; do wait "$pid" && codes+=(0) || codes+=($?); done
echo "CAM training done, exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
for n in $ONLY; do grep -a "RESULT\|Traceback\|Error" "$RUNS/cam$n.log" | tail -n 3 | sed "s/^/  cam$n: /"; done

fi

echo "G2 with frames on the held-out wall rollouts and on stonehenge, strengths $ALPHAS  ($(date -u +%H:%M:%S))"
pids=()
for n in $ONLY; do
  i=$((n - 1))
  [ -f "$RUNS/cam$n/adapter.npy" ] || continue
  (
    for alpha in $ALPHAS; do
      w=$(name_of "$n" "$alpha" heldout)
      s=$(name_of "$n" "$alpha" stonehenge)
      [ -n "$w" ] && [ -n "$s" ] || { echo "  cam$n strength $alpha: no name, not run" >&2; exit 1; }
      CUDA_VISIBLE_DEVICES=$i $PY train/eval_adapter.py --recording "${TRAIN[@]}" --tag _metric --gate-score 0.6 \
          --holdout-every "$EVERY" --weight "$RUNS/cam$n/adapter.npy" --entry cam --alpha "$alpha" --samples 18 \
          --chunks-per-rollout 2 --cache-rollouts 2 --save-frames "$EVAL/frames/$w" \
          --out "$EVAL/$w.json" > "$EVAL/$w.log" 2>&1
      echo "  $w: exit $?  ($(date -u +%H:%M:%S))"
      CUDA_VISIBLE_DEVICES=$i $PY train/eval_adapter.py --recording "${UNSEEN[@]}" --tag _metric --gate-score 0.6 \
          --weight "$RUNS/cam$n/adapter.npy" --entry cam --alpha "$alpha" --samples 14 --chunks-per-rollout 1 \
          --cache-rollouts 2 --save-frames "$EVAL/frames/$s" \
          --out "$EVAL/$s.json" > "$EVAL/$s.log" 2>&1
      echo "  $s: exit $?  ($(date -u +%H:%M:%S))"
    done
  ) &
  pids+=($!)
done
codes=()
for pid in "${pids[@]}"; do wait "$pid" && codes+=(0) || codes+=($?); done
echo "CAM done, G2 exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
for n in $ONLY; do for alpha in $ALPHAS; do for kind in heldout stonehenge; do
  w=$(name_of "$n" "$alpha" "$kind")
  grep -a "^G2 " "$EVAL/$w.log" 2>/dev/null | cut -c1-600 | sed "s|^|$w: |"
done; done; done
