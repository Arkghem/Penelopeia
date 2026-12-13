#!/usr/bin/env bash
# G3 (train/g3_runs.sh) for the camera entry's adapters (D1-d), one GPU each: the lookaway route on the wall
# (every rollout: 18 rows) and on stonehenge (every second: 8 rows), the frames kept, no latent-map pictures.
# Run it for the configurations that pass G2's first two criteria (docs/sessions/D1-d-相机入口.md). On the
# pod (the strengths run one after another on a configuration's GPU):
#
#   bash bridge/pod_job.sh start d1camg3 'cd ~/Penelopeia && ONLY="1 3" ALPHAS="1 2" bash train/g3_cam.sh'
#
# Outputs ~/d1/eval/g3_cam<N>[_a<alpha>]_<set>.json, the frames under ~/d1/eval/frames/ of the same name.
set -uo pipefail
cd "$(dirname "$0")/.."

ONLY=${ONLY:-"1 2 3 4"}
ALPHAS=${ALPHAS:-1}
SETS=${SETS:-"wall_lookaway_all stonehenge_lookaway"}
EVAL=${EVAL:-$HOME/d1/eval}
echo "G3 for the camera entry: configurations $ONLY, strengths $ALPHAS, sets $SETS  ($(date -u +%H:%M:%S))"
pids=()
for n in $ONLY; do
  [ -f "$HOME/d1/runs/cam$n/adapter.npy" ] || continue
  (
    for alpha in $ALPHAS; do
      GPU=$((n - 1)) ENTRY=cam FRAMES=1 LATENT=0 ALPHA=$alpha SETS="$SETS" WEIGHTS="$HOME/d1/runs/cam$n/adapter.npy" \
        bash train/g3_runs.sh > "$EVAL/g3_cam${n}_a${alpha}.log" 2>&1
    done
  ) &
  pids+=($!)
done
codes=()
for pid in "${pids[@]}"; do wait "$pid" && codes+=(0) || codes+=($?); done
echo "CAMG3 done, exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
for n in $ONLY; do for alpha in $ALPHAS; do
  grep -a ": exit \|G3 on\|G3 done" "$EVAL/g3_cam${n}_a${alpha}.log" 2>/dev/null | sed "s|^|cam$n alpha $alpha: |"
done; done
