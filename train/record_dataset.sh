#!/usr/bin/env bash
# The D1 dataset (docs/深度条件训练方案.md): recordings of the real model with the training extras
# (x0 latents, poses, every chunk's y), four at a time, one per GPU of the 4-GPU pod. On the pod:
#
#   bash bridge/pod_job.sh start d1record 'cd ~/Penelopeia && bash train/record_dataset.sh'
#   python train/rec_info.py --recording '~/d1/recordings/*'       # what came out
#
# A run is skipped when it is already there and ended without an error, so the script can be restarted.
# Each run is warm-up chunks plus SECONDS_PER_RUN seconds after them: at about a second a chunk and 22
# chunks (361 frames) to a rollout, 220 s is about ten rollouts, 220 chunks. DEVICES lists the GPUs to
# use, one run on each at a time (DEVICES=3 while a training has the others).
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-$HOME/d1/recordings}
SECONDS_PER_RUN=${SECONDS_PER_RUN:-220}
read -r -a devices <<< "${DEVICES:-0 1 2 3}"
GPUS=${#devices[@]}
mkdir -p "$OUT"
. ~/lingbot-world-v2-realtime/.venv/bin/activate

# scene route seed. Scenes are the engine's examples (lingbot cli.SCENES). Routes are record_chunks.py's
# scripted inputs. stonehenge is held out whole: nothing trained on it, it is the unseen scene in eval.
# 123 on are G3's revisit routes: the way there, then back looking back (lookback), walking back
# (walkback), walking back facing the way it was going (return), or stopping, looking 90 degrees away
# for 7 s and looking back (lookaway: the only one where the view is both forgotten and seen again).
RUNS=(
  "lake forward 101"        "wall forward 102"       "alley forward 103"     "castle forward 104"
  "lake sweep 105"          "wall lookback 106"      "alley turn 107"        "dragon forward 108"
  "lake lookback 109"       "wall sweep 110"         "alley lookback 111"    "castle sweep 112"
  "lake turn 113"           "wall turn 114"          "alley sweep 115"       "dragon sweep 116"
  "lake forward 117"        "wall lookback 118"      "stonehenge forward 119" "stonehenge sweep 120"
  "stonehenge lookback 123" "stonehenge walkback 124" "wall walkback 125"
  "stonehenge return 126"  "wall return 127"        "stonehenge lookaway 128" "wall lookaway 129"
)

finish() {                                  # a run's own log, without tqdm's carriage returns
  local name=$1 log="$OUT/$1.log"
  [ -f "$log" ] && tr '\r' '\n' < "$log" | grep -a "RECORDED\|Traceback\|Error" | tail -n 3 | sed "s/^/  $name: /"
}

n=${#RUNS[@]}
for ((r = 0; r < n; r += GPUS)); do
  pids=() names=()
  for ((g = 0; g < GPUS; g++)); do
    ((r + g < n)) || break
    read -r scene route seed <<< "${RUNS[r + g]}"
    name="${scene}_${route}_s${seed}"
    if [ -f "$OUT/$name/session.json" ] && grep -q '"error": null' "$OUT/$name/session.json"; then
      echo "skip $name (already recorded)"; continue
    fi
    echo "start $name on GPU ${devices[$g]}  ($(date -u +%H:%M:%S))"
    CUDA_VISIBLE_DEVICES=${devices[$g]} python bridge/record_chunks.py --out "$OUT/$name" --scene "$scene" \
      --route "$route" --seed "$seed" --seconds "$SECONDS_PER_RUN" \
      --save-poses --save-latents --save-start > "$OUT/$name.log" 2>&1 &
    pids+=($!) names+=("$name")
  done
  codes=()
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" && codes+=(0) || codes+=($?)
  done
  for i in "${!pids[@]}"; do
    finish "${names[$i]}"
    [ "${codes[$i]}" = 0 ] || echo "  ${names[$i]}: exit ${codes[$i]}"
  done
done
echo "DATASET done: $(ls -d "$OUT"/*/ 2>/dev/null | wc -l) recordings in $OUT  ($(date -u +%H:%M:%S))"
du -sh "$OUT"
