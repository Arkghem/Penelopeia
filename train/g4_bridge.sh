#!/usr/bin/env bash
# G4 (docs/深度条件训练方案.md): the depth adapter in the live pipeline, and what it costs. The bridge on
# the real model, scripted keys, twice on one GPU and one scene: without the adapter and with it, its
# condition being a recording's labels. Then the two are compared (train/g4_summary.py). On the pod:
#
#   bash bridge/pod_job.sh start d1g4 'cd ~/Penelopeia && bash train/g4_bridge.sh'
#
# The run is long enough for the trace (the first chunk, a minute or so with the fast preset) and for
# six rollouts after it: train/g4_summary.py counts the chunks of the second rollout on. WEIGHT is the
# adapter (.npy or .npz), SCRIPT the recording whose labels are the condition, SCENE the engine's scene
# the bridge shows (it need not be the recording's: the cost does not depend on whether they agree).
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate
OUT=${OUT:-$HOME/d1/g4}
GPU=${GPU:-3}
SCENE=${SCENE:-stonehenge}
WEIGHT=${WEIGHT:-$HOME/d1/runs/pilot4/adapter.npy}
SCRIPT=${SCRIPT:-$HOME/d1/recordings/stonehenge_forward_s119}
SECONDS_RUN=${SECONDS_RUN:-150}
ALPHA=${ALPHA:-1}
mkdir -p "$OUT/base" "$OUT/adapter"
common=(python bridge/bridge.py --scene "$SCENE" --keys script --seconds "$SECONDS_RUN" --alpha "$ALPHA")
echo "G4: $SCENE on GPU $GPU, $SECONDS_RUN s an arm after the warm-up, adapter $WEIGHT, script $SCRIPT  ($(date -u +%H:%M:%S))"
CUDA_VISIBLE_DEVICES=$GPU "${common[@]}" --out "$OUT/base" > "$OUT/base.log" 2>&1
echo "base: exit $?  ($(date -u +%H:%M:%S))"
CUDA_VISIBLE_DEVICES=$GPU "${common[@]}" --out "$OUT/adapter" --depth-adapter "$WEIGHT" --depth-script "$SCRIPT" > "$OUT/adapter.log" 2>&1
echo "adapter: exit $?  ($(date -u +%H:%M:%S))"
grep -a "Recompiling\|recompil\|torch._dynamo" "$OUT/adapter.log" | sort | uniq -c | sort -rn | head -n 5 | cut -c1-240
python train/g4_summary.py "$OUT" --out "$OUT/summary.json"
