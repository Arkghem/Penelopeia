#!/usr/bin/env bash
# G3 (train/g3_revisit.py) on the revisit recordings, for one or more adapters, one process each. On the
# pod (bash 4 or later: it uses an associative array):
#
#   bash bridge/pod_job.sh start d1g3 'cd ~/Penelopeia && WEIGHTS="$HOME/d1/runs/pilot4/adapter.npy $HOME/d1/runs/stageA/adapter_009600.npz" bash train/g3_runs.sh'
#
# The revisit routes: lookaway (stop, look 90 degrees away for 7 s, look back: the view is out of the
# attention window and then seen again, cover near 1, and the first visit stood at the revisit's camera,
# so there is an oracle), return (back the way it came, still facing where it was going: the view never
# leaves the window, the base remembers; a control), lookback (standing and looking back) and walkback
# (walking back the way it came): in the last two a camera 22 to 26 m up sees ground the first visit never
# reached, the map reaches 10 to 15 per cent of the revisit (train/g3_maps.py, labels only), too little to
# read: not in the default sets, still there by name. The wall is the scene the adapters were trained on,
# stonehenge the scene nothing was trained on (every second rollout). The lookaway and return recordings
# are not in the training data (the trainer saw the wall walked forward and looked back: train/stage_a.sh),
# so on the wall every set is rollouts the adapters never trained on, from the same start image. A set
# without _all is every sixth rollout of the same recording, cut as the trainer's split cuts its own: a
# subset, not more held out than the rest.
# One GPU; the sets run one after another for each weight. Outputs ~/d1/eval/g3_<weight>_<set>.json. SKIP=1, the default, leaves the
# evaluations that are already there; FRAMES=1 keeps the frames and depth maps (about 40 MB a rollout).
# MAPS=1 reads the maps first, labels only and no model (train/g3_maps.py): ~/d1/eval/g3maps_<set>.json.
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

R=~/d1/recordings
EVAL=${EVAL:-$HOME/d1/eval}
GPU=${GPU:-0}
WEIGHTS=${WEIGHTS:-$HOME/d1/runs/pilot4/adapter.npy}
SETS=${SETS:-"stonehenge_lookaway wall_lookaway_all wall_lookaway stonehenge_return wall_return"}
FRAMES=${FRAMES:-0}
SKIP=${SKIP:-1}
GATE=${GATE:-0.6}
MAPS=${MAPS:-0}
ALPHA=${ALPHA:-1}          # the condition's strength (g3_revisit.py --alpha); not 1: the files end _a<ALPHA>
CONTEXTS=${CONTEXTS:-0,full}   # the context lengths to read (g3_revisit.py --contexts)
SCALE=${SCALE:-1}          # the rolling context's values times this before a picture is generated (g3_revisit.py
                           # --context-scale): how much of the picture is the context's doing. Not 1: no latent-map
                           # pictures, and the files end _s<SCALE>
LATENT=${LATENT:-1}        # 0: not the two pictures with the first visit's latents in the window (g3_revisit.py --no-latent-map)
ENTRY=${ENTRY:-patch}      # the adapters' entry (g3_revisit.py --entry): patch (D1) or cam (D1-d, train/pilot_cam.sh)
declare -A RECORDINGS=(
  [wall_lookback]="$R/wall_lookback_s106 $R/wall_lookback_s118 --holdout-every 6"
  [wall_walkback]="$R/wall_walkback_s125 --holdout-every 6"
  [stonehenge_lookback]="$R/stonehenge_lookback_s123 --holdout-every 2"
  [stonehenge_walkback]="$R/stonehenge_walkback_s124 --holdout-every 2"
  [wall_return]="$R/wall_return_s127 --holdout-every 6"
  [wall_return_all]="$R/wall_return_s127 --holdout-every 1"
  [stonehenge_lookaway]="$R/stonehenge_lookaway_s128 --holdout-every 2"
  [wall_lookaway]="$R/wall_lookaway_s129 --holdout-every 6"
  [wall_lookaway_all]="$R/wall_lookaway_s129 --holdout-every 1"
  [stonehenge_return]="$R/stonehenge_return_s126 --holdout-every 2"
)
mkdir -p "$EVAL"
echo "G3 on GPU $GPU: weights $WEIGHTS, entry $ENTRY, sets $SETS, context scale $SCALE, latent map $LATENT  ($(date -u +%H:%M:%S))"

if [ "$MAPS" = 1 ]; then
  for name in $SETS; do
    python train/g3_maps.py --recording ${RECORDINGS[$name]} --tag _metric --gate-score "$GATE" \
        --out "$EVAL/g3maps_$name.json" > "$EVAL/g3maps_$name.log" 2>&1
    echo "  g3maps_$name: exit $?  ($(date -u +%H:%M:%S))"
  done
fi

for weight in $WEIGHTS; do
  w=$(basename "$weight"); w=${w%.npy}; w=${w%.npz}
  case "$w" in                                    # a run's files: the run's name (adapter -> pilot4, adapter_009600 -> stageA_009600)
    adapter) [ "$(dirname "$weight")" != "." ] && w=$(basename "$(dirname "$weight")") ;;
    adapter_*) [ "$(dirname "$weight")" != "." ] && w=$(basename "$(dirname "$weight")")_${w#adapter_} ;;
  esac
  [ "$ALPHA" != 1 ] && w="${w}_a$ALPHA"            # another strength of the condition: its own evaluations
  [ "$SCALE" != 1 ] && w="${w}_s$SCALE"            # a quieter context: its own evaluations too
  for name in $SETS; do
    out="$EVAL/g3_${w}_${name}.json"
    if [ "$SKIP" = 1 ] && [ -s "$out" ]; then echo "  g3_${w}_${name}: already there"; continue; fi
    frames=()
    [ "$FRAMES" = 1 ] && frames=(--save-frames "$EVAL/frames/g3_${w}_${name}")
    extra=(--context-scale "$SCALE")
    [ "$LATENT" = 0 ] && extra+=(--no-latent-map)
    CUDA_VISIBLE_DEVICES=$GPU python train/g3_revisit.py --recording ${RECORDINGS[$name]} --tag _metric \
        --gate-score "$GATE" --weight "$weight" --entry "$ENTRY" --alpha "$ALPHA" --contexts "$CONTEXTS" "${frames[@]}" "${extra[@]}" \
        --out "$out" > "${out%.json}.log" 2>&1
    echo "  g3_${w}_${name}: exit $?  ($(date -u +%H:%M:%S))"
    grep -a "^G3 " "${out%.json}.log" | cut -c1-1500 | sed "s|^|g3_${w}_${name}: |"
  done
done
echo "G3 done  ($(date -u +%H:%M:%S))"
