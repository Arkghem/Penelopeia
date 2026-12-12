#!/usr/bin/env bash
# G0 again for the sweep and turn routes at an eighth of the resolution: a latent frame of those turns 11
# degrees as well as walking, and at a quarter resolution the near content moves past what the flow gets
# right (train/flow_units.py). At an eighth the readings are still no use (residuals 0.6 to 6, and a
# differs tenfold between rollouts of one recording), data/metrics/2026-12-12_D1_g0/RESULTS.md. Kept as
# the record of job d1g0b; the logs are next to the recordings on the pod. On the pod:
#
#   bash bridge/pod_job.sh start d1g0b 'cd ~/Penelopeia && bash train/calibrate_turns.sh'
set -uo pipefail
cd ~/Penelopeia
. ~/lingbot-world-v2-realtime/.venv/bin/activate
R=~/d1/recordings
P=("$R/alley_sweep_s115" "$R/alley_turn_s107" "$R/castle_sweep_s112" "$R/dragon_sweep_s116" "$R/lake_sweep_s105" "$R/lake_turn_s113" "$R/stonehenge_sweep_s120" "$R/wall_sweep_s110" "$R/wall_turn_s114")
CUDA_VISIBLE_DEVICES=0 python train/flow_units.py --tag _metric --scale 0.125 --recording "${P[@]}" > "$R/g0_metric_eighth.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python train/flow_units.py --scale 0.125 --recording "${P[@]}" > "$R/g0_relative_eighth.log" 2>&1 &
codes=()
for pid in $(jobs -p); do wait "$pid" && codes+=(0) || codes+=($?); done
echo "G0 eighth done, exit codes ${codes[*]}  ($(date -u +%H:%M:%S))"
