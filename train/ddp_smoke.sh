#!/usr/bin/env bash
# The four-process data-parallel path on the real model and real data (what G1's d1train4 could not do for
# lack of rollouts): 20 steps on the wall's 33 calibrated rollouts, then the processes must have the same
# adapter and different samples. On the pod:
#
#   bash bridge/pod_job.sh start d1ddp 'cd ~/Penelopeia && bash train/ddp_smoke.sh'
#
# Uses all four GPUs. Passed 2026-12-12 (~/g1/d1ddp.log): the same loss on the four ranks, 0.52 to 0.55
# samples a second each, no sample in common between two ranks.
set -uo pipefail
cd "$(dirname "$0")/.."
. ~/lingbot-world-v2-realtime/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
R=~/d1/recordings
rm -rf ~/d1/runs/smoke_ddp
torchrun --nproc_per_node=4 --master_port=29513 train/train_adapter.py \
  --data "$R/wall_forward_s102" "$R/wall_lookback_s106" "$R/wall_lookback_s118" \
  --depth gauge --depth-tag _metric --gate-score 0.6 --holdout-every 6 \
  --out ~/d1/runs/smoke_ddp --steps 20 --log-every 10 --eval-every 0 --save-every 0 \
  --cache-rollouts 3 --per-rollout 6 --no-checkpoint
code=$?
echo "DDP SMOKE exit code $code  ($(date -u +%H:%M:%S))"
ls ~/d1/runs/smoke_ddp/ 2>/dev/null | tr "\n" " "; echo
for r in 0 1 2 3; do echo "rank $r log:"; cat ~/d1/runs/smoke_ddp/train_log_rank$r.csv 2>/dev/null | cut -c1-160; done
python3 - <<'PY'
import csv, glob
rows = {}
for f in sorted(glob.glob("/root/d1/runs/smoke_ddp/samples_rank*.csv")):
    r = int(f[-5])
    rows[r] = [(x["rollout"], x["chunk"], x["context"], x["sigma_idx"]) for x in csv.DictReader(open(f))]
for r in sorted(rows):
    print("rank", r, "samples:", len(rows[r]), rows[r][:3])
sets = [set(v) for v in rows.values()]
print("sample sets overlap between ranks:", [len(sets[i] & sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))])
PY
exit $code
