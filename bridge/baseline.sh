#!/usr/bin/env bash
# The G1 baseline on the pod: the engine's own bench, its end-to-end variant, and a headless play of
# two minutes, with the GPU's memory sampled every 200 ms. It measures the engine as upstream ships
# it; nothing of ours is in the loop. The logs land in $OUT (default ~/g1):
#   bench_fast.log, bench_e2e.log, headless.log, headless.tsv, vram_200ms.csv
#
#   scp bridge/baseline.sh penelopeia-pod:~/
#   bash bridge/pod_job.sh start baseline 'time bash ~/baseline.sh'   # after the engine is installed
#
# A failed step does not stop the rest: each step's exit code is echoed, so one broken step still
# leaves the others' numbers. The numbers to copy out of these logs are listed in
# docs/sessions/G1-云端基线.md, under 要记的数字.
set -u

ENGINE=${ENGINE:-$HOME/lingbot-world-v2-realtime}
OUT=${OUT:-$HOME/g1}

. "$ENGINE/.venv/bin/activate"
cd "$ENGINE" || exit 1
mkdir -p "$OUT"

nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader,nounits -lms 200 > "$OUT/vram_200ms.csv" 2>&1 &
vram_pid=$!

step() {   # step <name> <command...>: the command's output and wall time go to $OUT/<name>.log
  local name=$1
  shift
  { time "$@"; } > "$OUT/$name.log" 2>&1
  echo "$name: exit $?, $(grep -E '^real' "$OUT/$name.log")"
}

date -u +"start %FT%TZ"
step bench_fast lingbot bench
step bench_e2e lingbot bench --bench_e2e
step headless env SDL_VIDEODRIVER=dummy lingbot play --headless-seconds 120 --timing_tsv "$OUT/headless.tsv"
date -u +"end %FT%TZ"

{ kill "$vram_pid" 2>/dev/null; wait "$vram_pid" 2>/dev/null; } 2>/dev/null

echo "== bench_fast"; grep -E '^BENCH' "$OUT/bench_fast.log"
echo "== bench_e2e"; grep -E '^BENCH_E2E' "$OUT/bench_e2e.log"
echo "== headless"; grep -E '^PLAY' "$OUT/headless.log"
echo "== peak VRAM over the whole run: \
$(awk -F', ' '{ if ($2 + 0 > m) m = $2 + 0 } END { print m }' "$OUT/vram_200ms.csv") MiB \
($(wc -l < "$OUT/vram_200ms.csv" | tr -d ' ') samples)"
