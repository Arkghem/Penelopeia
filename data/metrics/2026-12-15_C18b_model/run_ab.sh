#!/usr/bin/env bash
# 真模型拖不拖慢节拍：不画、画 Inspire 2（默认的模型，0.70 米，模型自己的桨，后处理默认开）、画它但关掉后处理（--no-post），
# 三样交替各三遍，每遍 14 秒，对着假桥接的测试卡、脚本飞行（前 14 秒：悬停、加速、巡航），离屏 832x464。
# 读数取 client_session.csv 里预热（2 秒）以后的：帧率、欠载、GPU 各段的中位数。
#
# Mac 上的 GPU 时间只看量级，作数的在目标机器上量（G4）。机器要空着（游戏关掉、负载低；电池不用管），帧率不到 59.98 的在表里标出来。
#
# 用法：bash run_ab.sh [输出目录]，默认本目录的 ab/。约 3 分钟。只留每遍的 client_session.csv，逐拍的 client_frames.csv 删掉。
# 真模型不在时退出，写明怎么取（assets/drone/来源说明.md）。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE/ab}
PORT=${PORT:-9018}
MODEL="$ROOT/assets/drone/inspire2.glb"
if [ ! -f "$MODEL" ]; then
    echo "没有 ${MODEL}：按 assets/drone/来源说明.md 下载原文件，再运行 python3 -I assets/drone/prepare.py <下载的 glb> $MODEL" >&2
    exit 2
fi
mkdir -p "$OUT"

{
    date
    pmset -g batt
    uptime
    echo "渲染器的构建：$(git -C "$ROOT" describe --always --dirty)"
    echo "模型的文件：$(stat -f '%z 字节' "$MODEL")，sha256 $(shasum -a 256 "$MODEL" | cut -d' ' -f1)"
    echo "最近的睡眠："
    pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
    echo "最占 CPU 的八个进程（两次采样，取第二次）："
    top -l 2 -s 2 -n 8 -o cpu -stats pid,cpu,command | tail -9
} > "$OUT/machine_state.txt" 2>&1

python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" > "$OUT/mock.log" 2>&1 &
MOCK=$!
trap 'kill "$MOCK" 2>/dev/null || true' EXIT
sleep 2

run() {
    local name=$1
    shift
    mkdir -p "$OUT/$name"
    echo "${name}：开始 $(date +%H:%M:%S)"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --headless --window 832x464 --buffer-ms 750 \
        --metrics-dir "$OUT/$name" --fly --script-flight --duration-s 14 "$@" > "$OUT/$name/stdout.txt" 2>&1
    rm -f "$OUT/$name/client_frames.csv" "$OUT/$name/engine_chunks.csv"
    sleep 2
}

for i in 1 2 3; do
    run "nodrone_$i"
    run "model_$i" --drone
    run "nopost_$i" --drone --no-post
done

python3 - "$OUT" <<'EOF2' | tee "$OUT/summary.txt"
import csv, os, sys
out = sys.argv[1]
rows = []
for name in sorted(os.listdir(out)):
    p = os.path.join(out, name, "client_session.csv")
    if os.path.exists(p):
        rows.append((name, list(csv.DictReader(open(p, newline="")))[0]))
f = lambda s, k: (float(s[k]) if s[k] else float("nan"))
print("| 运行 | 帧率 | 间隔 p50 / p95 (ms) | 欠载 | 上传 | 景 | 泛 | 合 | 整拍 | 备注 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, s in rows:
    note = "" if f(s, "fps_mean") >= 59.98 else "机器不空"
    print(f"| {name} | {s['fps_mean']} | {s['frame_ms_p50']} / {s['frame_ms_p95']} | {s['underruns']} | {s['gpu_upload_ms_p50'] or '—'} | "
          f"{s['gpu_scene_ms_p50'] or '—'} | {s['gpu_bloom_ms_p50'] or '—'} | {s['gpu_composite_ms_p50'] or '—'} | {s['gpu_frame_ms_p50'] or '—'} | {note} |")
EOF2
echo "写好了：${OUT}"
