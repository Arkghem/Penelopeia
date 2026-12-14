#!/usr/bin/env bash
# 开着无人机拖不拖慢节拍：不画和画头盔（0.30 米，15452 个三角形、5 张贴图，带桨叶）交替各三遍，每遍 14 秒，
# 对着假桥接的测试卡、脚本飞行（前 14 秒：悬停、加速、巡航），离屏 832x464。读数取 client_session.csv 里预热（2 秒）
# 以后的：帧率、欠载、GPU 各段的中位数。
#
# Mac 上的 GPU 时间只看量级（同一个活在不同的运行里 0.1 到 2.6 毫秒都量到过，见 AGENTS.md），要互相比的放在同一次运行里，
# 作数的在目标机器上量（G4）。机器要空着（游戏关掉、负载低；电池不用管），帧率不到 59 的在表里标出来。
#
# 用法：bash run_ab.sh [输出目录]，默认本目录的 ab/。约 2 分钟。只留每遍的 client_session.csv，逐拍的 client_frames.csv 删掉
# （每遍 150 KB，这里用不到）。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE/ab}
PORT=${PORT:-9016}
MODELS="$ROOT/third_party/o-5M-upstream/assets/models"
mkdir -p "$OUT"

{
    date
    pmset -g batt
    uptime
    echo "渲染器的构建：$(git -C "$ROOT" describe --always --dirty)"
    echo "最近的睡眠："
    pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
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
    run "helmet_$i" --drone "$MODELS/DamagedHelmet.glb"
done

python3 - "$OUT" <<'EOF' | tee "$OUT/summary.txt"
import csv, os, sys
out = sys.argv[1]
rows = []
for name in sorted(os.listdir(out)):
    p = os.path.join(out, name, "client_session.csv")
    if os.path.exists(p):
        rows.append((name, list(csv.DictReader(open(p, newline="")))[0]))
print("| 运行 | 帧率 | 间隔 p50 / p95 (ms) | 欠载 | 传 | 扭 | 景 | 合 | 整拍 |")
print("|---|---|---|---|---|---|---|---|---|")
for name, s in rows:
    flag = "" if float(s["fps_mean"]) >= 59.0 else "（机器被占着）"
    print(f"| `{name}` | {float(s['fps_mean']):.2f}{flag} | {s['frame_ms_p50']} / {s['frame_ms_p95']} | "
          f"{s['underruns']} | {s['gpu_upload_ms_p50']} | {s['gpu_warp_ms_p50'] or '（没有重投影的拍）'} | "
          f"{s['gpu_scene_ms_p50'] or ''} | {s['gpu_composite_ms_p50']} | {s['gpu_frame_ms_p50']} |")
print()
for name, s in rows:
    print(f"{name}: 构建 {s['client_build']}，无人机「{s['drone_model']}」，上屏 {s['presented_frames']} 帧，{s['duration_s']} 秒")
EOF
