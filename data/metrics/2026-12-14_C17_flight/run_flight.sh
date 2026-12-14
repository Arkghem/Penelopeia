#!/usr/bin/env bash
# C17 的数据：对着假桥接按脚本飞（起飞、加速、巡航、左转半圈、飞回来、转到逆风、顶着风飞、刹车、落地，44 秒）。
# 画面是测试卡，量的是客户端这一边：追尾相机落后机体多少、有没有被包线钳住、位姿链路跟不跟得上。
# 两种风：有风（默认）和 --no-wind。手动模式没有脚本（杆量是角速度），它的数在单元测试
# flight_test.txt 里（60 秒随机满杆）。
#
# 机器要空着（游戏关掉、负载低；电池不用管）。帧率不到 55 的运行在 summary.txt 里标出来，那种读数不能用：机器被占着时
# 渲染器只有 20 帧/秒，飞行本身按物理步走、不受影响，但缓冲、欠载和重投影的数受影响。
# 跑以前看一眼最近的睡眠：
#     pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
#
# 用法：bash run_flight.sh [输出目录]     默认写到本目录的 runs/。两遍飞行各 46 秒、两张截图，约 2 分半。
# 重跑会覆盖，先把它挪开。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE/runs}
PORT=${PORT:-9014}
mkdir -p "$OUT/images"

{
    date
    pmset -g batt
    uptime
    echo "最近的睡眠："
    pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
} > "$OUT/machine_state.txt" 2>&1

python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" > "$OUT/mock.log" 2>&1 &
MOCK=$!
trap 'kill "$MOCK" 2>/dev/null || true' EXIT
sleep 2

# 一遍飞行。第一个参数是目录名，其余是渲染器的参数。
run() {
    local name=$1
    shift
    mkdir -p "$OUT/$name"
    echo "${name}：开始 $(date +%H:%M:%S)"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --headless --buffer-ms 750 \
        --metrics-dir "$OUT/$name" "$@" > "$OUT/$name/stdout.txt" 2>&1
    sleep 2
}

RENDERER_BUILD=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
echo "渲染器的构建：$RENDERER_BUILD" > "$OUT/build.txt"

run script_wind --fly --script-flight --window 832x464 --duration-s 46
run script_nowind --fly --script-flight --no-wind --window 832x464 --duration-s 46
# 截图按上屏的神经帧号停（每秒 16 个）：第 250 个约在 15 秒，转半圈的中途；第 545 个约在 34 秒，逆风悬停。
# 窗口开到 1664x928，HUD 上的字看得清。
run shot_turn --fly --script-flight --window 1664x928 --duration-s 40 --until-frame 250 \
    --screenshot "$OUT/images/turn_15s.png"
run shot_headwind --fly --script-flight --window 1664x928 --duration-s 40 --until-frame 545 \
    --screenshot "$OUT/images/headwind_34s.png"
"$ROOT/renderer/build/penelopeia_flight_test" > "$OUT/flight_test.txt" 2>&1

# 两张截图是给人看 HUD 的，转成 JPEG（质量 95），PNG 不进 git
python3 - "$OUT/images" <<'EOF2'
import os, sys
from PIL import Image
for name in sorted(os.listdir(sys.argv[1])):
    if name.endswith(".png"):
        path = os.path.join(sys.argv[1], name)
        Image.open(path).convert("RGB").save(path[:-4] + ".jpg", quality=95)
        os.remove(path)
EOF2

python3 "$HERE/analyze.py" "$OUT" | tee "$OUT/summary.txt"
echo "写好了：${OUT}（逐拍的 CSV 在 script_wind/ 和 script_nowind/，截图（JPEG）在 images/）"
