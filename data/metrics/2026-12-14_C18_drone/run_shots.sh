#!/usr/bin/env bash
# C18 的截图和背景的差。假桥接回放湖的录制（data/recordings/g1_lake，不进 git），脚本飞行悬停的头两秒里上屏到第 12 个
# 神经帧停（按帧号停，不按时钟），不带 HUD，1664x928。四张图（JPEG，质量 95）：不画无人机、立方体、头盔（默认 0.30 米）、
# 头盔放大到 1.20 米（看贴图、法线贴图和粗糙度）。替身模型是 o-5M 上游自带的（third_party/o-5M-upstream/assets/models/，不进 git，
# 头盔是 CC BY-NC 的，只当替身，不是无人机的模型）。
# 然后 background_diff.py 把带无人机的三张和不画的那张逐像素比（差要用无损的 PNG 算，所以截图先存 PNG，算完再转）。
#
# 机器要空着（游戏关掉、负载低；电池不用管）。用法：bash run_shots.sh [输出目录]，默认本目录，约 20 秒。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE}
PORT=${PORT:-9015}
MODELS="$ROOT/third_party/o-5M-upstream/assets/models"
mkdir -p "$OUT/images" "$OUT/shots"

{
    date
    pmset -g batt
    uptime
    echo "渲染器的构建：$(git -C "$ROOT" describe --always --dirty)"
    echo "最近的睡眠："
    pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
} > "$OUT/machine_state.txt" 2>&1

python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" --replay "$ROOT/data/recordings/g1_lake" --replay-timing recorded \
    > "$OUT/shots/mock.log" 2>&1 &
MOCK=$!
trap 'kill "$MOCK" 2>/dev/null || true' EXIT
sleep 2

# 一个参数：名字；其余是渲染器的参数。风的开关关着，悬停时机体不动
shot() {
    local name=$1
    shift
    mkdir -p "$OUT/shots/$name"
    echo "${name}：开始 $(date +%H:%M:%S)"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --fly --script-flight --no-wind --no-hud --headless \
        --window 1664x928 --buffer-ms 750 --until-frame 12 --screenshot "$OUT/images/$name.png" \
        --metrics-dir "$OUT/shots/$name" "$@" > "$OUT/shots/$name/stdout.txt" 2>&1
    sleep 1
}

shot nodrone
shot cube --drone "$MODELS/cube.glb"
shot helmet --drone "$MODELS/DamagedHelmet.glb"
shot helmet_big --drone "$MODELS/DamagedHelmet.glb" --drone-size 1.2

python3 "$HERE/background_diff.py" "$OUT"

# 差要用无损的图算，所以上面存的是 PNG；算完转成 JPEG（质量 95）留在 images/ 里给人看，PNG 不进 git（每张 2.2 MB）
python3 - "$OUT/images" <<'EOF2'
import os, sys
from PIL import Image
for name in sorted(os.listdir(sys.argv[1])):
    if name.endswith(".png"):
        path = os.path.join(sys.argv[1], name)
        Image.open(path).convert("RGB").save(path[:-4] + ".jpg", quality=95)
        os.remove(path)
EOF2
echo "写好了：${OUT}（images/ 里四张 JPEG，shots/ 里每次的指标）"
