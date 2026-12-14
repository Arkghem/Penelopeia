#!/usr/bin/env bash
# C18b 的截图：真模型（Inspire 2，assets/drone/inspire2.glb，不进仓库）在湖的录制上，脚本飞行，不带 HUD，1664x928，
# 按帧号停：悬停的第 12 个神经帧、加速中的第 60 个。
#   - 看的：model_12、model_60（后处理默认开）、model_back_12（--drone-yaw 180，机头对着相机）、nodrone_12、nodrone_60（不画，--post）
#   - 量轮廓的：plain_12（不画）、plain_model_12（--drone --no-post）。悬停那一帧的背景在各次运行之间逐字节相同
#     （C20 的数据），不开后处理时两张相减差的就是无人机，拿它对按模型的顶点算的包络（images.py）；开着后处理时泛光会
#     从无人机身上带出去一点，只报不量。第 60 帧相机在动，两次运行的重投影不同，背景不逐字节相同，那两张只用来看。
# 差用无损的 PNG 算，算完转成 JPEG（质量 95）留在 images/ 里；裁出来放大的图也在那里。
#
# 机器要空着（游戏关掉、负载低；电池不用管）。用法：bash run_shots.sh [输出目录]，默认本目录，约 35 秒。
# 真模型不在时退出，写明怎么取（assets/drone/来源说明.md）。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE}
PORT=${PORT:-9017}
MODEL="$ROOT/assets/drone/inspire2.glb"
mkdir -p "$OUT/images" "$OUT/shots"
if [ ! -f "$MODEL" ]; then
    echo "没有 ${MODEL}：按 assets/drone/来源说明.md 下载原文件，再运行 python3 -I assets/drone/prepare.py <下载的 glb> $MODEL" >&2
    exit 2
fi

{
    date
    pmset -g batt
    uptime
    echo "最近的睡眠："
    pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
    echo "最占 CPU 的八个进程（两次采样，取第二次）："
    top -l 2 -s 2 -n 8 -o cpu -stats pid,cpu,command | tail -9
    echo "模型的文件：$(stat -f '%z 字节' "$MODEL")，sha256 $(shasum -a 256 "$MODEL" | cut -d' ' -f1)"
} > "$OUT/machine_state.txt" 2>&1
echo "渲染器的构建：$(git -C "$ROOT" describe --always --dirty)" > "$OUT/build.txt"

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
        --window 1664x928 --buffer-ms 750 --screenshot "$OUT/images/$name.png" \
        --metrics-dir "$OUT/shots/$name" "$@" > "$OUT/shots/$name/stdout.txt" 2>&1
    sleep 1
}

shot nodrone_12 --post --until-frame 12
shot model_12 --drone --until-frame 12
shot model_back_12 --drone --drone-yaw 180 --until-frame 12     # 机头转过来对着相机：云台和镜头看得见，默认的偏航下背着
shot plain_12 --until-frame 12
shot plain_model_12 --drone --no-post --until-frame 12
shot nodrone_60 --post --until-frame 60
shot model_60 --drone --until-frame 60

python3 "$HERE/images.py" "$OUT" "$MODEL"

# 差要用无损的图算，所以上面存的是 PNG；算完转成 JPEG（质量 95），PNG 不进 git（每张 2 到 3 MB）
python3 - "$OUT/images" <<'EOF2'
import os, sys
from PIL import Image
for name in sorted(os.listdir(sys.argv[1])):
    if name.endswith(".png"):
        path = os.path.join(sys.argv[1], name)
        Image.open(path).convert("RGB").save(path[:-4] + ".jpg", quality=95)
        os.remove(path)
EOF2
echo "写好了：${OUT}（images/ 里七张 JPEG 和裁出来放大的图，shots/ 里每次的指标，silhouette.txt）"
