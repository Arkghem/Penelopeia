#!/usr/bin/env bash
# C20 的数据：HDR 后处理链（泛光、色调映射）。假桥接回放湖的录制（data/recordings/g1_lake，不进 git），脚本飞行，替身是
# 头盔（o-5M 上游自带的 DamagedHelmet.glb，CC BY-NC，不进 git，只当替身）。
#   1. 截图，悬停的那一帧（第 12 个神经帧：相机不动、不重投影，背景在各次运行之间逐字节相同）。四样各一张不带 HUD：
#      不开后处理（--no-post）、只留泛光（--no-tonemap）、只留色调映射（--bloom-strength 0）、两样都要（默认）。
#      images.py 拿它们量背景改了多少
#   2. 截图，第 60 个神经帧（加速中，C19 的三张截图的位置）：不开和默认各一张不带 HUD；默认再带一张 HUD（GPU 那一行有“泛”）
#   3. 节拍：不开和默认交替各三遍，832x464，各 14 秒
#   4. 泛光在 GPU 上的时间（判据 4）：1664x928 上不开和默认各 14 秒
#
# 机器要空着（游戏关掉、负载低）。帧率不到 59.99 或者有欠载的运行在 summary.md 里标出来。跑以前看一眼最近的睡眠：
#     pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
#
# 用法：bash run_c20.sh [输出目录]     默认本目录，约 4 分钟。最后跑 analyze.py 和 images.py（要 numpy 和 Pillow）。
# 重跑会覆盖，先把它挪开。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE}
PORT=${PORT:-9020}
MODELS="$ROOT/third_party/o-5M-upstream/assets/models"
HELMET="$MODELS/DamagedHelmet.glb"
mkdir -p "$OUT/images" "$OUT/shots" "$OUT/ab" "$OUT/big"

{
    date
    pmset -g batt
    uptime
    echo "最近的睡眠："
    pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
    echo "最占 CPU 的八个进程（两次采样，取第二次）："
    top -l 2 -s 2 -n 8 -o cpu -stats pid,cpu,command | tail -9
} > "$OUT/machine_state.txt" 2>&1
echo "渲染器的构建：$(git -C "$ROOT" describe --always --dirty)" > "$OUT/build.txt"

# 一个参数：目录（相对 OUT）；其余是渲染器的参数
run() {
    local dir=$1
    shift
    mkdir -p "$OUT/$dir"
    echo "${dir}：开始 $(date +%H:%M:%S)"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --fly --script-flight --no-wind --no-hud --headless \
        --buffer-ms 750 --drone "$HELMET" --metrics-dir "$OUT/$dir" "$@" > "$OUT/$dir/stdout.txt" 2>&1
    sleep 2
}

# 截图（第 N 个神经帧；--duration-s 10 只是上限）。带 HUD 的那张自己起渲染器（run() 里写死了 --no-hud）
shot() {
    local name=$1
    local frame=$2
    shift 2
    run "shots/$name" --window 1664x928 --duration-s 10 --until-frame "$frame" --screenshot "$OUT/images/$name.png" "$@"
}
shot_hud() {
    local name=$1
    local frame=$2
    mkdir -p "$OUT/shots/$name"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --fly --script-flight --no-wind --headless --buffer-ms 750 \
        --drone "$HELMET" --window 1664x928 --duration-s 10 --until-frame "$frame" --screenshot "$OUT/images/$name.png" \
        --metrics-dir "$OUT/shots/$name" > "$OUT/shots/$name/stdout.txt" 2>&1
    sleep 2
}

python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" --replay "$ROOT/data/recordings/g1_lake" --replay-timing recorded \
    > "$OUT/mock.log" 2>&1 &
MOCK=$!
trap 'kill "$MOCK" 2>/dev/null || true' EXIT
sleep 2

# 1. 悬停的那一帧，四样
shot nopost_12 12 --no-post
shot bloom_only_12 12 --no-tonemap
shot tone_only_12 12 --bloom-strength 0
shot both_12 12
# 2. 第 60 个神经帧
shot nopost_60 60 --no-post
shot both_60 60
shot_hud hud_60 60

# 3. 节拍
for i in 1 2 3; do
    run "ab/nopost_$i" --window 832x464 --duration-s 14 --no-post
    run "ab/post_$i" --window 832x464 --duration-s 14
done

# 4. 1664x928 上泛光的时间
run big/nopost_1664 --window 1664x928 --duration-s 14 --no-post
run big/post_1664 --window 1664x928 --duration-s 14

python3 "$HERE/analyze.py" "$OUT"
python3 "$HERE/images.py" "$OUT"
