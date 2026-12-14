#!/usr/bin/env bash
# C19 的数据：从画面解算的光照。假桥接回放湖的录制（data/recordings/g1_lake，不进 git），脚本飞行，替身是头盔
# （o-5M 上游自带的 DamagedHelmet.glb，CC BY-NC，不进 git，只当替身）。
#   1. 三遍 30 秒、1664x928，只记指标：(a) 解算的光；(b) --no-image-light（C18 的占位光）；(c) --sun 手动给方向和强度
#      （和占位光起飞时的方向、强度相同，只是固定在世界里）
#   2. 截图：上屏到第 60 个神经帧停（约 3.7 秒，加速中）。三种光各一张不带 HUD；(a) 再带一张 HUD，看飞行 OSD 里光照的几行
#   3. 1664x928 的流（假桥接的测试卡，JPEG）跑 14 秒：量这个尺寸的解算时间。解算的尺寸跟的是流，不跟窗口
#   4. 节拍：(a) 和 (b) 交替各三遍，832x464，各 14 秒
#
# 机器要空着（游戏关掉、负载低；电池不用管）。帧率不到 55 的运行在 summary.txt 里标出来，那种读数不能用（曲线和解算时间
# 不受影响，节拍受）。跑以前看一眼最近的睡眠：
#     pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
#
# 用法：bash run_c19.sh [输出目录]     默认本目录，约 5 分半。最后跑 analyze.py 出表。
# 重跑会覆盖，先把它挪开。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE}
PORT=${PORT:-9017}
PORT_BIG=$((PORT + 1))
MODELS="$ROOT/third_party/o-5M-upstream/assets/models"
HELMET="$MODELS/DamagedHelmet.glb"
mkdir -p "$OUT/images" "$OUT/runs" "$OUT/ab" "$OUT/shots"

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

python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" --replay "$ROOT/data/recordings/g1_lake" --replay-timing recorded \
    > "$OUT/mock.log" 2>&1 &
MOCK=$!
trap 'kill "$MOCK" 2>/dev/null || true; [ -n "${MOCK_BIG:-}" ] && kill "$MOCK_BIG" 2>/dev/null || true' EXIT
sleep 2

# 1. 三遍 30 秒
run runs/image_30s --window 1664x928 --duration-s 30
run runs/fixed_30s --window 1664x928 --duration-s 30 --no-image-light
run runs/sun_30s   --window 1664x928 --duration-s 30 --sun -0.5,-0.55,-0.67,2.4

# 2. 截图（第 60 个神经帧；--duration-s 10 只是上限）
shot() {
    local name=$1
    shift
    run "shots/$name" --window 1664x928 --duration-s 10 --until-frame 60 --screenshot "$OUT/images/$name.png" "$@"
}
shot image_60
shot fixed_60 --no-image-light
shot sun_60 --sun -0.5,-0.55,-0.67,2.4
# 带 HUD 的那张自己起渲染器（run() 里写死了 --no-hud）
mkdir -p "$OUT/shots/hud_60"
"$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --fly --script-flight --no-wind --headless --buffer-ms 750 \
    --drone "$HELMET" --window 1664x928 --duration-s 10 --until-frame 60 --screenshot "$OUT/images/hud_60.png" \
    --metrics-dir "$OUT/shots/hud_60" > "$OUT/shots/hud_60/stdout.txt" 2>&1
sleep 2

# 4. 节拍（先做，回放的假桥接还开着）
for i in 1 2 3; do
    run "ab/image_$i" --window 832x464 --duration-s 14
    run "ab/fixed_$i" --window 832x464 --duration-s 14 --no-image-light
done

kill "$MOCK" 2>/dev/null || true
sleep 1

# 3. 1664x928 的流：假桥接的测试卡
python3 "$ROOT/mock/mock_bridge.py" --port "$PORT_BIG" --width 1664 --height 928 --codec jpeg \
    > "$OUT/mock_big.log" 2>&1 &
MOCK_BIG=$!
sleep 2
mkdir -p "$OUT/runs/big_stream_14s"
"$ROOT/renderer/build/penelopeia_renderer" --port "$PORT_BIG" --fly --script-flight --no-wind --no-hud --headless \
    --buffer-ms 750 --drone "$HELMET" --window 1664x928 --duration-s 14 --metrics-dir "$OUT/runs/big_stream_14s" \
    > "$OUT/runs/big_stream_14s/stdout.txt" 2>&1
kill "$MOCK_BIG" 2>/dev/null || true

# 截图：PNG 转成 JPEG（质量 95）留在 images/ 里，再拼一张三种光的机体并排的图，量机体顶部、底部的平均色（bands.md）
python3 "$HERE/images.py" "$OUT/images" | tail -n +2 > "$OUT/bands.md"
# 表
python3 "$HERE/analyze.py" "$OUT" | tee "$OUT/summary.md"
echo "写好了：${OUT}"
