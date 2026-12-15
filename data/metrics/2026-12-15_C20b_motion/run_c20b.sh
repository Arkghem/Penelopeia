#!/usr/bin/env bash
# C20 后半的数据：动态模糊。假桥接回放湖的录制（data/recordings/g1_lake，不进 git），脚本飞行，风关着，模型是默认的
# Inspire 2（assets/drone/inspire2.glb，不进 git），后处理默认开。
#
# 截图和留图都加 --flight-fixed-step（物理按拍走，每拍正好 1/60 秒），而且按拍停（--dump-beats N:N 存一张）：同一拍上
# 两次运行的机体位姿和相机朝向逐位相同，带不带模糊的两张才能逐像素比。按帧号停（--until-frame）时同一个帧号离第一个
# 神经帧隔多少拍随节拍器变，物理状态就不一样了。节拍器每拍放哪一张神经帧两次运行也可能差一张，所以每一段都多跑一遍
# 两次都关的（noblur2）当噪声的参照。
#   1. 截图，不带 HUD，1664x928，按拍停：
#      起飞后悬停（第 45 拍，约 0.75 秒）开、关、再关一遍；转半圈的中途（第 936 拍，15.6 秒，C17 的 turn_15s 的位置）
#      开、关、再关一遍、快门 360 度。另有按帧号停的两张（第 12 个神经帧，开和关）：相机不动、放的是同一张神经帧，
#      背景在各次运行之间逐字节相同，拿来看背景。转半圈带 HUD 的一张（第 250 个神经帧，GPU 那一行有“模”）
#   2. 留图（--dump-beats）：转半圈里第 900 到 930 拍，开、关、再关一遍；匀速巡航里第 540 到 551 拍，开、关、再关一遍。
#      analyze.py 拿它们量拖影和暗条的边，和噪声比；images.py 裁 1:1 的图。PNG 不进 git（分析完删掉）
#   3. 节拍：关和开交替各三遍，832x464，各 14 秒（按墙上的钟走，不加 --flight-fixed-step）
#   4. 模糊在 GPU 上的时间（判据 4）：1664x928 上关和开各 14 秒
#
# 机器要空着（游戏关掉、负载低）。帧率不到 59.98 或者有欠载的运行在 summary.md 里标出来。跑以前看一眼最近的睡眠：
#     pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
#
# 用法：bash run_c20b.sh [输出目录] [步骤 ...]     步骤是 shots（截图和留图）、ab（节拍）、big（时间），不给就是全部，
# 约 8 分钟。最后跑 analyze.py 和 images.py（要 numpy 和 Pillow）。重跑会覆盖，先把它挪开。
# 跑着的时候不要改这个文件：bash 是边读边执行的（12 月 15 日踩过一次，改完最后两遍没跑）。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE}
shift $(( $# > 0 ? 1 : 0 ))
STEPS=" ${*:-all} "                   # 不给步骤就是全部
has() { case "$STEPS" in *" all "*|*" $1 "*) return 0 ;; *) return 1 ;; esac; }
PORT=${PORT:-9021}
mkdir -p "$OUT/images" "$OUT/shots" "$OUT/ab" "$OUT/big" "$OUT/dump"

{
    date
    pmset -g batt
    uptime
    echo "最近的睡眠："
    pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
    echo "最占 CPU 的八个进程（两次采样，取第二次）："
    top -l 2 -s 2 -n 8 -o cpu -stats pid,cpu,command | tail -9
} > "$OUT/machine_state$(date +_%H%M).txt" 2>&1
echo "构建：$(git -C "$ROOT" describe --always --dirty)" > "$OUT/build.txt"

# 一个参数：目录（相对 OUT）；其余是渲染器的参数。不带 HUD
run() {
    local dir=$1
    shift
    mkdir -p "$OUT/$dir"
    echo "${dir}：开始 $(date +%H:%M:%S)"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --fly --script-flight --no-wind --no-hud --headless \
        --buffer-ms 750 --drone --metrics-dir "$OUT/$dir" "$@" > "$OUT/$dir/stdout.txt" 2>&1
    sleep 2
}

# 按帧号停的截图（--duration-s 只是上限）
shot() {
    local name=$1
    local frame=$2
    shift 2
    run "shots/$name" --window 1664x928 --duration-s 14 --until-frame "$frame" --screenshot "$OUT/images/$name.png" "$@"
}

# 按拍停的截图：物理按拍走，存下第 beat 拍，存到就退
beatshot() {
    local name=$1
    local beat=$2
    shift 2
    rm -rf "$OUT/shots/$name/png"
    run "shots/$name" --window 1664x928 --flight-fixed-step --dump-beats "$beat:$beat:$OUT/shots/$name/png" "$@"
    mv "$OUT/shots/$name/png/beat_$(printf '%06d' "$beat").png" "$OUT/images/$name.png"
    rm -rf "$OUT/shots/$name/png"
}

dump() {
    local name=$1
    local range=$2
    shift 2
    rm -rf "$OUT/dump/$name/png"
    run "dump/$name" --window 1664x928 --flight-fixed-step --dump-beats "$range:$OUT/dump/$name/png" "$@"
}

if has shots || has ab || has big; then
    python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" --replay "$ROOT/data/recordings/g1_lake" --replay-timing recorded \
        > "$OUT/mock.log" 2>&1 &
    MOCK=$!
    trap 'kill "$MOCK" 2>/dev/null || true' EXIT
    sleep 2
fi

if has shots; then
    # 1. 截图
    shot hover_blur_12 12
    shot hover_noblur_12 12 --no-motion-blur
    beatshot hover_blur_45 45
    beatshot hover_noblur_45 45 --no-motion-blur
    beatshot hover_noblur2_45 45 --no-motion-blur
    beatshot turn_blur_936 936
    beatshot turn_noblur_936 936 --no-motion-blur
    beatshot turn_noblur2_936 936 --no-motion-blur
    beatshot turn_blur360_936 936 --shutter-deg 360
    mkdir -p "$OUT/shots/turn_hud_250"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --fly --script-flight --no-wind --headless --buffer-ms 750 --drone \
        --window 1664x928 --duration-s 14 --until-frame 250 --screenshot "$OUT/images/turn_hud_250.png" \
        --metrics-dir "$OUT/shots/turn_hud_250" > "$OUT/shots/turn_hud_250/stdout.txt" 2>&1
    sleep 2

    # 2. 留图
    dump turn_blur 900:930
    dump turn_noblur 900:930 --no-motion-blur
    dump turn_noblur2 900:930 --no-motion-blur
    dump cruise_blur 540:552
    dump cruise_noblur 540:552 --no-motion-blur
    dump cruise_noblur2 540:552 --no-motion-blur
fi

if has ab; then
    # 3. 节拍
    for i in 1 2 3; do
        run "ab/noblur_$i" --window 832x464 --duration-s 14 --no-motion-blur
        run "ab/blur_$i" --window 832x464 --duration-s 14
    done
fi

if has big; then
    # 4. 1664x928 上模糊的时间
    run big/noblur_1664 --window 1664x928 --duration-s 14 --no-motion-blur
    run big/blur_1664 --window 1664x928 --duration-s 14
fi

if has shots; then
    python3 "$HERE/analyze.py" "$OUT"
    python3 "$HERE/images.py" "$OUT"
fi
