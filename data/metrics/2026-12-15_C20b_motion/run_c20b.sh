#!/usr/bin/env bash
# C20 后半的数据：动态模糊。假桥接（留图对着测试卡和湖的录制 data/recordings/g1_lake，节拍和时间对着湖的录制），脚本飞行，
# 风关着，模型是默认的 Inspire 2（assets/drone/inspire2.glb，不进 git），后处理默认开。
#
# 截图和留图都加 --flight-fixed-step（物理按拍走，每拍正好 1/60 秒）并按拍停（--dump-beats）；带不带模糊的两张在同一遍里
# 留（--dump-ab-no-motion-blur：留图的拍先画一遍、读回来，再画一遍不做模糊的，存成 beat_NNNNNN_off.png）：同一拍、同一张
# 神经帧、同一个物理状态，只差这一个开关。跨运行比不行：节拍器每拍放哪张神经帧两次运行会差十几张（机器越忙差得越多）。
# 假桥接每一遍自己起一个。
#   1. 按拍停的截图，不带 HUD，1664x928：起飞后悬停（第 45 拍，0.75 秒）和转半圈的中途（第 936 拍，15.6 秒，C17 的
#      turn_15s 的位置）各一遍，每遍有开和关两张；快门 360 度的一张（第 936 拍）。转半圈带 HUD 的一张（按帧号停在第 250
#      个神经帧，GPU 那一行有“模”；机器不空时 --until-frame 停在哪一张上不准，只拿来看 HUD）
#   2. 留图：对着测试卡，转半圈里第 900 到 930 拍、匀速巡航里第 540 到 552 拍；对着湖的录制，转半圈里第 900 到 930 拍。
#      每拍开和关两张。analyze.py 量两张的差和暗条的边，images.py 裁 1:1 的图。PNG 不进 git（分析完删掉）
#   3. 节拍：关和开交替各三遍，832x464，各 14 秒（按墙上的钟走，不加 --flight-fixed-step；对着湖的录制）
#   4. 模糊在 GPU 上的时间（判据 4）：1664x928 上关和开各 14 秒（对着湖的录制）
#
# 机器要空着（游戏关掉、负载低）。帧率不到 59.98 或者有欠载的运行在 summary.md 里标出来。跑以前看一眼最近的睡眠：
#     pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
#
# 用法：bash run_c20b.sh [输出目录] [步骤 ...]     步骤是 shots（截图和留图）、ab（节拍）、big（时间），不给就是全部，
# 约 9 分钟。最后跑 analyze.py 和 images.py（要 numpy 和 Pillow）。重跑会覆盖，先把它挪开。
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

# 假桥接每一遍自己起一个、跑完就停：每一遍都从流的第一块开始收（共用一个的话后连上的从流的中间开始收）。留图对着测试卡
# （832x464，16 帧/秒）或者湖的录制（录制节奏），节拍和时间对着湖的录制
RUN_MOCK=card
start_mock() {
    local dir=$1
    if [ "$RUN_MOCK" = card ]; then
        python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" > "$OUT/$dir/mock.log" 2>&1 &
    else
        python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" --replay "$ROOT/data/recordings/g1_lake" --replay-timing recorded \
            > "$OUT/$dir/mock.log" 2>&1 &
    fi
    MOCK=$!
    trap 'kill "${MOCK:-}" 2>/dev/null || true' EXIT
    sleep 2
}

stop_mock() {
    kill "$MOCK" 2>/dev/null || true
    wait "$MOCK" 2>/dev/null || true
    MOCK=""
}

# 一个参数：目录（相对 OUT）；其余是渲染器的参数。不带 HUD
run() {
    local dir=$1
    shift
    mkdir -p "$OUT/$dir"
    echo "${dir}：开始 $(date +%H:%M:%S)"
    start_mock "$dir"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --fly --script-flight --no-wind --no-hud --headless \
        --buffer-ms 750 --drone --metrics-dir "$OUT/$dir" "$@" > "$OUT/$dir/stdout.txt" 2>&1
    stop_mock
    sleep 1
}

# 按拍停的截图：物理按拍走，存下第 beat 拍（开和关两张），存到就退
beatshot() {
    local name=$1
    local beat=$2
    shift 2
    rm -rf "$OUT/shots/$name/png"
    run "shots/$name" --window 1664x928 --flight-fixed-step --dump-ab-no-motion-blur --dump-beats "$beat:$beat:$OUT/shots/$name/png" "$@"
    mv "$OUT/shots/$name/png/beat_$(printf '%06d' "$beat").png" "$OUT/images/$name.png"
    mv "$OUT/shots/$name/png/beat_$(printf '%06d' "$beat")_off.png" "$OUT/images/${name}_off.png"
    mv "$OUT/shots/$name/png/beats.csv" "$OUT/shots/$name/beats.csv"      # 拍号对 client_frames.csv 的行号要用它
    rm -rf "$OUT/shots/$name/png"
}

# 留图：第 first 到 last 拍，每拍开和关两张
dump() {
    local name=$1
    local range=$2
    shift 2
    rm -rf "$OUT/dump/$name/png"
    run "dump/$name" --window 1664x928 --flight-fixed-step --dump-ab-no-motion-blur --dump-beats "$range:$OUT/dump/$name/png" "$@"
    mv "$OUT/dump/$name/png/beats.csv" "$OUT/dump/$name/beats.csv"        # 拍号对 client_frames.csv 的行号要用它
}

if has shots; then
    RUN_MOCK=card
    # 1. 截图
    beatshot hover_45 45
    beatshot turn_936 936
    beatshot turn360_936 936 --shutter-deg 360
    mkdir -p "$OUT/shots/turn_hud_250"
    start_mock shots/turn_hud_250
    "$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --fly --script-flight --no-wind --headless --buffer-ms 750 --drone \
        --window 1664x928 --duration-s 14 --until-frame 250 --screenshot "$OUT/images/turn_hud_250.png" \
        --metrics-dir "$OUT/shots/turn_hud_250" > "$OUT/shots/turn_hud_250/stdout.txt" 2>&1
    stop_mock
    sleep 1

    # 2. 留图
    dump card_turn 900:930
    dump card_cruise 540:552
    RUN_MOCK=lake
    dump lake_turn 900:930
fi

if has ab; then
    RUN_MOCK=lake
    # 3. 节拍
    for i in 1 2 3; do
        run "ab/noblur_$i" --window 832x464 --duration-s 14 --no-motion-blur
        run "ab/blur_$i" --window 832x464 --duration-s 14
    done
fi

if has big; then
    RUN_MOCK=lake
    # 4. 1664x928 上模糊的时间
    run big/noblur_1664 --window 1664x928 --duration-s 14 --no-motion-blur
    run big/blur_1664 --window 1664x928 --duration-s 14
fi

if has shots; then
    python3 "$HERE/analyze.py" "$OUT"
    python3 "$HERE/images.py" "$OUT"
fi
