#!/usr/bin/env bash
# C21 的数据：溶解噪声。假桥接回放湖的录制（data/recordings/g1_lake，录制节奏；量覆盖率的那一遍用测试卡，背景是平的色块），
# 脚本飞行，风关着，模型是默认的 Inspire 2（assets/drone/inspire2.glb，不进 git），后处理默认开，溶解噪声默认开（强度 0.5）。
#
# 留图的每一拍有三张（物理按拍走 --flight-fixed-step）：上屏的那张（开）、不做溶解的（--dump-ab-no-dissolve，_off）、不画无人机的
# （--dump-ab-no-drone，_bg）。_off 对 _bg 是无人机的剪影；上屏的那张里和 _bg 对得上的像素就是丢掉了的片元。
#   1. shots：湖的录制上起飞后悬停（第 45 拍）和转半圈的中途（第 936 拍）各一拍；不画桨和桨盘的悬停（--no-props，只看机体）；
#      测试卡上悬停（第 45 拍）；
#      另外强度 0.25、0.75、1.0 各一张悬停（只有上屏的那张，给人看）
#   2. seq：湖的录制上悬停里第 40 到 64 拍，看图案是不是只在换神经帧的时候变
#   3. ab：关（--dissolve 0）和开交替各三遍，832x464，各 14 秒（节拍）
#   4. big：1664x928 上关和开各 14 秒
#
# 机器要空着（游戏关掉、负载低）。帧率不到 59.98 或者有欠载的运行在 summary.md 里标出来。跑以前看一眼最近的睡眠：
#     pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
#
# 用法：bash run_c21.sh [输出目录] [步骤 ...]     步骤是 shots、seq、ab、big，不给就是全部，约 7 分钟。最后跑 analyze.py 和
# images.py（要 numpy 和 Pillow）。重跑会覆盖，先把它挪开。PNG 不进 git（分析完由 analyze.py 之外的步骤删掉）。
# 跑着的时候不要改这个文件：bash 是边读边执行的（12 月 15 日踩过一次）。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE}
shift $(( $# > 0 ? 1 : 0 ))
STEPS=" ${*:-all} "
has() { case "$STEPS" in *" all "*|*" $1 "*) return 0 ;; *) return 1 ;; esac; }
PORT=${PORT:-9031}
mkdir -p "$OUT/images" "$OUT/shots" "$OUT/ab" "$OUT/big" "$OUT/dump" "$OUT/strength"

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

# 假桥接每一遍自己起一个、跑完就停（共用一个的话后连上的从流的中间开始收）
RUN_MOCK=lake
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

AB="--dump-ab-no-dissolve --dump-ab-no-drone"
pad() { printf '%06d' "$1"; }

# 按拍停的一拍，三张：上屏的、不做溶解的、不画无人机的，挪到 images/ 下
beatshot3() {
    local name=$1
    local beat=$2
    shift 2
    rm -rf "$OUT/shots/$name/png"
    run "shots/$name" --window 1664x928 --flight-fixed-step $AB --dump-beats "$beat:$beat:$OUT/shots/$name/png" "$@"
    local base="$OUT/shots/$name/png/beat_$(pad "$beat")"
    mv "$base.png" "$OUT/images/$name.png"
    mv "${base}_off.png" "$OUT/images/${name}_off.png"
    mv "${base}_bg.png" "$OUT/images/${name}_bg.png"
    mv "$OUT/shots/$name/png/beats.csv" "$OUT/shots/$name/beats.csv"      # 拍号对 client_frames.csv 的行号要用它
    rm -rf "$OUT/shots/$name/png"
}

# 只换强度的一张悬停
strength() {
    local name=$1
    local value=$2
    local beat=$3
    rm -rf "$OUT/strength/$name/png"
    run "strength/$name" --window 1664x928 --flight-fixed-step --dissolve "$value" --dump-beats "$beat:$beat:$OUT/strength/$name/png"
    mv "$OUT/strength/$name/png/beat_$(pad "$beat").png" "$OUT/images/$name.png"
    mv "$OUT/strength/$name/png/beats.csv" "$OUT/strength/$name/beats.csv"
    rm -rf "$OUT/strength/$name/png"
}

# 留图：第 first 到 last 拍，每拍三张
dump() {
    local name=$1
    local range=$2
    rm -rf "$OUT/dump/$name/png"
    run "dump/$name" --window 1664x928 --flight-fixed-step $AB --dump-beats "$range:$OUT/dump/$name/png"
    mv "$OUT/dump/$name/png/beats.csv" "$OUT/dump/$name/beats.csv"
}

if has shots; then
    beatshot3 hover_45 45
    beatshot3 turn_936 936
    beatshot3 body_hover_45 45 --no-props
    RUN_MOCK=card
    beatshot3 card_hover_45 45
    RUN_MOCK=lake
    strength s025 0.25 45
    strength s075 0.75 45
    strength s100 1.0 45
fi

if has seq; then
    dump seq 40:64
fi

if has ab; then
    for i in 1 2 3; do
        run "ab/off_$i" --window 832x464 --duration-s 14 --dissolve 0
        run "ab/on_$i" --window 832x464 --duration-s 14
    done
fi

if has big; then
    run big/off_1664 --window 1664x928 --duration-s 14 --dissolve 0
    run big/on_1664 --window 1664x928 --duration-s 14
fi

if has shots || has seq; then
    python3 "$HERE/analyze.py" "$OUT"
fi
if has shots; then
    python3 "$HERE/images.py" "$OUT"
fi
