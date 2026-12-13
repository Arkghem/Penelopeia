#!/usr/bin/env bash
# 留图拖不拖慢节拍（2026-12-13）：同一套参数，带不带 --dump-beats 交替着各跑四遍，比节拍和欠载。
# 测试卡和 g1_lake 的回放各四对。只是核对这件工具自己不碍事，不是性能数字（本机不量 GPU 的时间，见 AGENTS.md）。
#
# 用法：bash run_ab.sh [仓库根目录]      约 4 分钟。
#   OUT=<目录>   输出写到哪里，默认是本脚本所在的目录下的 ab/。重跑以前先指到别的目录
# 参数照 G3 第 6 步的命令（docs/sessions/G3-位姿与稳定.md）：每遍 14 秒，转 20 度，第一个神经帧上屏 4 秒以后开始，
# 重投影一拍最多 25 度；留图的那一遍留第 200 到 420 拍，一共 221 拍。带 --no-hud（HUD 每拍都在变，PSNR 里全是 HUD）。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
OUT=${OUT:-$HERE/ab}
PORT=${PORT:-9015}
RENDERER=$ROOT/renderer/build/penelopeia_renderer
METRICS=/tmp/penelopeia_dump_ab
mkdir -p "$OUT" "$METRICS"

LOOK=(--poses --script-look 20 --script-look-delay 4 --warp-max-deg 25 --headless --buffer-ms 750 --no-hud
      --window 832x464 --duration-s 14)
MOCK=

start_mock() {
    python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" "$@" > "$METRICS/mock.log" 2>&1 &
    MOCK=$!
    sleep 2
}
stop_mock() {
    if [ -n "$MOCK" ]; then
        kill "$MOCK" 2>/dev/null || true
        wait "$MOCK" 2>/dev/null || true
        MOCK=
    fi
}
trap stop_mock EXIT

# run <名字> [渲染器的参数…]
run() {
    local name=$1
    shift
    rm -rf "$METRICS/$name"
    local status=0
    "$RENDERER" --port "$PORT" "${LOOK[@]}" --session "DB_$name" --metrics-dir "$METRICS/$name" "$@" \
        > "$OUT/$name.txt" 2>&1 || status=$?
    echo "renderer exit $status" >> "$OUT/$name.txt"
    cp "$METRICS/$name/client_session.csv" "$OUT/$name.session.csv"
    printf '%s: ' "$name"
    grep -h '^渲染：\|^播放：\|^留图：' "$OUT/$name.txt" | sed 's/渲染：/渲染 /; s/播放：/播放 /; s/留图：/留图 /' | cut -c1-190 | tr '\n' '|'
    echo
    [ "$status" -eq 0 ] || { echo "渲染器退出码 $status，见 $OUT/$name.txt"; exit 1; }
}
# pair <帧源的名字> <留图的目录>
pair() {
    local source=$1 dumps=$2
    for i in 1 2 3 4; do
        run "${source}_plain_$i"
        rm -rf "$dumps/card_$i" "$dumps/lake_$i"
        run "${source}_dump_$i" --dump-beats "200:420:$dumps/${source}_$i"
    done
}

start_mock
pair card "$METRICS/dumps"
stop_mock
if [ -d "$ROOT/data/recordings/g1_lake/frames" ]; then
    start_mock --replay "$ROOT/data/recordings/g1_lake" --replay-timing recorded
    pair lake "$METRICS/dumps"
else
    echo "没有 $ROOT/data/recordings/g1_lake/frames，回放的四对跳过"
fi
echo "留的图在 $METRICS/dumps/<名字>/beat_*.png（不进 git）。汇总：python3 $HERE/ab_summary.py $OUT"
