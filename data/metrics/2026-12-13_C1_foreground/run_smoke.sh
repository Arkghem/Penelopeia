#!/usr/bin/env bash
# C1 前景层的冒烟（2026-12-13）：渲染器的主循环对着假桥接跑，只看跑不跑得通，以及节拍和欠载跟信标有没有关系。
# 不读 GPU 的时间（本机不量，见 AGENTS.md 的操作规则）。机器空着时约两分钟。
#
# 全是离屏：--headless 写在 LOOK 里，每一遍都带。窗口模式下脚本转向不起作用，窗口被挡住的拍也不出帧，
# 12 月 13 日漏过一次，那一遍的数不能用。
#
# 机器要空着。开着的游戏、别的占 GPU 的程序会让系统压后台进程的定时器，节拍掉到 18 到 19 帧/秒，那一遍的节拍和
# 欠载不能读（12 月 9 日、12 月 13 日各遇到一次）。脚本在每一遍的输出末尾和终端上标出来，数照旧落盘。
#
# 用法：bash run_smoke.sh [仓库根目录]
#   OUT=<目录>   输出写到哪里，默认是本脚本所在的目录。重跑以前先指到别的目录，别把能用的那一遍盖掉。
# 产物：<OUT>/mock_smoke.txt、mock_plain_validate*.txt、replay_lake*.txt、images/ 下的截图，smoke/ 下的六遍

set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
OUT=${OUT:-$HERE}
RENDERER=$ROOT/renderer/build/penelopeia_renderer
PORT=${PORT:-9011}
KK=/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json
METRICS=/tmp/penelopeia_c1
mkdir -p "$OUT/smoke" "$OUT/images" "$METRICS"

BEACONS=(--beacon -8,0,25 --beacon 10,0,40 --beacon 0,0,60)
LAKE_BEACONS=(--beacon -5,4,16 --beacon 4,4,24 --beacon 12,4,38)
LOOK=(--poses --script-look 10 --script-look-delay 2 --headless --buffer-ms 750)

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

BUSY=0
# run <名字> <输出文件> <渲染器的参数…>
run() {
    local name=$1 out=$2
    shift 2
    local status=0
    "$RENDERER" --port "$PORT" "${LOOK[@]}" "$@" --session "C1_$name" --metrics-dir "$METRICS/$name" > "$out" 2>&1 || status=$?
    echo "renderer exit $status" >> "$out"
    local fps
    fps=$(grep -o '平均 [0-9.]* 帧/秒' "$out" | head -1 | cut -d' ' -f2)
    if [ "$fps" != "60.0" ]; then
        BUSY=1
        echo "节拍 $fps 帧/秒：不是 60.0，机器不空，这一遍的节拍和欠载不要读" >> "$out"
    fi
    printf '%s: ' "$name"
    grep -h '^离屏\|^渲染：\|^播放：\|^相机：\|^重投影：' "$out" \
        | sed 's/离屏：/离屏 /; s/渲染：/渲染 /; s/播放：/播放 /; s/相机：上屏的帧到玩家相机的/相机 /; s/重投影：开.*/重投影 开/' \
        | tr '\n' ' ' | sed 's/；挡住.*播放/；播放/; s/跳过.*相机/；相机/; s/（[0-9]* 个神经帧）重投影/；重投影/; s/，B8G8R8A8Srgb//'
    echo
    [ "$status" -eq 0 ] || { echo "渲染器退出码 $status，见 $out"; exit 1; }
}

start_mock
for i in 1 2 3; do
    run "beacons_$i" "$OUT/smoke/beacons_$i.txt" --duration-s 8 "${BEACONS[@]}"
    run "plain_$i" "$OUT/smoke/plain_$i.txt" --duration-s 8
done
run mock_smoke "$OUT/mock_smoke.txt" --duration-s 8 --validate "${BEACONS[@]}" --screenshot "$OUT/images/mock_smoke.png"
# 不带信标：合成通道不带深度附件，和加前景以前是同一条路。两个运行时都开着验证层跑一遍
run plain_validate "$OUT/mock_plain_validate.txt" --duration-s 8 --validate
VK_ICD_FILENAMES=$KK run plain_validate_kk "$OUT/mock_plain_validate_kk.txt" --duration-s 8 --validate
stop_mock

if [ -d "$ROOT/data/recordings/g1_lake/frames" ]; then
    # 回放真帧，按录制的节奏。转向中间停一张（3.3 秒），流跟上以后再停一张（8 秒）
    start_mock --replay "$ROOT/data/recordings/g1_lake" --replay-timing recorded
    run replay_lake "$OUT/replay_lake.txt" --duration-s 8 --validate "${LAKE_BEACONS[@]}" \
        --screenshot "$OUT/images/replay_lake.png"
    run replay_lake_turn "$OUT/replay_lake_turn.txt" --duration-s 3.3 "${LAKE_BEACONS[@]}" \
        --screenshot "$OUT/images/replay_lake_turn.png"
else
    echo "没有 $ROOT/data/recordings/g1_lake/frames，回放的两遍跳过"
fi

echo "验证层的信息条数（带 --validate 的输出里 VUID 或 Validation 出现的次数）："
grep -c 'VUID\|Validation' "$OUT"/mock_smoke.txt "$OUT"/mock_plain_validate*.txt "$OUT"/replay_lake.txt 2>/dev/null || true
if [ "$BUSY" -ne 0 ]; then
    echo "有节拍不是 60.0 帧/秒的运行：机器不空，节拍和欠载不要读，等机器空了重跑。"
fi
