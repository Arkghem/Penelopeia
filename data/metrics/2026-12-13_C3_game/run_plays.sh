#!/usr/bin/env bash
# C3 游戏（梦里的测绘）接进渲染器以后的脚本运行（2026-12-13）：--autoplay 替玩家把整局跑一遍，对着假桥接，
# 只看结局、记录和画面对不对。不读 GPU 的时间（本机不量，见 AGENTS.md 的操作规则）。机器空着时约四分钟。
#
# 全是离屏：--headless 写在 BASE 里，每一遍都带。
# 机器要空着。fps_mean 不到 55 的那一遍，输出末尾有标记行，那一遍的节拍和欠载不要读；60.0 上下差一点是短运行的
# 量化（预热以后能量的时间短）。
#
# 用法：bash run_plays.sh [仓库根目录]
#   OUT=<目录>   输出写到哪里，默认是本脚本所在的目录。重跑以前先指到别的目录，别把能用的那一遍盖掉。
# 产物：<OUT>/<名字>.txt（渲染器的输出）、<OUT>/<名字>/game_session.csv 和 client_session.csv、
#       <OUT>/images/ 下的截图（渲染器出的是 PNG，存成 JPEG）

set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
OUT=${OUT:-$HERE}
RENDERER=$ROOT/renderer/build/penelopeia_renderer
PORT=${PORT:-9012}
KK=/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json
TMP=/tmp/penelopeia_c3
mkdir -p "$OUT/images" "$TMP"

GAME=(--game --headless --window 1664x928 --buffer-ms 750)      # 不带 --seed：每一局的种子随机
SEEDED=(--seed 1)                                            # 种子 1 的布局：甲 (6.0, 22.1)、乙 (42.4, −5.0)、丙 (−19.3, 26.5)
PLAY=(--autoplay --duration-s 170)
LAKE="$ROOT/data/recordings/g1_lake"

MOCK=
start_mock() {
    python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" "$@" > "$TMP/mock.log" 2>&1 &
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
# run <名字> <渲染器的参数…>。指标直接写进 <OUT>/<名字>/，只留 game_session.csv 和 client_session.csv
run() {
    local name=$1
    shift
    local out="$OUT/$name.txt" status=0
    "$RENDERER" --port "$PORT" "${GAME[@]}" "$@" --session "C3_$name" --metrics-dir "$OUT/$name" > "$out" 2>&1 || status=$?
    echo "renderer exit $status" >> "$out"
    # 逐帧的 CSV 太大，不进 git。留下欠载重复的段（从第一拍起几秒开始、到几秒、几拍），写成 underruns.txt
    python3 - "$OUT/$name" <<'EOF2' > "$OUT/$name/underruns.txt"
import csv, os, sys
rows = list(csv.DictReader(open(os.path.join(sys.argv[1], "client_frames.csv"), newline="")))
t0 = int(rows[0]["t_submit_ns"])
groups = []
for r in rows:
    if r["repeated"] != "1":
        continue
    t = (int(r["t_submit_ns"]) - t0) / 1e9
    if groups and t - groups[-1][1] < 0.5:
        groups[-1][1] = t
        groups[-1][2] += 1
    else:
        groups.append([t, t, 1])
print("起秒 止秒 拍数")
for a, b, c in groups:
    print(f"{a:.2f} {b:.2f} {c}")
EOF2
    rm -f "$OUT/$name/client_frames.csv" "$OUT/$name/engine_chunks.csv"
    # 节拍取会话 CSV 里预热以后的 fps_mean（表里写的就是它）。退出汇总里的“平均”把第一拍之前的那十几毫秒算在
    # 分母里，几秒钟的短运行会读成 59.9，机器空着时也是
    local fps
    fps=$(python3 -c 'import csv,sys; print(list(csv.DictReader(open(sys.argv[1], newline="")))[0]["fps_mean"])' \
        "$OUT/$name/client_session.csv" 2>/dev/null) || fps=""
    if [ -z "$fps" ]; then
        fps=$(grep -o '平均 [0-9.]* 帧/秒' "$out" | head -1 | cut -d' ' -f2)
    fi
    # 机器空着时 fps_mean 在 60.0 上下差几个百分点的一成（几秒钟的短运行差得多一点：预热以后能量的时间短，
    # 差一拍就是 0.07 帧/秒）；被压低时实测是 18 到 33。所以不到 55 才算机器不空
    if awk -v f="$fps" 'BEGIN { exit !(f < 55.0) }'; then
        BUSY=1
        echo "节拍 $fps 帧/秒：不到 55，机器不空，这一遍的节拍和欠载不要读" >> "$out"
    fi
    printf '%s: ' "$name"
    grep -h '^游戏：最后\|^游戏：第 .* 局开始' "$out" | sed 's/游戏：最后的一局/结局/; s/，信标在地图上.*//' | tr '\n' ' '
    grep -h '^渲染：' "$out" | sed 's/渲染：//' | tr '\n' ' '
    printf '欠载重复的段（起 止 拍）：%s\n' "$(tail -n +2 "$OUT/$name/underruns.txt" | tr '\n' ';')"
    [ "$status" -eq 0 ] || { echo "渲染器退出码 $status，见 $out"; exit 1; }
}

# 截图：渲染器出 PNG，存成 JPEG（这些图只用来看，不量像素）
shot() {
    python3 - "$1" "$2" <<'EOF'
import sys
from PIL import Image
Image.open(sys.argv[1]).convert("RGB").save(sys.argv[2], quality=90)
EOF
}

if [ -d "$LAKE/frames" ]; then
    start_mock --replay "$LAKE" --replay-timing recorded
    run win_lake "${SEEDED[@]}" "${PLAY[@]}" --screenshot "$TMP/win_lake.png"
    shot "$TMP/win_lake.png" "$OUT/images/win_lake.jpg"
    run lost_lake "${SEEDED[@]}" --autoplay --time-limit 12 --screenshot "$TMP/lost_lake.png"
    shot "$TMP/lost_lake.png" "$OUT/images/lost_lake.jpg"
    # 不用脚本，站着不动：6 秒的限时一到就输
    run still_lake "${SEEDED[@]}" --time-limit 6 --duration-s 9 --screenshot "$TMP/still_lake.png"
    shot "$TMP/still_lake.png" "$OUT/images/still_lake.jpg"
    # 走近第一个信标（约 2 秒），信标显形、信号计涨上来
    run near_lake "${SEEDED[@]}" --autoplay --duration-s 3.6 --screenshot "$TMP/near_lake.png"
    shot "$TMP/near_lake.png" "$OUT/images/near_lake.jpg"
    # 甲定位以后的下一拍前后（6.9 秒）：信标变绿，面板上是“信标 1/3”
    run fixed_lake "${SEEDED[@]}" --autoplay --duration-s 6.9 --screenshot "$TMP/fixed_lake.png"
    shot "$TMP/fixed_lake.png" "$OUT/images/fixed_lake.jpg"
    run validate_lake "${SEEDED[@]}" --autoplay --validate --duration-s 20
    stop_mock
    # 不给种子：每一局随机。--script-reset 和按 R 走同一条路
    start_mock
    run reset_card --autoplay --script-reset 8 --duration-s 12
    # 假桥接照引擎的节奏每 361 帧重开一轮（约 22 秒）
    stop_mock
    start_mock --rollout-frames 361
    run restart_card --autoplay --duration-s 52
    stop_mock
    start_mock --replay "$LAKE" --replay-timing recorded
    VK_ICD_FILENAMES=$KK run validate_kk --autoplay --validate --duration-s 20
    stop_mock
else
    echo "没有 $LAKE/frames：回放的几遍跳过"
    start_mock
    run win_card "${SEEDED[@]}" "${PLAY[@]}" --screenshot "$TMP/win_card.png"
    shot "$TMP/win_card.png" "$OUT/images/win_card.jpg"
    run lost_card "${SEEDED[@]}" --autoplay --time-limit 12 --screenshot "$TMP/lost_card.png"
    shot "$TMP/lost_card.png" "$OUT/images/lost_card.jpg"
    run validate_card "${SEEDED[@]}" --autoplay --validate --duration-s 20
    run reset_card --autoplay --script-reset 8 --duration-s 12
    stop_mock
fi

echo "验证层的信息条数（带 --validate 的输出里 VUID 或 Validation 出现的次数）："
grep -c 'VUID\|Validation' "$OUT"/validate_*.txt 2>/dev/null || true
if [ "$BUSY" -ne 0 ]; then
    echo "有节拍不是 60.0 帧/秒的运行：机器不空，节拍和欠载不要读，等机器空了重跑。"
fi
