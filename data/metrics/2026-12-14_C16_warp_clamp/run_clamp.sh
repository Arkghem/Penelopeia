#!/usr/bin/env bash
# C16：重投影的钳制取几个值，对着假桥接的回放（湖的录制，回显客户端的位姿）各跑一遍转向，量条纹、留 1:1 的图。
# 清单是 docs/sessions/C15-C16-插值位姿与钳制.md 的 C16 那一节。画面是录制的，不随位姿转，重投影照样转它：出画的条纹只和角度有关，
# 和画面内容无关，所以在假桥接上量就够了；真模型的那些转向（C15、G3）拿来算钳制的账（clamp_tradeoff.py）。
#
# 用法：bash run_clamp.sh [仓库根目录]              自己起假桥接（PORT，默认 9300），跑完关掉
# 每个钳制值一遍：从第一个神经帧上屏 3 秒以后右转 20 度，9 秒，--no-hud，留第 150 到 400 拍。
# 进 git 的是逐拍的指标、表和 1:1 的 JPEG；留图的 PNG 在 /tmp/c16_clamp/ 下，不进 git。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
PORT=${PORT:-9300}
DUMPS=${DUMPS:-/tmp/c16_clamp}
RENDERER=$ROOT/renderer/build/penelopeia_renderer
CLAMPS=${CLAMPS:-"5 8 10 15 25"}
mkdir -p "$HERE/jobs" "$DUMPS" "$HERE/images"

python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" --replay "$ROOT/data/recordings/g1_lake" --replay-timing recorded \
    > "$HERE/jobs/mock_bridge.log" 2>&1 &
MOCK=$!
trap 'kill "$MOCK" 2>/dev/null || true' EXIT
sleep 2

for c in $CLAMPS; do
    rm -rf "$DUMPS/$c"
    "$RENDERER" --port "$PORT" --poses --buffer-ms 750 --source mock --session "C16_clamp_$c" \
        --headless --script-look 20 --script-look-delay 3 --warp-max-deg "$c" --duration-s 9 --no-hud \
        --dump-beats "150:400:$DUMPS/$c" --metrics-dir "$HERE/turn_c$c" > "$HERE/jobs/turn_c$c.log" 2>&1
    cp "$DUMPS/$c/beats.csv" "$HERE/turn_c$c/beats.csv"
    printf '钳 %s 度: ' "$c"
    grep -h '^渲染：\|^播放：\|^重投影：[0-9]' "$HERE/jobs/turn_c$c.log" | sed 's/渲染：/渲染 /; s/播放：/播放 /; s/重投影：/重投影 /' | cut -c1-150 | tr '\n' '|'
    echo
done

python3 "$HERE/clamp_images.py" "$DUMPS"
