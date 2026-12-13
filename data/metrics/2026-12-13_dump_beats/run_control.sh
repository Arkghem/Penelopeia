#!/usr/bin/env bash
# 分析脚本的阴性对照（2026-12-13）：拿 g1_lake 的回放走一遍 G3 第 6 步的命令（docs/sessions/G3-位姿与稳定.md），
# 再用 analyze_turn.py 分析。回放的画面不随位姿转：接上那一拍重投影放开，画面跳回去，脚本应该判“不合规”。
# 这是查工具，不是真模型的数据。留图留在 /tmp 里不进 git，进 git 的是逐拍的指标、分析结果和给人看的拼图。
#
# 用法：bash run_control.sh [仓库根目录]     约 20 秒。重跑会覆盖 control/，先把它挪开
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
OUT=${OUT:-$HERE/control}
PORT=${PORT:-9016}
METRICS=/tmp/penelopeia_dump_control
rm -rf "$METRICS"
mkdir -p "$OUT" "$METRICS"

python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" --replay "$ROOT/data/recordings/g1_lake" --replay-timing recorded \
    > "$METRICS/mock.log" 2>&1 &
MOCK=$!
trap 'kill "$MOCK" 2>/dev/null || true' EXIT
sleep 2
status=0
"$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --poses --buffer-ms 750 --source mock --session dump_control \
    --headless --script-look 20 --script-look-delay 4 --warp-max-deg 25 --duration-s 14 --no-hud \
    --dump-beats "200:420:$METRICS/beats" --metrics-dir "$OUT/turn" > "$OUT/turn.txt" 2>&1 || status=$?
echo "renderer exit $status" >> "$OUT/turn.txt"
kill "$MOCK" 2>/dev/null || true
[ "$status" -eq 0 ] || { echo "渲染器退出码 $status，见 $OUT/turn.txt"; exit 1; }

python3 "$ROOT/data/metrics/2026-12-15_G3/analyze_turn.py" "$OUT/turn" --dump "$METRICS/beats" --sheet > "$OUT/analysis.txt"
cp "$METRICS/beats/psnr.csv" "$METRICS/beats/turn_summary.json" "$METRICS/beats"/catchup_*.png "$OUT/"
grep -h '^渲染：\|^播放：\|^相机：\|^重投影：\|^留图：\|^截图' "$OUT/turn.txt" > "$OUT/summary_lines.txt"
{ date "+%Y-%m-%d %H:%M:%S"; pmset -g batt | tail -1; uptime; } > "$OUT/machine_state.txt"
cat "$OUT/analysis.txt"
echo "留的图在 $METRICS/beats/beat_*.png（不进 git）"
