#!/usr/bin/env bash
# G3 的第 5 步的离屏那一遍：补丁开着走桥接，连续 5 分钟，从第一个神经帧上屏 290 秒以后转 20 度（R1 没量的
# “开了 4 分钟再转向”），留最后 10 秒的图（第 17340 到 17940 拍）。清单是 docs/sessions/G3-位姿与稳定.md。
#
# 按键是 --script-keys（照 lingbot play 的脚本：每 2.5 秒按 0.4 秒 W），离屏没有鼠标，转向只有脚本的那一次。
# 链路要吃得下桥接的码率（长城这一幕质量 75 是 1.56 MB/s，见 link_tests.txt 和 jpeg_sizes.txt）；吃不下时桥接
# 的发送队列超过 24 帧就丢块，欠载全是网络。要换质量就改 pod 上桥接的 --jpeg-quality，两边一起记。
#
# 用法：PORT=9100 DUMP=/tmp/g3_5min/<名字> bash run_5min.sh [仓库根目录] <名字>
# 指标写进 headless5min_<名字>/，每遍约 5 分 10 秒。留图的目录里已经有上一次的留图时渲染器会报错：重跑换一个名字。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
NAME=$2
PORT=${PORT:-9000}
DUMP=${DUMP:-/tmp/g3_5min/$NAME}
RENDERER=$ROOT/renderer/build/penelopeia_renderer
OUT=$HERE/headless5min_$NAME
[ -n "$NAME" ] || { echo "要给一个名字" >&2; exit 2; }
mkdir -p "$HERE/jobs" "$(dirname "$DUMP")"

{ date "+开始 %H:%M:%S"
  "$RENDERER" --port "$PORT" --poses --buffer-ms 750 --source engine --session "G3_5min_headless_$NAME" \
      --headless --script-keys --script-look 20 --script-look-delay 290 --warp-max-deg 25 --duration-s 300 --no-hud \
      --dump-beats "17340:17940:$DUMP" --metrics-dir "$OUT"
  echo "renderer exit $?"
  date "+结束 %H:%M:%S"; } > "$HERE/jobs/headless5min_$NAME.log" 2>&1

python3 "$HERE/analyze_turn.py" "$OUT" --dump "$DUMP" --sheet > "$OUT/analysis.txt"
python3 "$HERE/pose_gain.py" "$OUT" --dump "$DUMP" --axis yaw > "$OUT/pose_gain.txt" 2>&1
python3 - "$DUMP" "$OUT" <<'EOF'
import glob, os, sys
from PIL import Image
dump, out = sys.argv[1], sys.argv[2]
for png in glob.glob(os.path.join(dump, "catchup_*.png")):
    Image.open(png).convert("RGB").save(os.path.join(out, os.path.basename(png)[:-4] + ".jpg"), quality=92)
    os.remove(png)
EOF
cp "$DUMP/turn_summary.json" "$OUT/"
grep -h '^渲染：\|^播放：\|^相机：\|^重投影：\|^留图：' "$HERE/jobs/headless5min_$NAME.log" | cut -c1-200
grep '^转向\|^接上\|^判定' "$OUT/analysis.txt"
cat "$OUT/pose_gain.txt" | grep -v Warning
