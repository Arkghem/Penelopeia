#!/usr/bin/env bash
# G3 的第 6 步：离屏的脚本转向，留图，分析。清单是 docs/sessions/G3-位姿与稳定.md。
# 桥接在 pod 上已经起好（补丁开着，一轮 4093 帧，长城，客户端按键），Mac 上的隧道把本机的 PORT 接到 pod 的 9000。
# 每遍 14 秒：从第一个神经帧上屏 4 秒以后开始转，重投影一拍最多 25 度，留第 200 到 420 拍，--no-hud。
# 三遍偏航（转 20 度；引擎同一个种子也不逐位可重复，三遍用来看方向）、一遍俯仰（往下 15 度）。
#
# 用法：PORT=9100 bash run_turns.sh [仓库根目录] [名字…]      名字默认是 a b c p，p 是俯仰；每遍约 20 秒
# 留的图在 /tmp/g3_turn/<名字>/（每遍 221 张，约 170 MB），不进 git；进 git 的是逐拍的指标、逐拍的 PSNR、结论和拼图。
# 留图的目录里已经有上一次的留图时渲染器会报错：重跑换一个名字。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
shift || true
PORT=${PORT:-9000}
DUMPS=${DUMPS:-/tmp/g3_turn}
RENDERER=$ROOT/renderer/build/penelopeia_renderer
mkdir -p "$HERE/jobs" "$DUMPS"
runs=("$@")
[ ${#runs[@]} -gt 0 ] || runs=(a b c p)
# 转多少度、留到第几拍、跑几秒可以用环境变量换（持续转 60 度：LOOK=60 RANGE=200:620 DURATION=12）
LOOK=${LOOK:-20}
RANGE=${RANGE:-200:420}
DURATION=${DURATION:-14}

for run in "${runs[@]}"; do
    look=$LOOK
    [ "$run" = p ] && look="0,15"
    "$RENDERER" --port "$PORT" --poses --buffer-ms 750 --source engine --session "G3_turn_$run" \
        --headless --script-look "$look" --script-look-delay 4 --warp-max-deg 25 --duration-s "$DURATION" --no-hud \
        --dump-beats "$RANGE:$DUMPS/$run" --metrics-dir "$HERE/turn_$run" > "$HERE/jobs/turn_$run.log" 2>&1
    python3 "$HERE/analyze_turn.py" "$HERE/turn_$run" --dump "$DUMPS/$run" --sheet > "$HERE/turn_$run/analysis.txt"
    cp "$DUMPS/$run/psnr.csv" "$DUMPS/$run/turn_summary.json" "$HERE/turn_$run/"
    python3 - "$DUMPS/$run" "$HERE/turn_$run" <<'EOF_PY'
import glob, os, sys
from PIL import Image
dump, out = sys.argv[1], sys.argv[2]
for png in glob.glob(os.path.join(dump, "catchup_*.png")):
    Image.open(png).convert("RGB").save(os.path.join(out, os.path.basename(png)[:-4] + ".jpg"), quality=92)
    os.remove(png)
EOF_PY
    axis=yaw
    [ "$run" = p ] && axis=pitch
    python3 "$HERE/pose_gain.py" "$HERE/turn_$run" --dump "$DUMPS/$run" --axis "$axis" > "$HERE/turn_$run/pose_gain.txt" 2>&1
    printf '%s: ' "$run"
    grep -h '^渲染：\|^播放：\|^留图：' "$HERE/jobs/turn_$run.log" | sed 's/渲染：/渲染 /; s/播放：/播放 /; s/留图：/留图 /' | cut -c1-170 | tr '\n' '|'
    echo
    grep '^判定' "$HERE/turn_$run/analysis.txt"
    grep -v Warning "$HERE/turn_$run/pose_gain.txt" | sed -n 1,7p
done
