#!/usr/bin/env bash
# C15：按视频帧插值位姿，在真模型上开着和关着各跑几遍转向，离屏，逐拍留图，拿 2026-12-13_G3 的量具量。
# 桥接在 pod 上已经起好（补丁开着，一轮 4093 帧，长城，客户端按键，JPEG 质量 40），Mac 上的隧道把本机的 PORT
# 接到 pod 的 9000。每遍 14 秒：从第一个神经帧上屏 4 秒以后开始转，重投影一拍最多 25 度，--no-hud。
#
# 用法：PORT=9100 bash run_turns.sh [仓库根目录] [名字…]
#   名字是“场景_开关[第几遍]”：场景同 G3（a b c 偏航 20 度、p 俯仰 15 度、r60 偏航 60 度、l40 偏航 −40 度），
#   开关是 on（按视频帧插值）或 off（--no-pose-lerp），后面的数字只是再跑一遍，如 a_on a_off r60_on2。
# 留的图在 /tmp/c15_turn/<名字>/，量完就删；换了神经帧的拍另存到 /tmp/c15_keep/<名字>/，都不进 git。
# 留图的目录里已经有上一次的留图时渲染器会报错：重跑先删掉它。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
shift || true
PORT=${PORT:-9000}
DUMPS=${DUMPS:-/tmp/c15_turn}
KEEP=${KEEP:-/tmp/c15_keep}
RENDERER=$ROOT/renderer/build/penelopeia_renderer
G3=$ROOT/data/metrics/2026-12-13_G3
mkdir -p "$HERE/jobs" "$DUMPS"
runs=("$@")
[ ${#runs[@]} -gt 0 ] || runs=(a_on a_off)

for run in "${runs[@]}"; do
    [[ "$run" =~ ^(a|b|c|p|r60|l40)_(on|off)([0-9]*)$ ]] || { echo "不认识的名字：$run" >&2; exit 2; }
    scene=${BASH_REMATCH[1]}
    mode=${BASH_REMATCH[2]}
    case "$scene" in
        a|b|c) look=20; range=200:420 ;;
        p) look="0,15"; range=200:420 ;;
        r60) look=60; range=200:620 ;;
        l40) look=-40; range=200:540 ;;
    esac
    axis=yaw
    [ "$scene" = p ] && axis=pitch
    extra=()
    [ "$mode" = off ] && extra=(--no-pose-lerp)
    rm -rf "$DUMPS/$run"
    "$RENDERER" --port "$PORT" --poses --buffer-ms 750 --source engine --session "C15_turn_$run" \
        --headless --script-look "$look" --script-look-delay 4 --warp-max-deg 25 --duration-s 14 --no-hud \
        --dump-beats "$range:$DUMPS/$run" --metrics-dir "$HERE/turn_$run" ${extra[@]+"${extra[@]}"} \
        > "$HERE/jobs/turn_$run.log" 2>&1
    cp "$DUMPS/$run/beats.csv" "$HERE/turn_$run/beats.csv"
    python3 "$G3/analyze_turn.py" "$HERE/turn_$run" --dump "$DUMPS/$run" --sheet > "$HERE/turn_$run/analysis.txt"
    cp "$DUMPS/$run/psnr.csv" "$DUMPS/$run/turn_summary.json" "$HERE/turn_$run/"
    python3 - "$DUMPS/$run" "$HERE/turn_$run" <<'EOF_PY'
import glob, os, sys
from PIL import Image
dump, out = sys.argv[1], sys.argv[2]
for png in glob.glob(os.path.join(dump, "catchup_*.png")):
    Image.open(png).convert("RGB").save(os.path.join(out, os.path.basename(png)[:-4] + ".jpg"), quality=92)
    os.remove(png)
EOF_PY
    python3 "$G3/pose_gain.py" "$HERE/turn_$run" --dump "$DUMPS/$run" --axis "$axis" > "$HERE/turn_$run/pose_gain.txt" 2>&1
    # 量完以后：换了神经帧、位姿已知的拍的留图另存一份（给 RESULTS 拼 1:1 的图用），其余的删掉
    python3 - "$DUMPS/$run" "$KEEP/$run" <<'EOF_PY'
import csv, os, sys
dump, keep = sys.argv[1], sys.argv[2]
os.makedirs(keep, exist_ok=True)
with open(os.path.join(dump, "beats.csv"), newline="") as f:
    for b in csv.DictReader(f):
        if b["upload"] == "1" and b["pose_delta_deg"] and b["file"]:
            os.replace(os.path.join(dump, b["file"]), os.path.join(keep, b["file"]))
EOF_PY
    rm -rf "$DUMPS/$run"
    printf '%s: ' "$run"
    grep -h '^渲染：\|^播放：\|^重投影：[0-9]' "$HERE/jobs/turn_$run.log" | sed 's/渲染：/渲染 /; s/播放：/播放 /; s/重投影：/重投影 /' | cut -c1-150 | tr '\n' '|'
    echo
    grep -v Warning "$HERE/turn_$run/pose_gain.txt" | sed -n 2,3p
    python3 -c 'import csv,sys; r=list(csv.DictReader(open(sys.argv[1])))[0]; print("   会话：fps %s，播放 %s fps，欠载 %s，服务端丢块 %s，构建 %s" % (r["fps_mean"], r["playback_fps_p50"], r["underruns"], r["dropped_chunks_srv"], r["client_build"]))' "$HERE/turn_$run/client_session.csv"
done
