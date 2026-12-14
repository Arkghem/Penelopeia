#!/usr/bin/env bash
# 节拍器的诊断（不是正式的测量，读数不进报告）：测试卡、假桥接每 361 帧重开一轮、脚本点按 W，跑 52 秒，看缓冲的深度
# 在起步、重开以后停在多深，什么时候欠载。逐帧的 CSV 留在临时目录里不进 git，只把按秒的深度写进 pacer_depth.txt。
#
# 机器要空着（游戏关掉、负载低；电池不用管）。12 月 14 日下午这台 Mac 合着盖子在睡眠循环里，跑出来的每一遍都有整机停顿
# （RESULTS.md 的“改动以后的诊断”），那种读数不算；晚上空着的时候重量的一遍是现在的 pacer_depth.txt。跑以前看一眼最近的睡眠：
#     pmset -g log | grep -E 'Entering Sleep|DarkWake' | tail -3
#
# 用法：bash run_pacer_diag.sh [仓库根目录]。约一分钟。重跑会覆盖 pacer_depth.txt，先把它挪开。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
PORT=${PORT:-9013}
TMP=$(mktemp -d /tmp/penelopeia_pacer.XXXXXX)
python3 "$ROOT/mock/mock_bridge.py" --port "$PORT" --rollout-frames 361 > "$TMP/mock.log" 2>&1 &
MOCK=$!
trap 'kill "$MOCK" 2>/dev/null || true' EXIT
sleep 2
"$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --poses --script-keys --headless --window 1664x928 \
    --buffer-ms 750 --metrics-dir "$TMP/m" --duration-s 52 > "$TMP/out.txt" 2>&1

python3 - "$TMP/m" "$HERE/pacer_depth.py" > "$HERE/pacer_depth.txt" <<'EOF'
import csv, os, subprocess, sys
m, script = sys.argv[1], sys.argv[2]
s = list(csv.DictReader(open(os.path.join(m, "client_session.csv"), newline="")))[0]
print(f"client_build（client_session.csv 里记的）：{s['client_build']}；fps_mean {s['fps_mean']}；"
      f"欠载 {s['underruns']}，欠载重复 {s['repeats']} 拍")
out = open(os.path.join(m, "..", "out.txt"), encoding="utf-8").read()
print("退出时的汇总里“播放”那一行：" + next((line for line in out.splitlines() if line.startswith("播放：")), "没有"))
print(subprocess.run([sys.executable, script, os.path.join(m, "client_frames.csv")],
                     capture_output=True, text=True, check=True).stdout, end="")
EOF
echo "写好了：$HERE/pacer_depth.txt（逐帧的 CSV 在 $TMP/m/client_frames.csv，不进 git）"
