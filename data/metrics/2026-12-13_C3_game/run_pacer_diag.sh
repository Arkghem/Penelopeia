#!/usr/bin/env bash
# 节拍器的诊断（不是正式的测量，读数不进报告）：测试卡、假桥接每 361 帧重开一轮、脚本玩 52 秒，看缓冲的深度在起步、
# 重开以后停在多深，什么时候欠载。逐帧的 CSV 留在临时目录里不进 git，只把按秒的深度写进 pacer_depth.txt。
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
"$ROOT/renderer/build/penelopeia_renderer" --port "$PORT" --game --autoplay --headless --window 1664x928 \
    --buffer-ms 750 --metrics-dir "$TMP/m" --duration-s 52 > "$TMP/out.txt" 2>&1

python3 - "$TMP/m" "$HERE/pacer_depth.py" > "$HERE/pacer_depth.txt" <<'EOF'
import csv, os, subprocess, sys
m, script = sys.argv[1], sys.argv[2]
s = list(csv.DictReader(open(os.path.join(m, "client_session.csv"), newline="")))[0]
print(f"client_build（client_session.csv 里记的）：{s['client_build']}；fps_mean {s['fps_mean']}；"
      f"欠载 {s['underruns']}，欠载重复 {s['repeats']} 拍")
g = list(csv.DictReader(open(os.path.join(m, "game_session.csv"), newline="")))
t0 = int(g[0]["t_client_ns"])
print("每一局开始的时刻（秒，从第一行起；第二、三局紧跟着引擎的重开）：" +
      "、".join(f"{(int(r['t_client_ns']) - t0) / 1e9:.2f}" for r in g if float(r["elapsed_s"]) == 0.0))
print(subprocess.run([sys.executable, script, os.path.join(m, "client_frames.csv")],
                     capture_output=True, text=True, check=True).stdout, end="")
EOF
echo "写好了：$HERE/pacer_depth.txt（逐帧的 CSV 在 $TMP/m/client_frames.csv，不进 git）"
