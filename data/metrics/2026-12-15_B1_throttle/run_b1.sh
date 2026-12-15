#!/usr/bin/env bash
# B1 的数据：单卡 pod 上的真模型，桥接 v1 的暂停和按缓冲深度节流。在 Mac 上跑（12 月 15 日）。
#
# 四组，每组重起一次桥接（模型要重新加载和预热，2 到 3 分钟）：
#   a_pause     节流开着、补丁关着（引擎实时，一轮 361 帧）：70 秒，第 20 到 40 秒暂停（--script-pause）
#   b_pause_v0  --no-throttle、补丁关着：同上，对照
#   c_fast      节流开着、补丁开着（每 chunk 约 0.6 秒，一轮 4093 帧）：60 秒，不暂停
#   d_fast_v0   --no-throttle、补丁开着：同上，对照
#
# 渲染器在 Mac 上经隧道离屏跑（--poses，不开飞行，832x464），--buffer-ms 750（目标 12 帧）。JPEG 质量 20：pod 到 Mac
# 的链路 12 月 15 日量到约 0.9 MB/s，湖在质量 40 是 0.85 MB/s，吃不下。
#
# 机器要空着（游戏关掉、负载低）：渲染循环跟不上（fps_mean 不到 55）时节拍器自己会跳帧，那不是 B1 的事，读数要打折。
# 每组渲染器跑以前记一份机器状态。只用单卡的 pod（本人 12 月 15 日定：4 卡的 pod 不能动）。
#
# 用法：bash run_b1.sh [输出目录] [组名 ...]     组名不给就是四组，约 20 分钟。试跑用别的目录：bash run_b1.sh /tmp/b1 a_pause
# 先把 bridge/bridge.py、protocol/wire.py、protocol/backpressure.py 拷到 pod 的 ~/Penelopeia/（那边没有 git）。
# 给 Mac 的 bash 3.2 写的：变量名后面紧跟汉字时要加花括号；pod 上的路径写成 \$HOME/…，在 pod 上展开。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE}
shift $(( $# > 0 ? 1 : 0 ))
STEPS=" ${*:-all} "
has() { case "$STEPS" in *" all "*|*" $1 "*) return 0 ;; *) return 1 ;; esac; }
POD=${POD:-penelopeia-pod}
LOCAL_PORT=${LOCAL_PORT:-9110}
QUALITY=20
mkdir -p "$OUT"

{
    date
    echo "构建：$(git -C "$ROOT" describe --always --dirty)"
    echo "pod：$POD"
} > "$OUT/build.txt"
ssh -o BatchMode=yes -o ConnectTimeout=20 "$POD" 'nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; uptime' > "$OUT/pod_state.txt" 2>&1 || true

pod_ssh() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$POD" "$@"; }

# 0. 三个文件拷到 pod 上
scp -q "$ROOT/bridge/bridge.py" "$POD:Penelopeia/bridge/bridge.py"
scp -q "$ROOT/protocol/wire.py" "$ROOT/protocol/backpressure.py" "$POD:Penelopeia/protocol/"
pod_ssh 'sha1sum Penelopeia/bridge/bridge.py Penelopeia/protocol/wire.py Penelopeia/protocol/backpressure.py' > "$OUT/pod_files.sha1"
(cd "$ROOT" && shasum bridge/bridge.py protocol/wire.py protocol/backpressure.py | awk '{print $1}' ) > /tmp/b1_local.sha1
if ! diff -q <(awk '{print $1}' "$OUT/pod_files.sha1") /tmp/b1_local.sha1 > /dev/null; then
    echo "pod 上的三个文件和本机的不一样" >&2
    exit 1
fi
rm -f /tmp/b1_local.sha1

stop_bridge() {
    pod_ssh 'pkill -TERM -f "[b]ridge.py" && sleep 1; for i in $(seq 1 40); do pgrep -f "[b]ridge.py" > /dev/null || break; sleep 1; done; if pgrep -f "[b]ridge.py" > /dev/null; then echo "桥接 40 秒还没退出" >&2; exit 1; fi; nvidia-smi --query-gpu=memory.used --format=csv,noheader' || true
}

# 1. 起桥接：名字、节流（on/off）、补丁（on/off）、一轮的帧数、跑多久
start_bridge() {
    local name=$1 throttle=$2 patch=$3 frames=$4 seconds=$5
    pod_ssh "mkdir -p \$HOME/b1/$name"
    local cmd
    cmd=$(mktemp -t penelopeia_b1)     # macOS 的 mktemp 带目录的模板不替换 X（12 月 16 日踩到），用 -t
    CMD=$cmd
    {
        if [ "$patch" = on ]; then
            echo 'export LINGBOT_ROLLOUT_STREAM=1'
        else
            echo 'unset LINGBOT_ROLLOUT_STREAM'
        fi
        echo ". \$HOME/lingbot-world-v2-realtime/.venv/bin/activate && cd \$HOME/Penelopeia && echo \"LINGBOT_ROLLOUT_STREAM=\${LINGBOT_ROLLOUT_STREAM:-unset}\" && python bridge/bridge.py --port 9000 --scene lake --frame_num $frames --keys client --jpeg-quality $QUALITY --out \$HOME/b1/$name --seconds $seconds $([ "$throttle" = on ] || echo --no-throttle)"
    } > "$cmd"
    scp -q "$cmd" "$POD:b1/$name/bridge.cmd"
    rm -f "$cmd"
    pod_ssh "(nohup bash \$HOME/b1/$name/bridge.cmd > \$HOME/b1/$name/bridge.log 2>&1 < /dev/null &); sleep 3; head -n 2 \$HOME/b1/$name/bridge.log"
    printf '等预热'
    local i
    for i in $(seq 1 100); do
        if pod_ssh "grep -a -q 'warm-up done' \$HOME/b1/$name/bridge.log" 2>/dev/null; then
            echo
            return 0
        fi
        printf '.'
        sleep 5
    done
    echo
    echo "桥接 $name 预热 8 分钟还没完" >&2
    exit 1
}

# 2. 渲染器在 Mac 上跑：秒数、暂停（"起:止"，空是不暂停）
run_renderer() {
    local name=$1 duration=$2 pause=$3
    mkdir -p "$OUT/$name/client"
    {
        date
        uptime
        echo "最占 CPU 的八个进程（两次采样，取第二次）："
        top -l 2 -s 2 -n 8 -o cpu -stats pid,cpu,command | tail -9
    } > "$OUT/$name/machine_state.txt" 2>&1
    echo "渲染器 ${name}：开始 $(date +%H:%M:%S)（${duration} 秒，暂停 ${pause:-无}）"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$LOCAL_PORT" --poses --buffer-ms 750 --headless --no-hud \
        --window 832x464 --duration-s "$duration" ${pause:+--script-pause "$pause"} \
        --metrics-dir "$OUT/$name/client" > "$OUT/$name/renderer.log" 2>&1
    grep -a '^播放：\|^渲染：' "$OUT/$name/renderer.log" || true
}

collect() {
    local name=$1
    stop_bridge
    sleep 2
    mkdir -p "$OUT/$name/bridge"
    scp -q "$POD:b1/$name/bridge.log" "$POD:b1/$name/bridge_chunks.jsonl" "$POD:b1/$name/summary.json" \
        "$POD:b1/$name/timing.tsv" "$OUT/$name/bridge/"
    scp -q "$POD:b1/$name/throttle.jsonl" "$OUT/$name/bridge/" 2>/dev/null || true     # --no-throttle 时没有
    grep -a '^BRIDGE ' "$OUT/$name/bridge/bridge.log" | cut -c1-400 || true
    pod_ssh "rm -rf \$HOME/b1/$name"     # 帧不留在 pod 上（没有帧，只有日志）
}

# 隧道整段时间开着
TUNNEL=""
tunnel() {
    if [ -z "$TUNNEL" ] || ! kill -0 "$TUNNEL" 2> /dev/null; then
        ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L "$LOCAL_PORT:127.0.0.1:9000" "$POD" &
        TUNNEL=$!
        sleep 2
    fi
}
CMD=""
trap 'kill "${TUNNEL:-}" 2> /dev/null || true; rm -f "${CMD:-}"' EXIT

group() {
    local name=$1 throttle=$2 patch=$3 frames=$4 duration=$5 pause=${6:-}
    if ! has "$name"; then return 0; fi
    echo "=== ${name}：节流 ${throttle}、补丁 ${patch}、一轮 ${frames} 帧、${duration} 秒、暂停 ${pause:-无}（$(date +%H:%M:%S)）"
    stop_bridge
    start_bridge "$name" "$throttle" "$patch" "$frames" 900
    tunnel
    run_renderer "$name" "$duration" "$pause"
    collect "$name"
}

group a_pause on off 361 70 20:40
group b_pause_v0 off off 361 70 20:40
group c_fast on on 4093 60 ""
group d_fast_v0 off on 4093 60 ""

echo "全部做完（$(date +%H:%M:%S)）。接着跑 analyze.py。"
