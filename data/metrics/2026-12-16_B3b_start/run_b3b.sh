#!/usr/bin/env bash
# B3b 的数据：单卡 pod 上的真模型，起步那一段（连上以后的头几秒）。在 Mac 上跑（12 月 16 日）。
#
# 九遍（a 到 f 是新规则，g 到 i 是对照）：补丁开着（LINGBOT_ROLLOUT_STREAM=1，一轮 4093 帧，20 秒里不会
# 重开到头，量的是起步不是稳态的重开），桥接 --keys client、JPEG 质量 20、节流开着。渲染器在 Mac 上经
# 隧道离屏跑（--poses，步行的相机，832x464，--buffer-ms 750，各 20 秒）：a 到 f 用默认（起步攒 17 帧、
# 重开以后剩帧不看），g 到 i 加 --start-frames 0 --no-stale-drop（12 月 16 日以前的规则，照 B1 的四遍
# 复现起步的欠载）。每遍重起一次桥接（模型要重新加载和预热，2 到 3 分钟），桥接的日志按遍分开。
#
# 每遍要看的是退出汇总里的“欠载、欠载重复、剩帧”和上屏的第一帧属于哪一块（analyze.py 对照 client_acks.csv
# 里带 FIRST 的 ACK）。机器要空着（游戏关掉、负载低）：帧率不到 55 的运行标出来。
# 只用单卡的 pod（本人 12 月 15 日定：4 卡的 pod 不能动）。
#
# 用法：bash run_b3b.sh [输出目录] [组名 ...]     组名不给就是九遍，约 35 分钟。试跑用别的目录：bash run_b3b.sh /tmp/b3b a
# 渲染器要先按 B3b 的代码构建（退出汇总里有“剩帧”）。给 Mac 的 bash 3.2 写的：变量名后面紧跟汉字时要加花括号；
# pod 上的路径写成 \$HOME/…，在 pod 上展开。跑着的时候不要改这个文件。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$HERE}
shift $(( $# > 0 ? 1 : 0 ))
STEPS=" ${*:-all} "
has() { case "$STEPS" in *" all "*|*" $1 "*) return 0 ;; *) return 1 ;; esac; }
POD=${POD:-penelopeia-pod}
LOCAL_PORT=${LOCAL_PORT:-9113}
QUALITY=20
DURATION=20
mkdir -p "$OUT"

{
    date
    pmset -g batt
    echo "构建：$(git -C "$ROOT" describe --always --dirty)"
    echo "pod：$POD"
} > "$OUT/build.txt"
ssh -o BatchMode=yes -o ConnectTimeout=20 "$POD" 'nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; uptime' \
    > "$OUT/pod_state.txt" 2>&1 || true

# pod 的 SSH 偶尔在握手时被断开（12 月 16 日早上连着试 6 次有 2 次），每条命令和每次拷贝都重试 5 回
pod_ssh() {
    local i
    for i in 1 2 3 4 5; do
        if ssh -o BatchMode=yes -o ConnectTimeout=20 "$POD" "$@"; then return 0; fi
        sleep 2
    done
    return 1
}
pod_scp() {
    local i
    for i in 1 2 3 4 5; do
        if scp -q -o BatchMode=yes -o ConnectTimeout=20 "$@"; then return 0; fi
        sleep 2
    done
    return 1
}

stop_bridge() {
    pod_ssh 'pkill -TERM -f "[b]ridge.py" && sleep 1; for i in $(seq 1 40); do pgrep -f "[b]ridge.py" > /dev/null || break; sleep 1; done; if pgrep -f "[b]ridge.py" > /dev/null; then echo "桥接 40 秒还没退出" >&2; exit 1; fi' || true
}

# 1. 起桥接：补丁开着，一轮 4093 帧（20 秒的运行里不会重开到头）
start_bridge() {
    local name=$1
    pod_ssh "mkdir -p \$HOME/b3b/$name"
    local cmd
    cmd=$(mktemp -t penelopeia_b3b)     # macOS 的 mktemp 带目录的模板不替换 X（12 月 16 日踩到），用 -t
    CMD=$cmd
    {
        echo 'export LINGBOT_ROLLOUT_STREAM=1'
        echo ". \$HOME/lingbot-world-v2-realtime/.venv/bin/activate && cd \$HOME/Penelopeia && echo \"LINGBOT_ROLLOUT_STREAM=\$LINGBOT_ROLLOUT_STREAM\" && python bridge/bridge.py --port 9000 --scene lake --frame_num 4093 --keys client --jpeg-quality $QUALITY --out \$HOME/b3b/$name --seconds 900"
    } > "$cmd"
    pod_scp "$cmd" "$POD:b3b/$name/bridge.cmd"
    rm -f "$cmd"
    pod_ssh "(nohup bash \$HOME/b3b/$name/bridge.cmd > \$HOME/b3b/$name/bridge.log 2>&1 < /dev/null &); sleep 3; head -n 2 \$HOME/b3b/$name/bridge.log"
    printf '等预热'
    local i
    for i in $(seq 1 100); do
        if pod_ssh "grep -a -q 'warm-up done' \$HOME/b3b/$name/bridge.log" 2>/dev/null; then
            echo
            return 0
        fi
        printf '.'
        sleep 5
    done
    echo
    echo "桥接 ${name} 预热 8 分钟还没完" >&2
    exit 1
}

# 2. 渲染器在 Mac 上跑
run_renderer() {
    local name=$1
    local extra=$2
    mkdir -p "$OUT/runs/$name/client"
    {
        date
        uptime
        echo "最占 CPU 的八个进程（两次采样，取第二次）："
        top -l 2 -s 2 -n 8 -o cpu -stats pid,cpu,command | tail -9
    } > "$OUT/runs/$name/machine_state.txt" 2>&1
    echo "渲染器 ${name}：开始 $(date +%H:%M:%S)（${DURATION} 秒）${extra}"
    "$ROOT/renderer/build/penelopeia_renderer" --port "$LOCAL_PORT" --poses --buffer-ms 750 --headless --no-hud \
        --window 832x464 --duration-s "$DURATION" $extra --metrics-dir "$OUT/runs/$name/client" \
        > "$OUT/runs/$name/renderer.log" 2>&1
    grep -a '^播放：\|^渲染：' "$OUT/runs/$name/renderer.log" || true
}

collect() {
    local name=$1
    stop_bridge
    sleep 2
    mkdir -p "$OUT/runs/$name/bridge"
    pod_scp "$POD:b3b/$name/bridge.log" "$POD:b3b/$name/bridge_chunks.jsonl" "$POD:b3b/$name/summary.json" \
        "$POD:b3b/$name/timing.tsv" "$POD:b3b/$name/throttle.jsonl" "$OUT/runs/$name/bridge/" 2> /dev/null || true
    grep -a '^BRIDGE ' "$OUT/runs/$name/bridge/bridge.log" 2> /dev/null | cut -c1-400 || true
    pod_ssh "rm -rf \$HOME/b3b/$name"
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
    local name=$1
    local extra=$2
    if ! has "$name"; then return 0; fi
    echo "=== ${name}：湖、补丁开着、${DURATION} 秒（$(date +%H:%M:%S)）${extra}"
    stop_bridge
    start_bridge "$name"
    tunnel
    run_renderer "$name" "$extra"
    collect "$name"
}

LEGACY="--start-frames 0 --no-stale-drop"
group a ""
group b ""
group c ""
group d ""
group e ""
group f ""
group g "$LEGACY"
group h "$LEGACY"
group i "$LEGACY"

echo "全部做完（$(date +%H:%M:%S)）。接着跑 analyze.py。"
