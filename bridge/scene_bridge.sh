#!/usr/bin/env bash
# 在 pod 上换场景重起桥接（人工测试用，12 月 14 日）。停掉在跑的桥接，按场景起一个新的，等到预热完再返回。
#
# 用法：bash bridge/scene_bridge.sh <场景> [JPEG 质量] [秒数]
#   场景是引擎的示例场景之一：lake wall stonehenge alley castle dragon（和 bridge.py 的 --scene 一样）
#   JPEG 质量：长城这一幕 75 是 1.56 MB/s、40 是 0.85、20 是 0.57；先量链路（见下），吃不下就降。默认 40
#   秒数：桥接跑这么久自己退出（收尾时在日志末尾打一行 BRIDGE 汇总）。默认 14400
# 桥接的参数：补丁开着（一轮 4093 帧），按键来自客户端，端口 9000，只听 127.0.0.1（要从 Mac 经隧道连）。
# 默认连 ~/.ssh/config 里的 penelopeia-pod；换机器在前面加 POD=root@主机 POD_PORT=端口（同 pod_job.sh）。
#
# 量链路（每次另开一条 ssh 拉 3 MB，看 MB/s 够不够码率的 1.5 倍）：
#   ssh penelopeia-pod 'head -c 3000000 /dev/urandom' | wc -c    # 配上 time
# Mac 这边：隧道 ssh -N -L 9000:127.0.0.1:9000 penelopeia-pod，渲染器 --port 9000 --poses
#
# 给 Mac 的 bash 3.2 写的：set -u 下空的 arr[@] 要写成 ${arr[@]+"${arr[@]}"}；变量名后面紧跟汉字时要加花括号
# （不然汉字的头一个字节会被当成名字的一部分，报 unbound variable）。pod 上的路径都写成 \$HOME/…，在 pod 上展开：
# 写成 ~/… 会在 Mac 上先展开成本机的 /Users/…（12 月 14 日第一次跑就落在 pod 的 /Users/cuishiyue/ 下了）。
set -euo pipefail

scene=${1:-}
quality=${2:-40}
seconds=${3:-14400}
if [[ ! "$scene" =~ ^(lake|wall|stonehenge|alley|castle|dragon)$ ]]; then
    echo "用法：bash bridge/scene_bridge.sh <lake|wall|stonehenge|alley|castle|dragon> [JPEG 质量=40] [秒数=14400]" >&2
    exit 2
fi
POD=${POD:-penelopeia-pod}
POD_PORT=${POD_PORT:-}
ssh_opts=(-o ConnectTimeout=20)
scp_opts=()
if [ -n "$POD_PORT" ]; then ssh_opts+=(-p "$POD_PORT"); scp_opts+=(-P "$POD_PORT"); fi
pod_ssh() { ssh "${ssh_opts[@]}" "$POD" "$@"; }

# 1. 在跑的桥接收尾退出。模式写成 [b]ridge.py：这条命令自己的命令行里没有 "bridge.py" 这几个连着的字，
#    不会把自己杀掉（12 月 14 日踩到一次：同一条命令里另有一处写了 bridge.py，ssh 直接断开）
echo "停掉 pod 上的桥接……"
pod_ssh 'pkill -TERM -f "[b]ridge.py" && sleep 1; for i in $(seq 1 40); do pgrep -f "[b]ridge.py" > /dev/null || break; sleep 1; done; if pgrep -f "[b]ridge.py" > /dev/null; then echo "桥接 40 秒还没退出" >&2; exit 1; fi; nvidia-smi --query-gpu=memory.used --format=csv,noheader' || true

# 2. 命令写成文件传上去再起。nohup 放在子 shell 里：接在 cd && nohup … 这样的列表后面时 ssh 不返回
#    （12 月 11 日踩到）。日志第一行回显 LINGBOT_ROLLOUT_STREAM=1：补丁是开着的
stamp=$(date "+%Y%m%d_%H%M%S")
dir=manual/$scene-$stamp                       # pod 上家目录下的相对路径
cmd=$(mktemp /tmp/penelopeia_bridge_XXXXXX.cmd)
trap 'rm -f "$cmd"' EXIT
cat > "$cmd" <<EOF
[ -f "/root/g3/env.sh" ] && . "/root/g3/env.sh"
export LINGBOT_ROLLOUT_STREAM=1; . ~/lingbot-world-v2-realtime/.venv/bin/activate && cd ~/Penelopeia && echo "LINGBOT_ROLLOUT_STREAM=\$LINGBOT_ROLLOUT_STREAM" && python bridge/bridge.py --port 9000 --scene $scene --frame_num 4093 --keys client --jpeg-quality $quality --out \$HOME/$dir --seconds $seconds
EOF
pod_ssh "mkdir -p \$HOME/$dir"
scp -q ${scp_opts[@]+"${scp_opts[@]}"} "$cmd" "$POD:$dir/bridge.cmd"
pod_ssh "(nohup bash \$HOME/$dir/bridge.cmd > \$HOME/$dir/bridge.log 2>&1 < /dev/null &); sleep 2; head -n 1 \$HOME/$dir/bridge.log"

# 3. 等预热（第一次编译要 2 分钟上下；“warm-up done” 以后才开始给客户端流帧）
printf '等预热'
for i in $(seq 1 90); do
    if pod_ssh "grep -a -q 'warm-up done' \$HOME/$dir/bridge.log" 2>/dev/null; then
        echo
        echo "桥接起来了：场景 ${scene}，JPEG 质量 ${quality}，一轮 4093 帧，按键来自客户端；pod 上 ~/${dir}/bridge.log，跑 ${seconds} 秒自己退出"
        echo "Mac 上：  ssh -N -L 9000:127.0.0.1:9000 $POD            # 单独一个终端"
        echo "          renderer/build/penelopeia_renderer --port 9000 --poses --buffer-ms 750 --metrics-dir data/metrics/2026-12-14_manual_<名字>"
        echo "          （玩游戏加 --game；对照旧的记法加 --no-pose-lerp；窗口里 [ 和 ] 调重投影的上限）"
        exit 0
    fi
    if pod_ssh "grep -a -q 'Traceback\|bridge: ' \$HOME/$dir/bridge.log" 2>/dev/null; then
        echo
        echo "桥接报错了，最后几行：" >&2
        pod_ssh "grep -a -v 'it/s' \$HOME/$dir/bridge.log | tail -n 12" >&2
        exit 1
    fi
    printf '.'
    sleep 5
done
echo
echo "7 分半还没预热完，看 pod 上 ~/${dir}/bridge.log" >&2
exit 1
