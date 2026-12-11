#!/bin/bash
# B4 重投影的端到端实测：假桥接回放 g1_lake 的真帧，渲染器离屏连它。机器要空着：每个场景都看“渲染：”
# 那一行的帧率是不是 60.0，不是的话那一次的数不能用（见 AGENTS.md 的操作规则）。
#
# 用法：bash data/metrics/2026-12-10_B4_reproject/run.sh          先构建好渲染器；约 3 分钟
# 产物都在这个目录里：每个场景一个子目录（renderer.out、renderer.err、三份 CSV、假桥接的日志），
# machine_state.txt，四张截图，以及 compare_shots.txt 和 check_runs.txt（核对脚本的输出）。
cd "$(dirname "$0")/../../.."
export LC_ALL=en_US.UTF-8
OUT=data/metrics/2026-12-10_B4_reproject
HERE=$OUT
# 这份脚本的完整输出也留在数据目录里：每个场景的退出汇总，和“不是 60.0 帧/秒”的提醒
exec > >(tee "$OUT/run_log.txt") 2>&1
PORT=9137
R=renderer/build/penelopeia_renderer
REPLAY="--replay data/recordings/g1_lake --replay-timing recorded"
MOCK_EXTRA=""

{
  echo "测量时的电源和负载（$(date '+%Y-%m-%d %H:%M:%S')）"
  pmset -g batt | grep InternalBattery
  uptime
  echo "--- Steam 的游戏（列出 steamapps/common 下在跑的）"
  steam=$(pgrep -fl "steamapps/common" | cut -c1-150)
  if [ -n "$steam" ]; then echo "$steam"; else echo "没在跑"; fi
  echo "--- 占 CPU 最多的"
  ps -Ao %cpu=,comm= -r | head -6 | cut -c1-150
} > "$OUT/machine_state.txt"

# scene 名字 渲染器的参数…：起假桥接（额外参数在 MOCK_EXTRA 里），跑一次渲染器，打印退出汇总的几行。
scene() {
  local name=$1; shift
  local dir=$OUT/$name
  rm -rf "$dir"; mkdir -p "$dir"
  python3 mock/mock_bridge.py --port $PORT $REPLAY $MOCK_EXTRA > "$dir/mock.log" 2>&1 &
  local mock=$!
  sleep 1.5
  $R --port $PORT --buffer-ms 750 --metrics-dir "$dir" "$@" > "$dir/renderer.out" 2> "$dir/renderer.err"
  local code=$?
  echo "exit $code" > "$dir/exit_code.txt"
  kill $mock 2>/dev/null; wait $mock 2>/dev/null
  sleep 0.7
  # bash 3.2 在 UTF-8 下会把紧跟变量名的多字节字符的第一个字节吞进变量名，所以写成 ${name}
  grep -E "^渲染：|^播放：|^相机：|^GPU：|^重投影：" "$dir/renderer.out" | sed "s/^/${name}：/"
  # 节拍：平均 59.5 帧/秒以上、间隔的 p95 在 25 毫秒以内才算数（12 月 9 日晚上开着游戏时是 19 帧/秒、p95 105 毫秒）。
  # 短的运行按一位小数四舍五入会显示 59.9，所以不卡 60.0 这个字面。
  local fps p95
  fps=$(grep "^渲染：" "$dir/renderer.out" | sed -E 's/.*平均 ([0-9.]+) 帧\/秒.*/\1/')
  p95=$(grep "^渲染：" "$dir/renderer.out" | sed -E 's/.*p95 ([0-9.]+).*/\1/')
  if ! awk -v f="$fps" -v p="$p95" 'BEGIN { exit !(f >= 59.5 && p <= 25.0) }'; then
    echo "${name}：⚠ 平均 ${fps} 帧/秒、间隔 p95 ${p95} 毫秒，机器不空，这一次的数不能用"
  fi
  [ $code -eq 0 ] || echo "${name}：⚠ 渲染器以 $code 退出"
}

echo "== 开着重投影：第一个神经帧之后转到偏航 10 度"
MOCK_EXTRA=""
scene warp_on --poses --script-look 10 --headless --duration-s 6
echo "== 关着重投影（--no-warp），同一个转向"
scene warp_off --poses --script-look 10 --no-warp --headless --duration-s 6
echo "== 钳制：要转 12 度，上限 5 度"
scene warp_clamp5 --poses --script-look 12 --warp-max-deg 5 --headless --duration-s 6
echo "== 偏航和俯仰一起：(-6, 8) 度"
scene warp_pitch --poses --script-look "-6,8" --headless --duration-s 6
echo "== 稳态：流的第一个 chunk 过去以后再转（--script-look-delay 3），转到偏航 10 度"
# 前几个场景里转向落在 c6 里，那是流的第一个 chunk，在客户端发出第一条带位姿的 CONTROL 之前就开始了，ACK 没有
# 回显，帧的位姿未知，所以画面要到 c7 上屏才跟上。这里把转向推到 3 秒以后，落在位姿已知的 chunk 里，
# 看的是稳态：转向的第一拍画面就跟上，一直转到带新位姿的帧上屏。
scene warp_steady --poses --script-look 10 --script-look-delay 3 --headless --duration-s 8
echo "== 验证层"
scene warp_validate --poses --script-look 20 --headless --duration-s 5 --validate
echo "warp_validate：验证信息的行数，标准输出 $(grep -ci 'VVL\|validation' $OUT/warp_validate/renderer.out)，标准错误 $(grep -ci 'VVL\|validation' $OUT/warp_validate/renderer.err)"
echo "== KosmicKrisp"
VK_ICD_FILENAMES=/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json \
  scene warp_kk --poses --script-look 10 --headless --duration-s 6
echo "== 引擎自己重开一轮：--rollout-frames 361，跑 30 秒"
MOCK_EXTRA="--rollout-frames 361"
scene warp_reset --poses --script-look 10 --headless --duration-s 30
MOCK_EXTRA=""
echo "== 截图：上屏到第 25 个神经帧（c7 f12）就停。相机已经在 10 度，这一帧的位姿还是 0"
# 四张截图要停在同一帧上。按录制的节奏，带着旧位姿（0 度）的 c7 是上屏的第 13 到 25 个神经帧，每一帧都被
# 重投影 10 度。用 --until-frame 25 停在 c7 f12 上：按帧号停，不看时钟。按时钟停（--duration-s 2.30）在机器
# 空着时六次都落在这一帧；12 月 11 日负载高、电量低的一次里，同样 2.30 秒上屏的帧数从 26 到 37 不等，三组
# 截图都没对上，也就是主循环起点到第一个帧上屏的间隔会变。--duration-s 10 只是万一帧号没到时的保险。
# 节拍器跳过帧时帧号会越过 25，那一次停在 26 上，四张就不一样，所以仍留着重试。
# 帧号里的空格去掉（c7f12）：下面按空格拆开数，留着空格会把一个帧号算成两个。
shot_frame_of() { grep -o "c[0-9]* f[0-9]*" "$OUT/$1/renderer.out" | head -1 | tr -d ' '; }
shots() {
  scene shot_on --poses --script-look 10 --no-hud --window 832x464 --until-frame 25 --duration-s 10 --screenshot "$OUT/shot_on.png"
  scene shot_off --poses --script-look 10 --no-warp --no-hud --window 832x464 --until-frame 25 --duration-s 10 --screenshot "$OUT/shot_off.png"
  scene shot2x_on --poses --script-look 10 --no-hud --window 1664x928 --until-frame 25 --duration-s 10 --screenshot "$OUT/shot2x_on.png"
  scene shot2x_off --poses --script-look 10 --no-warp --no-hud --window 1664x928 --until-frame 25 --duration-s 10 --screenshot "$OUT/shot2x_off.png"
}
for attempt in 1 2 3; do
  shots
  # 四个帧号都要有（渲染器没写出截图行时是空的），而且相同。
  ids=($(shot_frame_of shot_on) $(shot_frame_of shot_off) $(shot_frame_of shot2x_on) $(shot_frame_of shot2x_off))
  unique=$(printf '%s\n' "${ids[@]}" | sort -u | wc -l | tr -d ' ')
  if [ "${#ids[@]}" -eq 4 ] && [ "$unique" -eq 1 ]; then
    echo "四张截图都是第 $(shot_frame_of shot_on | sed 's/f/ f/') 帧"
    break
  fi
  echo "第 ${attempt} 次：四张截图上的帧不一样（${ids[*]}），重试"
done

python3 $HERE/compare_shots.py "$OUT" | tee "$OUT/compare_shots.txt"
{
  python3 $HERE/check_run.py "$OUT/warp_on" "$OUT/warp_steady" "$OUT/warp_pitch" "$OUT/warp_validate" "$OUT/warp_kk" "$OUT/warp_reset" "$OUT/shot_on"
  python3 $HERE/check_run.py --max-deg 5 "$OUT/warp_clamp5"
  python3 $HERE/check_run.py --no-warp "$OUT/warp_off" "$OUT/shot_off"
} | tee "$OUT/check_runs.txt"
