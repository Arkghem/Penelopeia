#!/usr/bin/env bash
# C18 的 GPU 测试在两个运行时上各跑一遍，开验证层（PENELOPEIA_GPU_TEST_VALIDATE=1）；外加老路的两个测试
# （penelopeia_warp_test、penelopeia_gpu_timer_test），它们在 Composer 里加了场景通道以后也要不变。
# 输出写进本目录的 drone_test.txt 和 old_path.txt。要显卡； KosmicKrisp 上没有时间戳，drone_test 的第 9 项自己跳过。
#
# 用法：bash run_tests.sh。约 10 秒。
set -euo pipefail
# 验证层的消息在标准输出上（12 月 15 日做 C20 后半时查明：起先只数标准错误，恒为 0；存下来的输出整个搜过，确实一条也没有），
# 这里把两个流合在一起数。

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
BUILD="$ROOT/renderer/build"
KK=/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json
export PENELOPEIA_GPU_TEST_VALIDATE=1

count_vuid() { grep -c "VUID-\|Validation Error\|Validation Warning" "$1" || true; }

TMP=$(mktemp -d /tmp/penelopeia_c18_tests.XXXXXX)
trap 'rm -rf "$TMP"' EXIT

{
    echo "# penelopeia_drone_test，$(date '+%Y-%m-%d %H:%M')，$(sysctl -n hw.model)（$(sysctl -n machdep.cpu.brand_string)，macOS $(sw_vers -productVersion)）"
    echo "# 构建：$(git -C "$ROOT" describe --always --dirty)；两个运行时都开验证层"
    echo "# MoltenVK，开验证层"
    "$BUILD/penelopeia_drone_test" > "$TMP/mv.out" 2>&1
    cat "$TMP/mv.out"
    echo "验证层的消息：$(count_vuid "$TMP/mv.out") 条"
    echo
    echo "# KosmicKrisp（VK_ICD_FILENAMES=${KK}），开验证层"
    VK_ICD_FILENAMES="$KK" "$BUILD/penelopeia_drone_test" > "$TMP/kk.out" 2>&1
    cat "$TMP/kk.out"
    echo "验证层的消息：$(count_vuid "$TMP/kk.out") 条"
} > "$HERE/drone_test.txt"

{
    echo "# 老路不变：penelopeia_warp_test 和 penelopeia_gpu_timer_test 在 Composer 里加了场景通道以后，$(date '+%Y-%m-%d %H:%M')"
    echo "# 构建：$(git -C "$ROOT" describe --always --dirty)；MoltenVK，开验证层"
    "$BUILD/penelopeia_warp_test" 2>&1
    "$BUILD/penelopeia_gpu_timer_test" 2>&1 | tail -1
    echo
    echo "# cam::backgroundCamera 的测试在 penelopeia_camera_test 的第 6 节末尾（不开窗口，不用 GPU）"
    "$BUILD/penelopeia_camera_test" 2>&1 | tail -1
} > "$HERE/old_path.txt"

cat "$HERE/drone_test.txt" | tail -3
tail -3 "$HERE/old_path.txt"
