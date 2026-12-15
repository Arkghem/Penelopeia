#!/usr/bin/env bash
# C20 后半（动态模糊）的 GPU 测试在两个运行时上各跑一遍，开验证层（PENELOPEIA_GPU_TEST_VALIDATE=1）；外加老路的几个
# （penelopeia_warp_test、penelopeia_gpu_timer_test、penelopeia_drone_test、penelopeia_post_test），它们在 Composer 里多了
# 模糊的通道、关着时也要不变。输出写进本目录的 motion_test.txt 和 old_path.txt。要显卡；KosmicKrisp 上没有时间戳，
# motion_test 的时间戳那几项自己跳过。
#
# 验证层的消息在标准输出上（12 月 15 日查明的：起先只数标准错误，恒为 0），这里把两个流合在一起数。
# 用法：bash run_tests.sh。约 3 分半（端到端的两遍各 90 秒）。
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
BUILD="$ROOT/renderer/build"
KK=/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json
export PENELOPEIA_GPU_TEST_VALIDATE=1

count_vuid() { grep -c "VUID-\|Validation Error\|Validation Warning" "$1" || true; }

TMP=$(mktemp -d /tmp/penelopeia_c20b_tests.XXXXXX)
trap 'rm -rf "$TMP"' EXIT

{
    echo "# penelopeia_motion_test，$(date '+%Y-%m-%d %H:%M')，$(sysctl -n hw.model)（$(sysctl -n machdep.cpu.brand_string)，macOS $(sw_vers -productVersion)）"
    echo "# 构建：$(git -C "$ROOT" describe --always --dirty)；两个运行时都开验证层"
    echo "# MoltenVK，开验证层"
    "$BUILD/penelopeia_motion_test" > "$TMP/mv.out" 2>&1
    cat "$TMP/mv.out"
    echo "验证层的消息：$(count_vuid "$TMP/mv.out") 条"
    echo
    echo "# KosmicKrisp（VK_ICD_FILENAMES=${KK}），开验证层"
    VK_ICD_FILENAMES="$KK" "$BUILD/penelopeia_motion_test" > "$TMP/kk.out" 2>&1
    cat "$TMP/kk.out"
    echo "验证层的消息：$(count_vuid "$TMP/kk.out") 条"
} > "$HERE/motion_test.txt"

{
    echo "# 老路不变：penelopeia_warp_test、penelopeia_gpu_timer_test、penelopeia_drone_test、penelopeia_post_test 在 Composer 里多了模糊的通道以后，$(date '+%Y-%m-%d %H:%M')"
    echo "# 构建：$(git -C "$ROOT" describe --always --dirty)；MoltenVK，开验证层"
    for t in warp gpu_timer drone post; do
        "$BUILD/penelopeia_${t}_test" > "$TMP/$t.out" 2>&1 || true
        echo "penelopeia_${t}_test：$(tail -1 "$TMP/$t.out")；验证层的消息 $(count_vuid "$TMP/$t.out") 条"
    done
    echo
    echo "# 不用 GPU 的：相机、飞行、光照"
    "$BUILD/penelopeia_camera_test" 2>&1 | tail -1
    "$BUILD/penelopeia_flight_test" 2>&1 | tail -1
    "$BUILD/penelopeia_lighting_test" 2>&1 | tail -1
    echo
    echo "# KosmicKrisp 上的老路"
    for t in warp drone post; do
        VK_ICD_FILENAMES="$KK" "$BUILD/penelopeia_${t}_test" > "$TMP/kk_$t.out" 2>&1 || true
        echo "penelopeia_${t}_test：$(tail -1 "$TMP/kk_$t.out")；验证层的消息 $(count_vuid "$TMP/kk_$t.out") 条"
    done
} > "$HERE/old_path.txt"

# 端到端：飞行和无人机的 Python 测试（里面有动态模糊的那一条：静止的拍逐字节相同、关着的几种说法、参数的检查），两个运行时各一遍
python3 -m unittest discover -s "$ROOT/mock" -p "test_flight_play.py" > "$HERE/e2e_moltenvk.txt" 2>&1 || true
VK_ICD_FILENAMES="$KK" python3 -m unittest discover -s "$ROOT/mock" -p "test_flight_play.py" > "$HERE/e2e_kosmickrisp.txt" 2>&1 || true

grep "验证层\|PASS\|FAIL" "$HERE/motion_test.txt"
cat "$HERE/old_path.txt" | grep "penelopeia_\|checks"
grep "^Ran\|^OK\|^FAILED" "$HERE/e2e_moltenvk.txt" "$HERE/e2e_kosmickrisp.txt"
