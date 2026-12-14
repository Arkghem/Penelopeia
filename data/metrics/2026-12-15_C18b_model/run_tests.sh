#!/usr/bin/env bash
# C18b（真模型接进来）的测试输出。penelopeia_drone_test 在两个运行时上各跑一遍，开验证层（PENELOPEIA_GPU_TEST_VALIDATE=1），
# 第 10 项是模型自己的桨；mock/test_flight_play.py 里和无人机有关的两条（test_drone、test_model_props）也在两个运行时上各跑一遍；
# mock/test_drone_asset.py（assets/drone/prepare.py）；o-5M 自己的 7 个回归测试（导入器改了）。要显卡；约 1 分半。
# 真模型不在仓库里，这些测试用的都是自己拼的 GLB。
# KosmicKrisp 上没有时间戳，drone_test 的第 9 项自己跳过。
#
# 用法：bash run_tests.sh
set -euo pipefail
# 验证层的消息在标准输出上（12 月 15 日做 C20 后半时查明：起先只数标准错误，恒为 0；存下来的输出整个搜过，确实一条也没有），
# 这里把两个流合在一起数。

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
BUILD="$ROOT/renderer/build"
KK=/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json
export PENELOPEIA_GPU_TEST_VALIDATE=1
cd "$ROOT"

count_vuid() { grep -c "VUID-\|Validation Error\|Validation Warning" "$1" || true; }

TMP=$(mktemp -d /tmp/penelopeia_c18b_tests.XXXXXX)
trap 'rm -rf "$TMP"' EXIT

{
    echo "# penelopeia_drone_test，$(date '+%Y-%m-%d %H:%M')，$(sysctl -n hw.model)（$(sysctl -n machdep.cpu.brand_string)，macOS $(sw_vers -productVersion)）"
    echo "# 构建：$(git describe --always --dirty)；两个运行时都开验证层"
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

for runtime in moltenvk kosmickrisp; do
    {
        echo "# mock/test_flight_play.py 的 test_drone 和 test_model_props，$(date '+%Y-%m-%d %H:%M')，构建 $(git describe --always --dirty)"
        if [ "$runtime" = kosmickrisp ]; then
            echo "# KosmicKrisp（VK_ICD_FILENAMES=${KK}）"
            VK_ICD_FILENAMES="$KK" python3 -m unittest mock.test_flight_play.FlyTests.test_drone \
                mock.test_flight_play.FlyTests.test_model_props -v 2>&1
        else
            echo "# MoltenVK"
            python3 -m unittest mock.test_flight_play.FlyTests.test_drone mock.test_flight_play.FlyTests.test_model_props -v 2>&1
        fi
    } > "$HERE/e2e_$runtime.txt"
done

{
    echo "# mock/test_drone_asset.py（assets/drone/prepare.py），$(date '+%Y-%m-%d %H:%M')"
    python3 -m unittest mock.test_drone_asset -v 2>&1
} > "$HERE/drone_asset.txt"

# o-5M 自己的 7 个回归测试：导入器（O5MModelAsset）改了，它那份 build 先重编
/opt/homebrew/bin/cmake --build "$ROOT/third_party/o-5M/build" > /dev/null 2>&1
{
    echo "# o-5M 自己的回归测试（ctest --test-dir third_party/o-5M/build），$(date '+%Y-%m-%d %H:%M')，构建 $(git -C "$ROOT" describe --always --dirty)"
    /opt/homebrew/bin/ctest --test-dir "$ROOT/third_party/o-5M/build" --output-on-failure 2>&1
} > "$HERE/o5m_tests.txt"

echo "构建：$(git describe --always --dirty)" > "$HERE/build.txt"
echo "写好了：drone_test.txt、e2e_moltenvk.txt、e2e_kosmickrisp.txt、drone_asset.txt、o5m_tests.txt、build.txt"
grep -h "\[PASS\]\|\[FAIL\]\|^Ran \|^OK\|FAILED\|tests passed" "$HERE/drone_test.txt" "$HERE"/e2e_*.txt "$HERE/drone_asset.txt" "$HERE/o5m_tests.txt"
