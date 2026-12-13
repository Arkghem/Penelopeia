#!/usr/bin/env bash
# stb_image_write 压一张 832x464 的真帧要多久（2026-12-13）：逐拍留图写 PNG 用的是它（o-5M 带的那一份）。
# 输入取 C1 留下的真帧截图 data/metrics/2026-12-13_C1_foreground/images/replay_lake.png（832x464，湖，带 HUD），
# 先用 Pillow 还原成 RGBA，再拿 stb 在各个压缩级别上各压三遍。只是量级，不是报告里的数。
#
# 用法：bash png_bench.sh [仓库根目录]      输出写进 png_bench.txt
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${1:-$(cd "$HERE/../../.." && pwd)}
TMP=$(mktemp -d /tmp/penelopeia_png_bench.XXXXXX)
trap 'rm -rf "$TMP"' EXIT

python3 - "$ROOT/data/metrics/2026-12-13_C1_foreground/images/replay_lake.png" "$TMP/frame.rgba" <<'PY'
import sys
from PIL import Image
im = Image.open(sys.argv[1]).convert("RGBA")
open(sys.argv[2], "wb").write(im.tobytes())
print(f"输入：{sys.argv[1]}，{im.size[0]} x {im.size[1]}，RGBA {len(im.tobytes())} 字节")
PY
c++ -O2 -std=c++20 -I"$ROOT/third_party/o-5M/third_party/stb/include" "$HERE/png_bench.cpp" -o "$TMP/bench"
"$TMP/bench" "$TMP/frame.rgba" | sed "s#$TMP/##"
