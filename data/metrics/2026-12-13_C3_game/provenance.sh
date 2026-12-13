#!/usr/bin/env bash
# 记下这一批数据是哪个构建跑出来的。用法：bash provenance.sh <仓库根目录> <输出文件>
set -euo pipefail
cd "$1"
H=$(git rev-parse --short HEAD)
{
    echo "提交："
    git log -n 1 --oneline
    echo "git describe --always --dirty："
    git describe --always --dirty
    echo "渲染器二进制里的 client_build："
    grep -a -m1 -o "${H}[-a-z]*" renderer/build/penelopeia_renderer
    echo "配置和构建（输出里没有 warning 字样就是零警告）："
    /opt/homebrew/bin/cmake -S renderer -B renderer/build -G Ninja -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -1
    /opt/homebrew/bin/cmake --build renderer/build 2>&1 | tail -1
    date "+%Y-%m-%d %H:%M:%S"
} > "$2"
