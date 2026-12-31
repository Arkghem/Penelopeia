#!/usr/bin/env bash
# B10 第二步：在 Mac 上的 Linux（arm64）容器里编译渲染器、跑测试。
# 路线图见 docs/讨论纪要与路线图.md 冲刺 2 的 B10；镜像见同目录 Dockerfile。
# 用法（在仓库根目录执行）：
#   bash renderer/docker/run.sh build    # 构建镜像
#   bash renderer/docker/run.sh test     # 配置 renderer/build（容器里的 volume）、全量编译、ctest，输出写 data/metrics/<日期>_B10_linux/
#   bash renderer/docker/run.sh o5m      # o-5M 自己的 7 个回归测试（预期 4 个挂：旧测试无条件启用
#                                        #   VK_KHR_portability_subset，lavapipe 没有这个扩展，
#                                        #   见 third_party/o-5M/接入说明.md；和 KosmicKrisp 上一样 3 个过）
#   bash renderer/docker/run.sh shell    # 进容器排查
#   bash renderer/docker/run.sh clean    # 删镜像和 named volume
#
# 挂载的两个 named volume 是关键：仓库 bind-mount 进 /Penelopeia，但 renderer/build
# 和 third_party/o-5M/build 用空 volume 盖住——渲染器就编在被盖住的 renderer/build 里，
# Python 端到端测试写死的 renderer/build/penelopeia_renderer 指到 Linux 的二进制，
# Mac 这边两个构建缓存原样不动。
set -u
set -o pipefail

IMAGE=penelopeia-b10:latest
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/data/metrics/$(date +%F)_B10_linux"

MOUNTS=(
  -v "$ROOT":/Penelopeia
  -v penelopeia_b10_renderer_build:/Penelopeia/renderer/build
  -v penelopeia_b10_o5m_build:/Penelopeia/third_party/o-5M/build
)
ENV_ARGS=(
  -e HOME=/tmp/h
  -e GIT_CONFIG_COUNT=1
  -e GIT_CONFIG_KEY_0=safe.directory
  -e GIT_CONFIG_VALUE_0=/Penelopeia
)

run_in() { docker run --rm -u "$(id -u):$(id -g)" "${MOUNTS[@]}" "${ENV_ARGS[@]}" -w /Penelopeia "$IMAGE" bash -c "$1"; }

# named volume 新建时根目录是 root 属主，容器里以本机 uid 跑 cmake 会写不进去；
# 每次先把属主改成宿主用户（幂等，开销可忽略）
docker run --rm -u 0 -v penelopeia_b10_renderer_build:/v1 -v penelopeia_b10_o5m_build:/v2 "$IMAGE" \
  chown -R "$(id -u):$(id -g)" /v1 /v2 >/dev/null 2>&1 || true

case "${1:-}" in
  build)
    # BuildKit 里连不上 GitHub，tarball 由宿主机下载（进不了 git，见 .gitignore 的 renderer/docker/*.tar.gz）
    TAR="$ROOT/renderer/docker/libjpeg-turbo-3.1.2.tar.gz"
    if [ ! -f "$TAR" ]; then
      echo "== 下载 libjpeg-turbo 3.1.2 tarball"
      curl -fL --retry 8 -o "$TAR" https://codeload.github.com/libjpeg-turbo/libjpeg-turbo/tar.gz/refs/tags/3.1.2
    fi
    docker build -t "$IMAGE" "$(cd "$(dirname "$0")" && pwd)"
    ;;
  test)
    mkdir -p "$OUT"
    # 构建目录就是 renderer/build（被 named volume 盖住的那个）：mock/ 里的 Python 测试把二进制
    # 路径写死成 renderer/build/penelopeia_*，编在这里它们才能找到；Mac 的构建缓存被 volume 盖住、
    # 原样不动。
    # -DCMAKE_DISABLE_FIND_PACKAGE_libjpeg-turbo=TRUE：Ubuntu 的 libturbojpeg0-dev 自带一份
    # 坏的 libjpeg-turbo CMake 配置（引用不存在的 libjpeg.so.8.2.2），CONFIG 那条路直接报错；
    # Linux 上本来就该走 Debian 的 turbojpeg.pc，用渲染器预留的开关跳过它。
    run_in 'cmake -S renderer -B renderer/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_DISABLE_FIND_PACKAGE_libjpeg-turbo=TRUE' \
      2>&1 | tee "$OUT/configure.log" || { echo "configure 失败，中止"; exit 1; }
    run_in 'cmake --build renderer/build' \
      2>&1 | tee "$OUT/build.log" || { echo "编译失败，中止"; exit 1; }
    grep -i "warning" "$OUT/build.log" | sort -u > "$OUT/warnings.txt" || true
    echo "== GCC 警告去重后 $(wc -l < "$OUT/warnings.txt") 行，见 warnings.txt"
    # dump_beats 在 CMakeLists 里写死 TIMEOUT 120（Mac 上够），lavapipe 软渲染下不够；
    # 从 ctest 排除，直接跑同一条测试、不限时
    run_in 'ctest --test-dir renderer/build --output-on-failure --timeout 1200 -E dump_beats' \
      2>&1 | tee "$OUT/ctest.log"
    run_in 'python3 mock/test_dump_beats.py -v' \
      2>&1 | tee "$OUT/dump_beats.log"
    echo "== 输出目录：$OUT"
    ;;
  o5m)
    run_in 'cmake -S third_party/o-5M -B third_party/o-5M/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build third_party/o-5M/build' \
      2>&1 | tee "$OUT/o5m_build.log"
    run_in 'ctest --test-dir third_party/o-5M/build --output-on-failure --timeout 600' \
      2>&1 | tee "$OUT/o5m_ctest.log"
    ;;
  shell)
    docker run --rm -it -u "$(id -u):$(id -g)" "${MOUNTS[@]}" "${ENV_ARGS[@]}" -w /Penelopeia "$IMAGE" bash
    ;;
  clean)
    docker rmi "$IMAGE" || true
    docker volume rm penelopeia_b10_renderer_build penelopeia_b10_o5m_build || true
    ;;
  *)
    sed -n '2,15p' "$(cd "$(dirname "$0")" && pwd)/run.sh" | grep -E '^#(\s|$)' | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
