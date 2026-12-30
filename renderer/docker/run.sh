#!/usr/bin/env bash
# B10 第二步：在 Mac 上的 Linux（arm64）容器里编译渲染器、跑测试。
# 路线图见 docs/讨论纪要与路线图.md 冲刺 2 的 B10；镜像见同目录 Dockerfile。
# 用法（在仓库根目录执行）：
#   bash renderer/docker/run.sh build    # 构建镜像
#   bash renderer/docker/run.sh test     # 配置 renderer/build-linux、全量编译、ctest，输出写 data/metrics/<日期>_B10_linux/
#   bash renderer/docker/run.sh o5m      # o-5M 自己的 7 个回归测试（预期 4 个挂：旧测试无条件启用
#                                        #   VK_KHR_portability_subset，lavapipe 没有这个扩展，
#                                        #   见 third_party/o-5M/接入说明.md；和 KosmicKrisp 上一样 3 个过）
#   bash renderer/docker/run.sh shell    # 进容器排查
#   bash renderer/docker/run.sh clean    # 删镜像和 named volume
#
# 挂载的两个 named volume 是关键：仓库 bind-mount 进 /Penelopeia，但 renderer/build
# 和 third_party/o-5M/build 用空 volume 盖住——Python 端到端测试把二进制路径写死成
# renderer/build/penelopeia_renderer（mock/test_flight_play.py 等），盖住后它指到容器里
# 编出的 Linux 二进制，Mac 这边两个构建缓存和 build-linux 都原样不动。
set -u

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

case "${1:-}" in
  build)
    docker build -t "$IMAGE" "$(cd "$(dirname "$0")" && pwd)"
    ;;
  test)
    mkdir -p "$OUT"
    run_in 'cmake -S renderer -B renderer/build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3' \
      2>&1 | tee "$OUT/configure.log" || { echo "configure 失败，中止"; exit 1; }
    run_in 'cmake --build renderer/build-linux' \
      2>&1 | tee "$OUT/build.log"
    grep -i "warning" "$OUT/build.log" | sort -u > "$OUT/warnings.txt" || true
    echo "== GCC 警告去重后 $(wc -l < "$OUT/warnings.txt") 行，见 warnings.txt"
    run_in 'ctest --test-dir renderer/build-linux --output-on-failure --timeout 1200' \
      2>&1 | tee "$OUT/ctest.log"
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
    rm -rf "$ROOT/renderer/build-linux"
    ;;
  *)
    sed -n '2,15p' "$(cd "$(dirname "$0")" && pwd)/run.sh" | grep -E '^#(\s|$)' | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
