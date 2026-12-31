# B10 第二步：在 Mac 上的 Linux（arm64）容器里编译渲染器、跑测试。
# 用法见 renderer/docker/run.sh；G4 在目标机器上的构建不用容器，
# 依赖清单抄这里的 apt 包（目标机器若是 x86_64，包名一样）。
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
# 不换 apt 源：官方 ports.ubuntu.com 在容器里实测是通的（换国内镜像在 BuildKit 里反而全部超时），
# 只加 apt 重试，扛偶发断流。G4 在目标机器上如果源不通，再按那台机器的网络换。
RUN echo 'Acquire::Retries "8";' > /etc/apt/apt.conf.d/80-retries
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
        git \
        pkg-config \
        python3 \
        python3-numpy \
        libglfw3-dev \
        libglm-dev \
        libturbojpeg0-dev \
        libvulkan-dev \
        mesa-vulkan-drivers \
        vulkan-tools \
        libshaderc-dev \
        fonts-dejavu-core \
        fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

# 渲染器用 TurboJPEG 3 的 API（tj3Init 等），而 Ubuntu/Debian 打的包到 25.10 为止都还是
# 2.1.5（24.04 的 libturbojpeg0-dev 甚至自带一份引用不存在文件的坏 CMake 配置），所以
# 从源码把 3.x 装进 /usr/local——目标机器（G4）上也要装它，见 run.sh 和 RESULTS.md。
# WITH_SIMD=0 省掉汇编工具链，容器里解码速度不作数。tarball 由宿主机下载后 COPY 进来
#（BuildKit 里连不上 GitHub），run.sh 的 build 步骤负责下载。
ENV PKG_CONFIG_PATH=/usr/local/lib/pkgconfig
COPY libjpeg-turbo-3.1.2.tar.gz /tmp/
RUN cd /tmp && tar xzf libjpeg-turbo-3.1.2.tar.gz \
    && cmake -S /tmp/libjpeg-turbo-3.1.2 -B /tmp/ljt-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWITH_SIMD=0 -DCMAKE_INSTALL_PREFIX=/usr/local \
    && cmake --build /tmp/ljt-build -j"$(nproc)" \
    && cmake --install /tmp/ljt-build \
    && rm -rf /tmp/libjpeg-turbo-3.1.2 /tmp/ljt-build /tmp/libjpeg-turbo-3.1.2.tar.gz
