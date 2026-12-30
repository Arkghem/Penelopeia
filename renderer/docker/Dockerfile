# B10 第二步：在 Mac 上的 Linux（arm64）容器里编译渲染器、跑测试。
# 用法见 renderer/docker/run.sh；G4 在目标机器上的构建不用容器，
# 依赖清单抄这里的 apt 包（目标机器若是 x86_64，包名一样）。
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
# 官方源在国内不通，换阿里云镜像（24.04 用 deb822 格式的 ubuntu.sources）
RUN sed -i 's|http://archive.ubuntu.com|http://mirrors.aliyun.com|g; s|http://security.ubuntu.com|http://mirrors.aliyun.com|g; s|http://cn.archive.ubuntu.com|http://mirrors.aliyun.com|g' /etc/apt/sources.list.d/ubuntu.sources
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
