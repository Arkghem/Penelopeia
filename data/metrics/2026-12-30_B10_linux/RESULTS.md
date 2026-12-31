# B10 第二步：Linux 容器编译与测试（2026-12-30，最终全绿 12-31）

目的：渲染器的三处 Linux 分支 12 月 11 日写好后从未在 Linux 上编过（B10 第二步）。在 Mac 上的 Linux 容器里真编一遍、跑测试，赶在 G4 上真机之前排掉编译和运行时问题。方案按路线图定：Docker 容器、arm64 镜像、GPU 测试用 Mesa lavapipe 软件渲染。

**结论：能编、能跑、测试全过。** 12 月 30 日修掉 18 处（含 2 处 clang 从不报警的真 bug 和 1 处让"初始化后任何异常都变 SIGSEGV"的默认编译选项），容器 ctest 19/20；12 月 31 日又修掉 mock 测试里 3 处对显示速率/光照状态敏感的脆断言，**容器 ctest 20/20 全过 + dump_beats 3/3 + o-5M 回归 7/7**（最终全绿的日志在 `data/metrics/2026-12-31_B10_linux/`，跨午夜被 run.sh 写进了按天的目录），Mac 上 flight_play 16 条也全过。

## 1. 工具

- `renderer/docker/Dockerfile`：ubuntu:24.04（arm64）。apt 装 build-essential、cmake、ninja、pkg-config、python3(+numpy)、libglfw3-dev、libglm-dev、libturbojpeg0-dev、libvulkan-dev、mesa-vulkan-drivers（lavapipe）、vulkan-tools、libshaderc-dev、fonts-dejavu-core、fonts-noto-cjk；另从源码装 libjpeg-turbo 3.1.2 到 /usr/local（发行版都没有 TurboJPEG 3 的包，见 §3.4；tarball 由 run.sh 在宿主机下载、COPY 进来，BuildKit 里连不上 GitHub）。
- `renderer/docker/run.sh`：`build` / `test` / `o5m` / `shell` / `clean` 五个动作。关键设计：仓库 bind-mount 进 /Penelopeia，`renderer/build` 和 `third_party/o-5M/build` 用 named volume 盖住——渲染器编在被盖住的 `renderer/build` 里，mock/ 里写死的 `renderer/build/penelopeia_*` 路径指到 Linux 二进制，Mac 的两个构建缓存原样不动；容器以宿主 uid 跑（脚本每次先把 volume 属主 chown 成宿主用户，named volume 新建时是 root）。
- 配置参数：`-DPython3_EXECUTABLE=/usr/bin/python3`（探到 numpy 和引擎的 control.py，camera_cpp 正常注册）、`-DCMAKE_DISABLE_FIND_PACKAGE_libjpeg-turbo=TRUE`（见 §3.3）。
- dump_beats 在 CMakeLists 里写死 `TIMEOUT 120`（Mac 上够），lavapipe 软渲染下不够：从 ctest 里 `-E` 排除，改直接跑 `python3 mock/test_dump_beats.py -v`。

## 2. 结果

构建：GCC 13.2 全量 137 个编译单元零错误；GCC 警告去重后 14 条，全部良性（9 条 `-Wmissing-field-initializers`——测试里聚合初始化少写了成员；3 条 `-Wrange-loop-construct`——范围 for 里结构化绑定按值拷贝；1 条 `-Wformat-truncation`——Metrics.cpp 的 snprintf；1 条 post_test 的 missing-field）。clang（Mac）侧零错误零警告。

ctest（lavapipe，20 项 + dump_beats 单独跑）：

| 组 | 结果 |
|---|---|
| 纯 CPU：wire_cpp、net_cpp、camera_cpp、pacer、camera、flight、lighting、framebuffer、decoder | 9/9 过 |
| GPU 逐像素：gpu_timer、warp、beatdump、drone、post、motion、dissolve | 7/7 过（lavapipe 上逐像素判据全过；gpu_timer 实测 38.9 秒，时间戳在 lavapipe 上可用） |
| Python 端到端：flight_play、throttle_play、key_latency、startup_play | 4 个里 3 个整遍过；flight_play 16 条里 3 条失败（见 §5） |
| dump_beats（直接跑，3 条） | 3/3 过（拒绝路径的消息和退出码都对） |
| o-5M 自己的 7 个回归测试 | 7/7 过——比预期好：接入说明里预期 4 个旧测试在 lavapipe 上会因 VK_KHR_portability_subset 挂（KosmicKrisp 上如此），实际全过 |

Mac 侧无回归：clang 全量重编零错误零警告，Mac 全量 ctest 20/21——flight_play 的失败是 §5 的 3 条位置断言（与本轮改动无关，stash 回 C22 源码复现），另偶发渲染器退出超时（第一次全量只有 test_post_columns 一条、之后单独重跑轮换成 test_model_props/test_motion_columns，关掉 Docker Desktop 后依旧轮换）——超时的测试各次运行轮换、本轮改动不触及呈现/退出路径、AGENTS 里有偶发超时的先例，判为机器负载波动，待本人下次跑测试时留意。

## 3. 排掉的雷（GCC / Linux 与 clang / macOS 的差别）

**编译错误（clang 容忍、GCC 拒绝）：**
1. `main.cpp` Metrics::Config 的指定初始化器不按声明序——GCC 执行 C++20 的顺序要求，clang 放行。重排到声明序。
2. `O5MRendergraphType.h` / `O5MShaderResource.h`：`vk::raii::X` 到 `vk::X` 的隐式转换 ×5（三元、getter 返回）——Mac 的 vulkan-hpp 1.4.350 的 raii 类带隐式转换运算符，Ubuntu 24.04 的 1.3.275 没有。改成显式解引用 `*`（两版都有、行为逐位不变）。
3. `O5MRendergraphType.h`：`toImageUsage`/`toBufferUsage` 的 switch 后没有 return（全覆盖的枚举也要求函数末尾有返回）——GCC 报 control-reaches-end。补 throw。
4. `GpuTimer.cpp`：`QueryPool::getResults` 的 (offset,size,pData) 直返重载 1.3.x 没有。换成两版都有的 DataType 模板重载，结构化绑定对 1.3.x 的 pair 和 1.4.x 的 ResultValue 都成立。
5. `wire_test.cpp`：`Line::field` 的 `long long`/`unsigned long long` 重载遇到 `int64_t` 二义——macOS 上 int64_t 是 long long、glibc 上是 long。补 `long`/`unsigned long` 两个重载。
6. `O5MRendergraph.cpp`：缺 `#include <queue>`（libc++ 传递包含、libstdc++ 不含）。
7. `O5MDevice.cpp` / `O5MRendergraph.cpp`：`vk::ImageMemoryBarrier`/`vk::BufferMemoryBarrier` 的指定初始化器序 ×3。按声明序重排。
8. `O5MRendergraph.cpp`：`createImageView2D(owned.image[inst])` raii 隐式转换。解引用。
9. `O5MRendergraph.cpp`：`PhysicalResource` 的 variant 默认构造——GCC 13 的 libstdc++ 在"类成员经默认构造链实例化"的语境下把 `variant()` 误判成 deleted（独立变量能编、当成员经 unordered_map/operator[] 链就报错；clang 正常）。两处使用点改成聚合初始化 / `at()`，不动聚合身份。
10. `tex_verify.cpp`（o-5M 测试）：`{ *descLayout }` 撞上 ArrayProxyNoTemporaries 删掉的 initializer_list&& 重载；`descSets.front()` raii 隐式转换。改显式 ArrayProxy + 解引用。

**运行时 bug（真问题，GCC 警告抓出、clang 不报）：**
11. **`Hud.cpp` 字体候选的悬垂 initializer_list**：先声明成员再从临时大括号列表赋值，底层临时数组随赋值语句结束销毁——Linux 上 HUD 一启动就是悬垂指针。改成声明即初始化的 `static const`（静态存储期的 initializer_list 底层数组随对象常驻）。这条在 Mac 上同样是悬垂（UB），只是侥幸没炸。`-Winit-list-lifetime` 抓的。
12. **`O5MRendergraphType.h` 未初始化的返回路径**：switch 全覆盖但函数末尾没有返回（§3 第 3 条补的 throw 同时消掉 UB）。

**依赖与构建坑（G4 上也要照做）：**
13. **TurboJPEG 3 没有任何发行版打包**（Ubuntu 24.04/25.10、Debian 13 的 `libturbojpeg0-dev` 都是 2.1.5，没有 tj3 API），渲染器必须源码装 libjpeg-turbo ≥3（注意上游 CMake 默认前缀是 `/opt/libjpeg-turbo`，要显式 `-DCMAKE_INSTALL_PREFIX=/usr/local`）。
14. **Ubuntu 自带一份坏的 libjpeg-turbo CMake 配置**（libturbojpeg0-dev 带的 config 引用不存在的 `libjpeg.so.8.2.2`，`find_package` 直接报错、轮不到 pkg-config 兜底）——配置加 `-DCMAKE_DISABLE_FIND_PACKAGE_libjpeg-turbo=TRUE` 强制走 `turbojpeg.pc`（Debian 的 pc 文件名是 `libturbojpeg.pc`，正是渲染器找的第二个名字）。
15. **Ubuntu 没有 shaderc 的 CMake 配置**，o-5M 的 fallback 原来找 `shaderc_combined`（SDK 的全合一静态库）；Debian 的 `shaderc_combined.a` 依赖独立的 SPIRV-Tools/glslang、单独链接必炸（spvtools 符号全 undefined）。o-5M 的 fallback 改成按平台：Apple 先 combined（Mac 的 combined 是自足的），其它先 `shaderc` 共享库（依赖记录在 so 里）。
16. **Ubuntu 24.04 的 GCC 默认开 `-fstack-clash-protection`，`run()` 的 6.5 KB 大帧探测破坏异常展开**：所有"初始化完成后抛出的异常"（留图目录拒绝、无人机文件缺失等）都展开不到 main 的 catch，以 SIGSEGV/terminate 收场；初始化之前抛的异常正常。定位链：gdb 在 throw 点看帧链 → run 的 saved LR 是垃圾（0x10）→ 观察点抓到写入者是 run 入口的栈探测循环（`cmp sp, x13; b.ne`，帧大小 0x1970）→ Release+ASan 无内存错误报告（不是栈溢出，是探测与展开的相互作用）→ `-fno-stack-clash-protection` 后拒绝路径干净退出。已在 `renderer/CMakeLists.txt` 对 GCC/Linux 显式关闭（这个加固针对不可信输入，渲染器不适用）。

**网络与镜像（容器特有的脚手架问题）：** Docker Hub 被墙（daocloud 镜像源拉基础镜像）；BuildKit 里 GitHub 和国内 apt 镜像都连不上，apt 用官方 ports.ubuntu.com + 重试 8 次反而稳定；libjpeg-turbo 的 tarball 由宿主机下载后 COPY 进镜像。

## 4. 给 G4 的清单

1. apt 包清单照 Dockerfile（x86_64 包名相同；vulkan-headers 在 24.04 不存在，头文件随 libvulkan-dev）。
2. libjpeg-turbo ≥3 源码装到 /usr/local（见 §3.13）。
3. 配置参数 `-DCMAKE_DISABLE_FIND_PACKAGE_libjpeg-turbo=TRUE`（见 §3.14）。
4. `-fno-stack-clash-protection` 已进 `renderer/CMakeLists.txt`（GCC/Linux 自动生效），目标机器不用手动加。
5. 中文字体装 `fonts-noto-cjk`（HUD 的 Linux 字体候选路径），找不到时 HUD 自动英文。
6. arm64 与 x86_64 的差别本轮没验（容器是 arm64）——x86_64 上 GCC 的行为应当一致，但 G4 首次构建按 §3 的清单核对一遍。
7. 容器脚本可直接复用：`bash renderer/docker/run.sh build && bash renderer/docker/run.sh test`。

## 5. 脆断言的修复（12 月 31 日本人定"把所有影响正常运行的 bug 尝试修复"）

§5 原来的三条遗留失败全部修掉，修的都是测试的脆性、不是渲染器：

1. **flight_play 的两条位置断言**（"机体的上边在画面上 320，针孔投影 308.7"）。根因是检测器：立方体自发光是洋红（r≈b、g≈0），但 C19/C22 的解算光照往上面叠白光——朝上的顶面实测 g 到 85 以上，老的 `g<60` 绝对阈值把整个顶面漏掉；手动复现（墙钟与 `--flight-fixed-step` 逐字节一致、左右下边全对、`--no-image-light` 时盒子分毫不差）排除了几何和节奏的因素。修法：`mock/test_flight_play.py` 的 `magenta_bbox` 改成靠洋红的色相特征判——`min(r,b) > 180`（自发光经色调映射仍 ≥235，溶解颗粒 0.12 最暗 ~214；卡上暗紫杂点 ~110 被排除）、`|r−b| ≤ 15`（色调映射保色调；卡的紫色 |r−b|=40）、`min(r,b) − g > 40`（卡上近白像素 ~1）。中间试过 `g<120` 和 `min(r,b)−g>40` 两版都不稳（后者又暴露 C20 的色调映射在亮场景把 r/b 压到 240 以下、老门槛 `r>240` 也失守），三特征版在悬停、重置冻结帧（亮场景）、重置后第一帧、起飞中帧四张截图上 bbox 和面积比全部到位。
2. **flight_play 的时序余量**（lavapipe 上"按 R 后画面停了 35 拍" < 60）：语义本来就是"停 ≥1 秒"（攒起步深度），拍数隐含了 60 fps 的显示——lavapipe 上屏慢（实测 ~39 fps），同一面墙钟窗口里拍数少。改成按 `t_submit_ns` 的墙钟时长判（≥0.9 秒，留节拍抖动），平台无关。
3. **flight_play 的留图覆盖**（lavapipe 上 reset+60=439 拍没有留图）：`--duration-s 14` 也隐含了显示速率，439 拍在慢显示下走不到。提到 20 秒（Mac 上多 6 秒）。

修完的验证：Mac 上 flight_play 16 条全过（2026-12-31 00:0x，两次）；容器 ctest 20/20 + dump_beats 3/3（`data/metrics/2026-12-31_B10_linux/`）。

**旧的遗留记录（保留作证据链）：**

1. **flight_play 的两条位置断言**（`test_drone`、`test_drone_big_stream`："机体的上边在画面上 320，针孔投影 308.7"）。证据链：
   - Mac 上 stash 掉本轮全部改动（回到 C22 源码）复现；全新 Linux 容器（lavapipe，无 MoltenVK、无 macOS）复现——不是 Mac 环境特有，是"当前代码 + 当前 mock 的确定性行为"；
   - 手动实验：墙钟与 `--flight-fixed-step` 的截图逐字节一致 → 不是物理步长/节奏问题；
   - 截图数值：左、右、下边与投影全部吻合（差 <4 px），只有上边差 11.3 px——量的高度 59 px 对期望 70 px；
   - 顶面画了：颜色 (244, 85, 243)——测试的洋红检测要求 g<60，顶面朝上被解算光照加亮约 30 个灰阶逃出阈值；`--no-image-light` 或 `--no-specular-env` 时盒子分毫不差（309 对 308.74）；
   - 与 12 月 16 日"flight_play 16 条过"的记录矛盾，源码逐字相同（stash 验证）下已无法在源码层面解释。
   可选的修法（本人定）：这三条量几何的测试加 `--no-image-light`（几何与光照无关，语义不变）；或放宽检测器的 g 阈值。
2. **flight_play 的一条时序余量**（`test_drone_after_reset`："按 R 以后画面停了 35 拍"，判据 ≥60）——lavapipe 上屏比 Mac 慢，同样的引擎再生窗口里拍数变少，环境差异非 bug。
3. lavapipe 上跑得慢：dump_beats 14 秒（Mac 上 1 秒内）、flight_play 全套 4.5 分钟——软渲染的预期，非问题。
4. Mac 上端到端测试偶发"渲染器 N 秒还没有退出"，各次运行轮换不同的测试（post_columns → model_props/motion_columns），Docker Desktop 开关无关；机器活跃时（load >2、多用户在线）更容易出现，AGENTS 有偶发超时的先例。test_fly 在忙机器上还见过一次"找不到引擎重开边界"的 StopIteration（时间窗没走完）。跑测试要机器空着。

## 6. 环境记录

- 容器：Docker Desktop（本次测试中首次开启），ubuntu:24.04 arm64，GCC 13.2.0，Mesa lavapipe（Vulkan 1.3），libshaderc（apt，共享库），libjpeg-turbo 3.1.2（源码）。
- Mac：clang(Apple) arm64，vulkan-hpp 1.4.350 + MoltenVK/KosmicKrisp，Homebrew jpeg-turbo 3.2.0（9 月 14 日装，测试绿测之后未变过）。
- 原始日志：同目录 configure.log、build.log、warnings.txt、ctest.log、dump_beats.log、o5m_build.log、o5m_ctest.log。
