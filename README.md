# Penelopeia

把 [LingBot-World 2.0 Small（1.3B）](https://huggingface.co/robbyant/lingbot-world-v2-1.3b-causal-fast) 生成的神经视频流当作一层背景，接进一个按 60 Hz 跑的 Vulkan 实时渲染器，再在上面做一个最小的可玩闭环。

计算机图形学期末项目，做的是 [`AI Option.pdf`](AI%20Option.pdf) 里的“AI 选项”，单人，2026 年 12 月 7 日到 27 日。**项目进行中**，做到哪一步见[路线图与现状](#路线图与现状)。

![真模型的画面和 HUD](docs/images/readme_window.png)

真模型的帧（lake 场景）从云端的 RTX 5090 经桥接和 SSH 隧道到 Mac 上的渲染器，2026 年 12 月 11 日。左边是 HUD：渲染 60.0 帧/秒，神经层播放 16.0 帧/秒，缓冲 8/12 帧，欠载 0。右下角是按键叠层。

## 要解决什么问题

LingBot-World 2.0 是动作条件的世界模型：给它一段文本、一张起始图和一串相机位姿，它按位姿一帧一帧地生成画面。世界不是建出来的几何，是模型“拍”出来的。代价是速度：单张 RTX 5090 上每秒约 16 帧，而且每秒才交出一批 16 帧（下文叫一个 chunk），从开始生成一个 chunk 到它上屏要一秒多。

实时渲染器习惯的是另一套节奏：每秒 60 帧，从输入到画面只隔几帧。这个仓库是两者之间的适配层，主要是四件事：

1. **缓冲和节奏。** 帧一秒才到一批，中间不能断，也不能越积越多。
2. **相机和延迟遮掩。** 玩家已经转了，屏上还是按一秒前的位姿生成的画面，要先让它跟上。
3. **逐段打点。** 一秒多的延迟花在哪一段，要量出来。
4. **接入方式。** 引擎的源码一行不改，只经它留的钩子接进去。

玩法闭环排在最后，还没有开始。方案见 [`docs/游戏提案.md`](docs/游戏提案.md)：在程序生成的地形里找三处目标，借地标和测绘道具把它们标到小地图上；自动判定、胜负、重开。

## 怎么接的

三个部分。引擎在 GPU 上出帧，桥接把帧取出来、编码、发出去，渲染器收下来、按自己的节奏上屏。

```
引擎    LingBot-World 2.0 1.3B：DiT 4 步 → 分块 VAE 解码 → 每个 chunk 16 帧（832×464）
桥接    取帧 → JPEG 编码 → 发送；回显 ACK
渲染器  收线程 → 解码线程 → 抖动缓冲 → 节拍器（60 Hz）→ 纹理环 → 重投影 → 合成 + HUD
```

桥接是一个 Python 进程，把引擎当库导入。渲染器开着 `--poses` 时，每个 chunk 开头注入 4 个由客户端算出的相对位姿。

桥接和渲染器之间是一条 TCP 连接，上面走带长度前缀的小端二进制消息，逐字段的说明在 [`protocol/PROTOCOL.md`](protocol/PROTOCOL.md)，权威实现是 [`protocol/wire.py`](protocol/wire.py)。

| 方向 | 消息 | 内容 |
|---|---|---|
| 桥接 → 渲染器 | `FRAME` | 每帧一条，头部带 chunk 号、帧内序号和三个时间戳（开始生成、解码完成、发出）。每帧自包含，丢一帧不影响其他帧 |
| | `STATS` | 每个 chunk 一条：引擎的分段计时、队列深度、显存 |
| | `ACK` | 每个 chunk 一条：引擎这次采样实际消费的输入，以及实际用的 4 个位姿（回显） |
| 渲染器 → 桥接 | `CONTROL` | 每个显示帧一条：按键、鼠标位移、客户端的缓冲深度、4 个相对位姿、重开和暂停的标志 |
| | `PING` / `PONG` | 每秒 5 次，用来估两台机器的时钟偏移 |

## 图形这边

**缓冲和节奏由客户端管。** 渲染器四个线程：收线程只做 `recv` 和切包；解码线程把 JPEG 解成 RGBA，放进抖动缓冲；主线程在 60 Hz 的节拍上取帧、上传纹理、画一帧；发线程写 `CONTROL` 和 `PING`。神经层按 16 帧/秒上屏，所以每个神经帧大约显示 3.75 拍。真模型的 16 帧不是均匀到的：它们集中在约 300 毫秒的窗口里，随后约 644 毫秒没有帧，缓冲深度自然呈锯齿。缓冲目标 500 毫秒时，上限低于这个锯齿的振幅，28 秒里欠载 16 次（欠载：缓冲里没有帧可放，只能重复上一帧）；提到 750 毫秒是 0 次（[A4](data/metrics/2026-12-08_A4/RESULTS.md)）。解一帧 832×464 的 JPEG，libjpeg-turbo 的中位数是 1.75 毫秒，不是瓶颈。

**相机位姿由客户端算。** 键盘和鼠标在客户端变成一条相机轨迹：平移是临界阻尼弹簧，转向有每秒 45° 的角速度上限（也就是模型的上限），朝向没有滚转。每条 `CONTROL` 带的 4 个位姿是这条轨迹在一段窗口上的四等分，窗口的末尾由 `ACK` 的回显对齐，所以玩家的每一段运动恰好被引擎用一次，两边不会渐渐错开。单步公式和常数取自引擎，拿引擎自己的规划器对拍过：705 组输入，最大差 5×10⁻¹⁰（[B4](data/metrics/2026-12-10_B4_reproject/RESULTS.md)）。

**重投影遮住延迟。** 屏上这一帧是按相机 A 的位姿生成的，玩家此刻的相机在 B，两者相差的角度就是要盖住的量。渲染器按 A→B 的旋转把画面重新采样：针孔模型下，像素换成射线、乘 `R_A⁻¹·R_B`、再换回像素，三步合起来是一个单应 `H = K·R_A⁻¹·R_B·K⁻¹`，内参取自引擎的 `intrinsics.npy`。纯旋转的重投影和场景的深度无关，所以先做这一种。差角不到 0.01° 不重采样，超过上限（默认 15°）就钳制。稳态下转 10°，转向的第一拍画面就跟上，带新位姿的帧在转到之后 1.65 秒才上屏，这段时间全靠重投影盖着（[B4](data/metrics/2026-12-10_B4_reproject/RESULTS.md)）。

| 关着重投影 | 开着重投影 |
|---|---|
| ![关着重投影](data/metrics/2026-12-10_B4_reproject/shot_off.png) | ![开着重投影](data/metrics/2026-12-10_B4_reproject/shot_on.png) |

同一帧，玩家已经向右转了 10°。左边画面还停在旧的朝向；右边已经转到位。右侧落在源帧之外的部分（转 10° 时是输出的 17.80%）是钳到边缘的条纹，这是现在最主要的缺陷：放大、补画和混合合成都还没有做。

**延迟逐段打点。** 每一帧带着三个时间戳，客户端记下收到、解码、出缓冲、提交的时刻，`PING`/`PONG` 把两边的时钟对齐，延迟就拆成生成、编码、网络、缓冲、上屏五段。渲染器每拍还在命令缓冲里打 GPU 时间戳。结果写进三份 CSV：逐帧的 `client_frames.csv`、会话总结 `client_session.csv`、逐 chunk 的 `engine_chunks.csv`，字段见 [`data/metrics/SCHEMA.md`](data/metrics/SCHEMA.md)。

**接入引擎只用钩子。** 桥接不用引擎的 `play_loop`，直接消费它的帧源，经它留的钩子接进去：`pipe.pose_provider`、`pipe.frame_sink`、`pipe.chunk_gate`。有一处要绕：`ACK` 要的是引擎采样输入的结果，而采样函数有副作用，桥接自己调一次就抢了模型的输入。做法是包一层位姿提供器，调用前记下时刻，调用后读引擎留下的结果。按客户端的缓冲深度节流会用到 `src.throttle`，还没有做。唯一的例外是一个引擎补丁，见下面“一轮能开多长”。

**显存尖峰的根因。** 引擎原样连跑时，显存在 19 GB 和 29 GB 两档之间交替，重开时冲到整卡的 98.2%。用 `pipe.chunk_gate` 逐 chunk 记 PyTorch 分配器的状态，查明是每轮重开新建 CUDA 流、缓存分配器按流隔离空闲块造成的，不是泄漏。每轮开头在钩子里调一次 `torch.cuda.empty_cache()`（25 到 32 毫秒），整卡峰值从 32004 降到 20154 MiB（[G1b](data/metrics/2026-12-08_G1b_vram/RESULTS.md)）。

**一轮能开多长。** 引擎原样生成时，一轮开头为整轮分配显存。默认的 361 帧（22 秒）不是硬上限，硬上限是位置编码表的 4093 帧（4 分 16 秒），但原样开到那里会在起始图的编码里爆显存。本项目对引擎源码只有一处改动，就是把它改成每个 chunk 一份：`bridge/engine_patches/rollout_stream.patch`，环境变量 `LINGBOT_ROLLOUT_STREAM=1` 打开，默认关。关着时和没打补丁的引擎逐位相同；在真编码器上，它交给模型的条件和原版也逐位相同。打开后一轮跑满 4 分 16 秒：256 个 chunk、4093 帧，第 1 到 254 个 chunk 写帧时整张卡的显存都是 19719 MB，每个 chunk 的生成时间 0.60 到 0.65 秒（[R1](data/metrics/2026-12-12_R1_rollout_length/RESULTS.md)）。代价不在显存，在画面：一路直走 4 分钟，模型停在起始画面的构图里（从树下走过去，那棵树又回到原位），颜色越来越饱和，后半段有成块的彩色条纹闪现。

### 几个取舍

- **JPEG，不用 H.264。** 每帧独立，按帧打时间戳、丢帧、回放录制都简单，两头也不用各加一个编解码依赖。质量 75、4:2:0 是每秒 0.78 MB，在链路之内（[实测](data/metrics/2026-12-09_jpeg_quality/RESULTS.md)）。等链路实测发现放不下，再评估视频编码。
- **缓冲和节奏放在客户端。** 云端只管出帧和发帧，网络抖动、重开时的断供都只在客户端这一头处理。引擎自带的节奏控制和位姿规划不用，留作报告里的对照。
- **相机位姿放在客户端。** 引擎的规划器把每一步位姿右乘在相机自身上，俯视 45° 再右转 90°，地平线会歪 45°。客户端的朝向没有滚转：偏航绕世界的竖直轴，俯仰绕相机自己的横轴。
- **先对着假桥接开发，再上 GPU。** GPU 按小时计费，真帧只录一次，之后客户端的开发、测试和回归都对着回放做。

## 实测

每个数的出处都在 `data/metrics/` 里，一次会话一个目录，带原始日志。量的机器有三台，表里注明了。

| 量 | 实测 | 在哪台机器上 | 出处 |
|---|---|---|---|
| 引擎自己的速度 | 跑分稳态每个 chunk 0.951 秒（DiT 0.631 加 VAE 解码 0.320），即 16.8 帧/秒；连跑 120 秒的中位数 1.002 秒 | 云端实例，RTX 5090 | [G1](data/metrics/2026-12-07_G1/RESULTS.md) |
| 引擎自己的按键到像素延迟 | 中位数 1681 毫秒（47 次），没有网络和客户端 | 同上 | G1 |
| 峰值显存 | 原样 32004 MiB（整卡的 98.2%）；每轮开头 `empty_cache()` 一次是 20154 MiB（61.8%），497 秒里 0 次 OOM | 同上 | [G1b](data/metrics/2026-12-08_G1b_vram/RESULTS.md) |
| 桥接有没有拖慢引擎 | 接上桥接后 1549 个 chunk 的每个 chunk 耗时中位数 0.982 秒，原样连跑是 1.002 秒 | 同上 | [G2](data/metrics/2026-12-11_G2/RESULTS.md) |
| 端到端播放 | 渲染 59.98 帧/秒，神经层播放 15.8 帧/秒，62.6 秒里欠载 0 | 云端 RTX 5090 → SSH 隧道 → Mac（Apple M5） | G2 |
| 五段延迟，中位数 | 生成 735、编码 7、网络 88、缓冲 509、上屏 0.03 毫秒，合计 1340 毫秒。这是从一个 chunk 开始生成到它上屏，不含等下一个 chunk 开始的那一段 | 同上 | G2 |
| 链路占用 | 隧道吞吐 3.93 MB/s；桥接每秒发 0.82 MB（JPEG 质量 75，每帧 51 KB） | 同上 | G2 |
| 接上桥接时的显存 | 预热时最高 24022 MiB，预热以后的中位数 19890 MiB | 同上 | G2 |
| 一轮能开多长 | 补丁开着跑满 4 分 16 秒：256 个 chunk、4093 帧，第 1 到 254 个 chunk 写帧时整卡显存都是 19719 MB，每个 chunk 的生成时间 0.60 到 0.65 秒。原样开到 4093 帧时第一个 chunk 之前就爆显存 | 同上 | [R1](data/metrics/2026-12-12_R1_rollout_length/RESULTS.md) |
| 模型的长度单位 | 光流定标：长城 0.90 到 0.92 米每 u，巨石阵 0.58；相机离地 22 到 26 米。湖的画面不刚性，小巷、城堡、龙的画面和位姿对不上 | 日租的 4 卡 pod，RTX 5090 | [D1 的定标](data/metrics/2026-12-12_D1_g0/RESULTS.md) |
| 深度条件适配器跟不跟深度 | 留出的长城上，要它在 2 u 外画一堵墙：画面的深度和目标的相关从原模型的 0.36 升到 0.78 到 0.90（跟随 +0.42 和 +0.52，门槛 +0.10）；没见过的巨石阵上从 0.36 到 0.93。只跟“近”，不跟“远”和镜像。**12 月 13 日更正**：这些“跟随”是适配器盖在画面上的一层 16 像素周期的点阵被深度估计器读成了“近”，不是画出来的墙 | 同上 | [D1 的试超参](data/metrics/2026-12-12_D1_pilot/RESULTS.md)、[更正](data/metrics/2026-12-13_D1_context/RESULTS.md) |
| 让深度条件压过上下文（D1-c） | 两条路都试了。把滚动上下文的值在缓存里乘 0.5（不训练）：回访的深度对完美图的跟随，长城 +0.25、巨石阵 +0.17。训练里加“上下文错、图对”的样本（P = 1.0，1200 步）：长城 +0.31，巨石阵 +0.04。都压得过，画面都是纹理：带图的 160 行里 152 行比原模型的糙 1.5 倍以上。按事先定的标准不过，线性读出到此为止 | 同上 | [D1-c](data/metrics/2026-12-13_D1_context/RESULTS.md) |
| 深度条件换一个入口，接在相机那条路上（D1-d） | 同样 4 个通道、24,576 个参数，接在每个 token 的相机向量后面，走 30 个块里预训练的相机 FiLM。四组、三个强度、长城和巨石阵，帧都留着。学习率 1e-3 时对 2 u 外的墙跟随 +0.03 以下；学习率 1e-2 时 +0.34 和 +0.28（长城，没有上下文 / 上下文满），但放到 1:1 看，那一块是不规则的碎石片，颜色跟着底下的画面走，原来的结构没了；强度乘 4 成了 16 像素的点阵。事先定的两个量（粗糙比、周期）只标出 24 张里的 1 张，是 1:1 的截图拦住的；事后补的量（原模型的细结构还在不在）标出 24 张。回访没有量。这条入口比第 0 层弱（没有上下文时带 / 不带条件的损失比 0.95 对 0.75），也不干净 | 同上 | [D1-d](data/metrics/2026-12-13_D1d_cam/RESULTS.md) |
| 适配器上了实时链路的开销 | 带适配器每个 chunk 0.968 秒，不带 0.966 秒；编译图没有变，没有重编译 | 同上 | [D1 的 G4](data/metrics/2026-12-12_D1_g4/RESULTS.md) |
| 正式训练（阶段 A） | 三张卡数据并行，9600 步、28,800 个样本，3 小时 57 分；每进程 0.686 样本每秒，显存峰值 26.0 GB。学习曲线里合成的“墙”在 1600 步就饱和，自然的布局只跟到 +0.11，没见过的场景里是 0 | 同上 | [D1 的阶段 A](data/metrics/2026-12-12_D1_stageA/RESULTS.md) |
| 回访时地形在不在（深度条件适配器） | 协议是走 8 秒、看开 90 度 7 秒、再看回来。长城上引擎自己回访的深度和首访的只相关 +0.07。真实运行的条件下适配器拉不回来：试超参的适配器是 −0.01，训了 8 倍的阶段 A 在长城上 +0.06（对伪标签建的图是 +0.12）、在没见过的巨石阵上 +0.04；换成完美图给进去也一样 | 同上 | [D1 的 G3](data/metrics/2026-12-12_D1_g3/RESULTS.md) |
| 隐码地图：首访的隐码按位姿存下，回访时放回注意力窗口（不用训练） | 回访的深度和首访的相关从 +0.18 到 +0.79（长城）、从 +0.54 到 +0.92（巨石阵）；看开再回头的行 156 次里 155 次过门槛。切换那一帧是硬切。还没有接进桥接 | 同上 | [D1 的 G3](data/metrics/2026-12-12_D1_g3/RESULTS.md) |
| 缓冲要多深 | 目标 500 毫秒：28 秒里欠载 16 次；750 毫秒：0 次 | Mac（Apple M5），回放录制的真帧 | [A4](data/metrics/2026-12-08_A4/RESULTS.md) |
| 重投影要盖多久 | 稳态下转 10°：转向的第一拍画面跟上；转到之后 1.65 秒，带新位姿的帧才上屏 | 同上 | [B4](data/metrics/2026-12-10_B4_reproject/RESULTS.md) |

这些是开发期的数。最终会在一台 RTX 5090 的 Linux 机器上重测，桥接和渲染器在同一台机器上走回环，链路里没有网络这一段。

## 跑起来

两条路。**不接真模型**只需要一台有 Vulkan 的机器：假桥接顶替云端，渲染器的功能都能开发和对拍。**接真模型**要一台 Linux 加 NVIDIA 显卡的机器，引擎的安装脚本只支持 Linux x86_64 加 CUDA。

### 不接真模型

依赖是 C++20 编译器、CMake（3.25 以上）、Ninja、Vulkan SDK（加载器和 shaderc）、GLFW、GLM、libjpeg-turbo，以及 Python 3。假桥接和协议只用 Python 的标准库。验证过的环境是 Apple M5、macOS 26.6，Vulkan 运行时是 MoltenVK 1.4.1 和 KosmicKrisp，两个都通过。macOS 上的装法是 [Homebrew](https://brew.sh) 加 [LunarG 的 Vulkan SDK](https://vulkan.lunarg.com/sdk/home)（要让 CMake 找得到它）：

```bash
brew install cmake ninja glfw glm jpeg-turbo
```

构建和测试：

```bash
cmake -S renderer -B renderer/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build renderer/build
ctest --test-dir renderer/build --output-on-failure   # 9 个，其中 GPU 时间戳和重投影两个要显卡
python3 -m unittest discover -s mock -v               # 58 条：协议、假桥接、桥接、相机对拍、引擎补丁
```

Python 的测试里，要引擎源码、numpy、torch 或 Pillow 的那几条，缺了会跳过。

两个终端里跑：

```bash
python3 mock/mock_bridge.py --port 9000 -v                        # 假桥接：832×464 的测试卡，16 帧/秒
renderer/build/penelopeia_renderer --port 9000 --buffer-ms 750    # 渲染器
```

假桥接能往流里注入抖动、丢帧和停顿，也能按录制的节奏回放录制的真帧：

```bash
python3 mock/mock_bridge.py --port 9000 --jitter-ms 40 --drop-every 7 --stall-every 11 --stall-ms 300
python3 mock/mock_bridge.py --port 9000 --replay data/recordings/<名字> --replay-timing recorded
```

录制的数据不进 git，要用回放得先按下一节录一段，放进 `data/recordings/`。

引擎自带一个 CPU 假模型，桥接的接线可以对它检查，不需要 GPU。要先取到引擎的源码，本机的 Python 里要有 torch。它只用来查接线，节奏和画面都不代表真模型：

```bash
python3 bridge/fetch_engine.py tree --out third_party/lingbot-world-v2-realtime
PYTHONPATH=third_party/lingbot-world-v2-realtime python3 bridge/bridge.py --dry --port 9000
```

### 接真模型

显存实测过的只有 RTX 5090（32 GB）。引擎的说明里，RTX 4090（24 GB）是未实测的最低配置，本项目没有试过。要下 18.7 GB 的权重和 3.95 GB 的 PyTorch 组件，从零装起估计 50 分钟。

```bash
# 1. 装引擎，在仓库根目录。原样跑引擎自己的 setup.sh，只换了两处：权重从魔搭（ModelScope）
#    取并逐个校验 sha256，引擎的文件逐个和 GitHub 的哈希比对。两个进程可以同时开，
#    中断后重跑同一条命令，下完的文件都留着
bash bridge/setup_pod.sh --weights
bash bridge/setup_pod.sh

# 2.（可选）给引擎打补丁，一轮可以开到 4 分 16 秒。LINGBOT_ROLLOUT_STREAM=1 打开，默认关；
#    重取引擎文件以后要再打一次
bash bridge/apply_engine_patch.sh ~/lingbot-world-v2-realtime

# 3.（可选）录一段真帧，以后假桥接可以回放，开发客户端就不用再占着 GPU
. ~/lingbot-world-v2-realtime/.venv/bin/activate
python3 bridge/record_chunks.py --out data/recordings/<名字> --seconds 120

# 4. 起桥接，同上在引擎的虚拟环境里。模型只加载一次，客户端断开后等下一个连接；
#    按键来源是 client，画面才由渲染器的键鼠驱动
python3 bridge/bridge.py --port 9000 --keys client --out /tmp/bridge

# 5. 起渲染器。隔着网络就先打隧道：ssh -N -L 9000:127.0.0.1:9000 <那台机器>
renderer/build/penelopeia_renderer --port 9000 --buffer-ms 750 --source engine
```

两点要知道：

- 这些脚本是在一台出网走代理的云端实例上（Ubuntu 22.04）跑通的。`setup_pod.sh` 默认用清华的镜像和魔搭，换到别的机器可能要改脚本开头的几个变量。
- 走通的部署是渲染器在 Mac 上、经 SSH 隧道连 Linux 上的桥接。把引擎、桥接和渲染器放在同一台机器上走回环是最终的计划：渲染器的 Linux 分支已经写好，但还没有在 Linux 上编过，所以第 4 步的同机直连还没有走过。

### 操作

`WASD` 移动，`Q`、`E` 升降，方向键和鼠标转向，`Shift` 加速；`H` 开关 HUD，空格暂停，`R` 重开，`Esc` 退出。键鼠全部发给云端，画面怎么变由模型决定。能做的只有移动、升降和转向，没有碰撞，可能穿墙。

常用的开关：

| 开关 | 作用 |
|---|---|
| `--buffer-ms` | 抖动缓冲的目标深度。默认 500；回放真帧时要 750 才不欠载 |
| `--poses` | 发客户端算出的位姿。默认不发，位姿由云端算 |
| `--no-warp`、`--warp-max-deg` | 关掉重投影；一拍最多转多少度，默认 15 |
| `--window 宽x高`、`--no-hud` | 窗口大小，单位是点；不画 HUD |
| `--headless`、`--duration-s`、`--screenshot` | 不开窗口，离屏按 60 Hz 跑；到时退出，把最后一帧存成 PNG |
| `--script-look 度[,度]`、`--until-frame N` | 没有窗口时把相机转到指定朝向；上屏到第 N 个神经帧就退出。做测量用 |
| `--metrics-dir`、`--validate` | 把三份 CSV 写到目录；开 Vulkan 验证层 |

其余的见 `renderer/build/penelopeia_renderer --help`。

## 仓库结构

| 路径 | 内容 |
|---|---|
| [`protocol/`](protocol/) | `wire.py`，协议的唯一权威实现；`PROTOCOL.md`，逐字段的说明 |
| [`bridge/`](bridge/) | 桥接 `bridge.py`、录制 `record_chunks.py`、显存探针、装引擎和取引擎文件的脚本、引擎补丁 `engine_patches/` 和打补丁的 `apply_engine_patch.sh` |
| [`renderer/`](renderer/) | C++20、Vulkan 的客户端。`net/` 协议与连接，`video/` 解码、抖动缓冲、节拍器、纹理环，`camera/` 客户端相机和重投影的数学，`render/` 合成、重投影通道、GPU 时间戳、截图，`hud/`，`metrics/` |
| [`mock/`](mock/) | 假桥接 `mock_bridge.py` 和测试 |
| [`train/`](train/) | 深度条件适配器（D1，两个入口：第 0 层的卷积和相机的 FiLM）：录数据集、伪标签、定标、训练回路、G2 到 G4 的评测；隐码地图的离线实现。说明在 [`docs/深度条件训练方案.md`](docs/深度条件训练方案.md) |
| `sidecar/` | 旁路：插值等可选的后处理。**还没有代码** |
| [`third_party/o-5M/`](third_party/o-5M/) | o-5M 引擎的裁剪版，Vulkan 的封装来自这里 |
| [`third_party/imgui/`](third_party/imgui/) | Dear ImGui v1.93.1 |
| [`data/metrics/`](data/metrics/) | 每次实测的原始日志、CSV 和 `RESULTS.md` |
| `data/recordings/` | 录制的真帧，不进 git |
| [`docs/`](docs/) | 讨论纪要与路线图、游戏提案、报告草稿、每次 GPU 会话的清单 |
| [`AGENTS.md`](AGENTS.md) | 给编码智能体的工作说明：现状、全部命令、架构规则 |

## 路线图与现状

截至 2026 年 12 月 12 日。三个冲刺：12 月 7 日到 13 日、14 日到 20 日、21 日到 27 日。细目、风险和没验证过的事在 [`docs/讨论纪要与路线图.md`](docs/讨论纪要与路线图.md)。

| 部分 | 状态 |
|---|---|
| 协议、假桥接 | 完成：测试卡、回放录制、注入抖动/丢帧/停顿、位姿回显 |
| 渲染器骨架：收发与解码线程、抖动缓冲、节拍器、纹理环、合成、HUD、三份 CSV | 完成，MoltenVK 和 KosmicKrisp 上都通过 |
| 桥接 v0：JPEG 发送、按键、ACK、位姿透传 | 完成，在真模型上验证过。暂停和按缓冲深度节流还没有 |
| 客户端相机与位姿链路 | 完成，只在 CPU 假模型和假桥接上验证过。真模型上的位姿注入排在 12 月 15 日 |
| 重投影（只做旋转） | 完成，只在回放的真帧上验证过。平移的重投影、转出画面一侧的补全没有做 |
| GPU 时间戳 | 完成。只有 MoltenVK 支持，KosmicKrisp 上留空 |
| 显存尖峰的根因与消除 | 完成，在真模型上验证过 |
| 一轮的长度（引擎补丁） | 完成：补丁开着跑满 4 分 16 秒，在真模型上量过，走的是录制脚本。带转向的 4 分钟、补丁加桥接还没有量 |
| 深度条件适配器（D1） | 四个门槛量完（在 4 卡 pod 上）：实时链路的开销量不出来；“跟随深度”在数上过了，但 12 月 13 日量出那是盖上去的纹理换来的；**回访不过**：真实运行的条件下，训到 9600 步在长城上是 +0.06，没见过的场景里是 +0.04。让图压过上下文的两条便宜办法也试了，压得过，画面不能看。只在长城、巨石阵这两个场景里量过。线性读出到此为止；换了一个入口（深度接在相机向量后面）又试了一次，还是纹理，回访没有量；这条线建议停，等定 |
| 隐码地图（首访的隐码按位姿存下，回访时放回注意力窗口，不用训练） | 离线评测里过了：回访的深度和首访的相关 +0.79（长城）、+0.92（巨石阵）。还没有接进桥接；切换那一帧是硬切 |
| 渲染器移植到 Linux | 代码写了，还没有在 Linux 上编过 |
| 桥接 v1、缓冲策略、按键到像素、5 分钟稳定性 | 进行中 |
| 混合合成、后处理、玩法闭环、消融、报告、录像 | 还没有开始 |

## 文档

- [`docs/讨论纪要与路线图.md`](docs/讨论纪要与路线图.md)：全部决策、路线图、风险和没验证过的事。
- [`protocol/PROTOCOL.md`](protocol/PROTOCOL.md)：协议。和代码不一致时以 `protocol/wire.py` 为准。
- [`data/metrics/SCHEMA.md`](data/metrics/SCHEMA.md)：三份 CSV 的字段。
- [`docs/报告草稿.md`](docs/报告草稿.md)：技术报告的中文底稿，相机的数学、重投影的推导和实测数据都在里面。终稿是英文的 SIGGRAPH 格式 PDF，还没有开始写。
- [`docs/sessions/`](docs/sessions/)：每次用 GPU 的会话清单和要记的数。
- [`JOURNAL.md`](JOURNAL.md)：每天的记录。
- [`AI_Usage_Log.md`](AI_Usage_Log.md)：课程要求如实披露 AI 的使用。这份记录写了哪些由编码智能体完成、哪些是手动解决的工程问题。

## 第三方组件

| 组件 | 在哪里 | 许可 |
|---|---|---|
| LingBot-World 2.0 Small（1.3B）的权重 | [Hugging Face](https://huggingface.co/robbyant/lingbot-world-v2-1.3b-causal-fast)，由 `bridge/setup_pod.sh` 从魔搭下载并校验 | CC BY-NC-SA 4.0，只有非商业的学术和研究用途 |
| 实时引擎 `lingbot-world-v2-realtime` | [GitHub](https://github.com/kaarelkaarelson/lingbot-world-v2-realtime)，钉在提交 `89e8b7f`，由 `bridge/fetch_engine.py` 逐个文件取回并校验 | CC BY-NC-SA 4.0 |
| [o-5M](https://github.com/Arkghem/-o-5M)，作者的另一个仓库 | [`third_party/o-5M/`](third_party/o-5M/)，裁剪后放进仓库；改了什么见[接入说明](third_party/o-5M/接入说明.md) | MIT |
| Dear ImGui v1.93.1 | [`third_party/imgui/`](third_party/imgui/) | MIT |

引擎的源码和权重都不在这个仓库里。
