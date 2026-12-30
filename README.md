# Penelopeia

把 [LingBot-World 2.0 Small（1.3B）](https://huggingface.co/robbyant/lingbot-world-v2-1.3b-causal-fast) 生成的神经视频流当作一层背景，接进一个按 60 Hz 跑的 Vulkan 实时渲染器，再在上面叠加一个第三人称无人机飞行模拟。

## 运行效果

![真模型的画面和 HUD](assets/images/readme_window.png)

真模型的帧（lake 场景）从云端的 RTX 5090 经桥接和 SSH 隧道到 Mac 上的渲染器，2026 年 12 月 11 日。左边是 HUD：渲染 60.0 帧/秒，神经层播放 16.0 帧/秒，缓冲 8/12 帧，欠载 0。右下角是按键叠层。开 `--fly --drone` 后，右上角还会显示飞行状态（姿态、速度、油门、电机、电池、光照、材质等）。

**能玩到什么。** 神经视频层按 16 帧/秒提供 832×464 的背景，客户端以 60 Hz 上屏：抖动缓冲和自适应节拍器负责不断流，客户端算相机位姿并发给云端，玩家转动相机时先用重投影把画面跟过去（单拍最多 10°，转出源画面的边缘做 28 像素雾化淡出）。按 `--fly` 进入第三人称无人机飞行模拟：四旋翼飞行动力学（电机滞后、差动推力与反扭矩、各向异性阻力、风和电池）、追尾相机和飞行 HUD。按 `--drone` 再画上无人机：按 PBR 着色的 glTF 模型，四个桨跟着各自电机的转速转；环境光、方向光强度和颜色以及镜面环境反射都从当前神经帧解算；HDR 后处理链做泛光、PBR Neutral 色调映射和动态模糊；片元着色器再按屏幕像素和神经帧序号加一层溶解噪声，让机体边缘和桨叶融进背景。

| 关着重投影 | 开着重投影 |
|---|---|
| ![关着重投影](data/metrics/2026-12-10_B4_reproject/shot_off.png) | ![开着重投影](data/metrics/2026-12-10_B4_reproject/shot_on.png) |

同一帧，玩家已经向右转了 10°。左边画面还停在旧的朝向；右边已经转到位。转出源帧的部分默认经 `--warp-edge fade` 做 28 像素边缘雾化，`--warp-edge clamp` 是旧的硬拉伸。

![无人机与神经背景](data/metrics/2026-12-15_C18b_model/images/model_12.jpg)

`--drone` 默认的模型（DJI Inspire 2）悬停在湖的背景前。模型有 56 个部件、72,268 个三角形、38 张贴图，摆在 0.700 × 0.612 × 0.283 米；悬停时轮廓 286 × 127 个像素（1664×928），落在按模型顶点算的包络里（每一侧最多出 0.7 个像素）。四个桨按模型里的枢轴认出来、对到四个电机上，转向和反扭矩一致。

![溶解噪声强度](data/metrics/2026-12-15_C21_dissolve/images/strengths.jpg)

溶解噪声的强度（从左到右：关、0.25、0.5、0.75、1.0；默认 0.5）。轮廓和桨叶按像素与上屏神经帧做哈希丢成颗粒，机体内部是实的，表面带一层颗粒；图案每换一张神经帧换一次。

**关键实测。**

| 项目 | 实测结果 | 出处 |
|---|---|---|
| 真模型端到端播放（G2） | 渲染 59.98 帧/秒、神经层 15.8 帧/秒，62.6 秒里欠载 0；隧道吞吐 3.93 MB/s，桥接每秒发 0.82 MB | [G2](data/metrics/2026-12-11_G2/RESULTS.md) |
| 延迟分解（G2） | 从 chunk 开始生成到上屏中位数 1340 毫秒：生成 735、编码 7、网络 88、缓冲 509、上屏 0.03 毫秒 | [G2](data/metrics/2026-12-11_G2/RESULTS.md) |
| 按键到像素（B5） | 按键到神经帧上屏 p50 2032.8 毫秒、p95 2583.6 毫秒；按键到重投影的拍 p50 0.057 毫秒、p95 0.789 毫秒（就是读到按键的那一拍） | [B5](data/metrics/2026-12-16_B5_keys/RESULTS.md) |
| 起步与节拍（B3 / B3b） | 真模型六遍：首帧上屏 2.17 到 2.98 秒，之后 60.0 帧/秒、欠载 0、跳过 0；缓冲深度按 2 秒指数平滑、死区外以 ±10% 调速，起步攒 17 帧、重开丢弃上一轮剩帧 | [B3](data/metrics/2026-12-14_B3_pacer/RESULTS.md)、[B3b](data/metrics/2026-12-16_B3b_start/RESULTS.md) |
| 一轮能开多长（R1 / G3） | 引擎补丁打开后一轮 4093 帧（4 分 16 秒）；48.7 分钟跑了 17 轮，10 轮跑满，显存一直是 19873 MB，丢块 0 | [R1](data/metrics/2026-12-12_R1_rollout_length/RESULTS.md)、[G3](data/metrics/2026-12-13_G3/RESULTS.md) |
| 重投影与边缘雾化（B4 / C16） | 转 10° 时转向的第一拍画面跟上；钳制上限 10°、28 像素边缘雾化，条纹面积少 24% 到 25%（18 遍合计） | [B4](data/metrics/2026-12-10_B4_reproject/RESULTS.md)、[C16](data/metrics/2026-12-14_C16_warp_clamp/RESULTS.md) |
| 飞行动力学（C17） | 四旋翼物理模拟 + 追尾相机（速度上限 4 u/s、转向上限 45°/s）；20° 阶跃 124 毫秒、超调 1.3°；对着假桥接按脚本飞四遍都是 60.0 帧/秒、欠载 0 | [C17](data/metrics/2026-12-14_C17_flight/RESULTS.md) |
| 无人机 PBR（C18 / C18b） | Inspire 2：56 个部件、72,268 个三角形、38 张贴图，尺寸 0.700 × 0.612 × 0.283 米；悬停轮廓 286 × 127 个像素；带不带它九遍 59.98 到 60.01 帧/秒、欠载 0 | [C18b](data/metrics/2026-12-15_C18b_model/RESULTS.md) |
| 光照、后处理与溶解（C19 到 C22） | 环境光和方向光从画面解算（工作线程 1.933 毫秒）；32×32 持久立方图做镜面环境光；泛光 + 色调映射、动态模糊（180° 快门）；悬停剪影里溶解丢 10.2%，同一神经帧内图案不变、换神经帧重随机。1664×928 上泛光 0.504 毫秒、模糊 1.1097 毫秒（Apple M5，只看量级） | [C19](data/metrics/2026-12-15_C19_lighting/RESULTS.md)、[C20](data/metrics/2026-12-15_C20_post/RESULTS.md)、[C20b](data/metrics/2026-12-15_C20b_motion/RESULTS.md)、[C21](data/metrics/2026-12-15_C21_dissolve/RESULTS.md) |

这些是开发期的数（2026 年 12 月 7 日到 16 日）。最终会在一台 RTX 5090 的 Linux 机器上重测，桥接和渲染器在同一台机器上走回环，链路里没有网络这一段。每个数的原始日志和 `RESULTS.md` 都在 `data/metrics/` 下。

## 如何运行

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
ctest --test-dir renderer/build --output-on-failure   # 21 个测试，部分需要显卡
python3 -m unittest discover -s mock -v               # 110 条，部分需要显卡；机器空着时全套约几分钟
```

ctest 里对拍引擎的那一条（`camera_cpp`）要 numpy 和引擎的源码。配置时 CMake 会在 PATH 上找一个办得到的 Python；办不到就不注册它，配置时有一句警告。构建缓存里以前选过别的解释器的话，配置时加 `-UPython3_EXECUTABLE` 让它重挑。

Python 的测试里，要引擎源码、numpy、torch 或 Pillow 的那几条，缺了会跳过。

两个终端里跑：

```bash
python3 mock/mock_bridge.py --port 9000 -v                        # 假桥接：832×464 的测试卡，16 帧/秒
renderer/build/penelopeia_renderer --port 9000 --buffer-ms 750    # 渲染器，步行的相机
renderer/build/penelopeia_renderer --port 9000 --fly --buffer-ms 750   # 渲染器，飞行的相机
renderer/build/penelopeia_renderer --port 9000 --fly --drone --buffer-ms 750   # 再画上无人机：默认的模型是 Inspire 2（CC BY-NC 4.0，已随仓库提供 assets/drone/inspire2.glb）
```

假桥接能往流里注入抖动、丢帧和停顿，也能按录制的节奏回放录制的真帧：

```bash
python3 mock/mock_bridge.py --port 9000 --jitter-ms 40 --drop-every 7 --stall-every 11 --stall-ms 300
python3 mock/mock_bridge.py --port 9000 --replay data/recordings/<名字> --replay-timing recorded
```

录制的数据不进 git，要用回放得先按下一节录一段，放进 `data/recordings/`。

逐拍留图对着假桥接就行。测试卡会按客户端的位姿动，回放的真帧不会：

```bash
python3 mock/mock_bridge.py --port 9000
renderer/build/penelopeia_renderer --port 9000 --poses --headless --script-look 20 --script-look-delay 4 --warp-max-deg 25 --duration-s 14 --no-hud --dump-beats 200:420:/tmp/turn_a --metrics-dir /tmp/turn_a_m    # 逐拍留图（转向那一段），再用 data/metrics/2026-12-13_G3/analyze_turn.py 和 pose_gain.py 分析
```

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

`WASD` 移动，`Q`、`E` 升降，方向键和按住鼠标左键拖动转向，`Shift` 加速；`[` / `]` 实时调低/调高重投影钳制上限，`H` 收起调试面板，空格暂停，`R` 重开一轮，`Esc` 退出。开 `--fly` 是飞行：鼠标是横滚和俯仰的摇杆（按速度、自己回中），`W`、`S` 油门，`A`、`D` 偏航，`M` 切换角度和手动模式，`R` 重新起飞，右上角是飞行状态。开 `--drone` 后还可以在现场调：`Z` / `X` 减/加环境光倍率，`C` / `V` 减/加方向光强度倍率，`B` / `N` 减/加金属度加成，`F` / `G` 减/加粗糙度缩放。

常用的开关：

| 开关 | 作用 |
|---|---|
| `--buffer-ms` | 抖动缓冲的目标深度。默认 500；回放或真模型推荐 750 |
| `--poses` | 发客户端算出的位姿（重投影要它） |
| `--no-warp`、`--warp-max-deg`、`--warp-edge fade\|clamp` | 关重投影；上限默认 10°；画外边缘默认雾化淡出，`clamp` 还原硬拉伸 |
| `--no-pose-lerp` | 不按视频帧插值位姿（消融对照） |
| `--fly`、`--flight-mode angle\|manual`、`--meters-per-u`、`--no-wind`、`--script-flight` | 飞行（隐含 `--poses`）；起步的模式；场景的尺度，米每 u，默认 0.9；关风；离屏时照脚本飞 |
| `--window 宽x高`、`--no-hud` | 窗口大小，单位是点；不画 HUD |
| `--headless`、`--duration-s`、`--screenshot` | 不开窗口，离屏按 60 Hz 跑；到时退出，把最后一帧存成 PNG |
| `--drone`、`--drone-size`、`--drone-yaw` | 画无人机（要配 `--fly`）；默认模型大小 0.70 米，给了路径的模型默认 0.30；绕竖轴转的角度 |
| `--dissolve 强度`、`--dissolve-grain`、`--dissolve-cell` | 溶解噪声的强度（默认 0.5，0 是关）、颗粒的幅度（0.12）、噪声的格子（5 像素） |
| `--post`、`--no-post`、`--no-tonemap`、`--no-motion-blur`、`--shutter-deg` | 后处理（泛光 + 色调映射，开 `--drone` 时默认开）；只留泛光；关动态模糊；快门角度，默认 180° |
| `--no-image-light`、`--no-specular-env`、`--sun x,y,z,强度`、`--ambient-scale`、`--sun-scale` | 固定占位光、关镜面环境光（对照）；手动给方向光方向和强度；环境光倍率默认 3.0、方向光倍率默认 1.5 |
| `--metallic-boost`、`--roughness-scale` | 金属度加成默认 1.0，粗糙度缩放默认 0.3（模型的原贴图几乎全是哑光非金属） |
| `--script-look 度[,度]`、`--until-frame N` | 离屏脚本转向与按帧号退出，做测量用 |
| `--metrics-dir`、`--validate` | 把三份 CSV 写到目录；开 Vulkan 验证层 |

其余的见 `renderer/build/penelopeia_renderer --help`。

## 第三方组件介绍

| 组件 | 用途与说明 | 位置 | 许可 |
|---|---|---|---|
| LingBot-World 2.0 Small（1.3B）的权重 | 生成神经背景视频的世界模型权重；由 `bridge/setup_pod.sh` 从魔搭（ModelScope）下载并逐个校验 sha256 | [Hugging Face](https://huggingface.co/robbyant/lingbot-world-v2-1.3b-causal-fast) | CC BY-NC-SA 4.0，只有非商业的学术和研究用途 |
| 实时引擎 `lingbot-world-v2-realtime` | 加载上面的权重、按 chunk 生成神经视频帧的实时封装，桥接把它当库导入；钉在提交 `89e8b7f`，由 `bridge/fetch_engine.py` 逐个文件取回并校验。本项目只改过一处（存成 `bridge/engine_patches/rollout_stream.patch`，默认关） | [GitHub](https://github.com/kaarelkaarelson/lingbot-world-v2-realtime) | CC BY-NC-SA 4.0 |
| [o-5M](https://github.com/Arkghem/-o-5M)，作者的另一个仓库 | Vulkan 渲染框架（RHI、RenderGraph、资源管理、glTF 导入、窗口和输入），是本项目渲染器的基础；裁剪后放在 [`third_party/o-5M/`](third_party/o-5M/)，裁掉和改动的内容见[接入说明](third_party/o-5M/接入说明.md) | [`third_party/o-5M/`](third_party/o-5M/) | MIT |
| Dear ImGui v1.93.1 | 调试 HUD、飞行状态面板和输入叠层 | [`third_party/imgui/`](third_party/imgui/) | MIT |
| DJI Inspire 2 with ZENMUSE X5S | 无人机的 glTF 模型，作者 geoffreycouppey（[Sketchfab](https://sketchfab.com/3d-models/dji-inspire-2-with-zenmuse-x5s-3979efe28b3a4221bdd462638582d0a6)）。模型已随仓库提供（`assets/drone/inspire2.glb`），用 `assets/drone/prepare.py` 从下载的原文件去掉展示台得到；取法、署名与改动见 [`assets/drone/来源说明.md`](assets/drone/来源说明.md) | [`assets/drone/`](assets/drone/) | CC BY-NC 4.0（署名—非商业性使用） |

另外，构建还依赖系统提供的 Vulkan SDK、GLFW、GLM 和 libjpeg-turbo；o-5M 自带 tinygltf v2.9.4 与 stb（v2.9.4）头文件。引擎的源码、权重和无人机模型都不在这个仓库里。
