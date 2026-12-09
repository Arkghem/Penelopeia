# AI 使用记录

课程要求见 `AI Option.pdf` 第 4 节和提交清单第 4 项：交一份 `AI_Usage_Log.md`，说明用了哪些 AI 工具和模型、生成素材或运行时代理用的关键提示词、以及手动解决的主要工程问题。课程鼓励用 AI，但要求如实披露，并且每人都要能在答辩时讲清楚自己的代码。

这是一份草稿，由 AI 助手根据会话里看得到的内容整理。标了“待补”的地方只有本人知道，交之前要补上，并且通读一遍：答辩要讲相机数学和缓冲管线的设计，这些不能只靠这份记录。

## 1. 用到的 AI 工具和模型

| 类别 | 工具和模型 | 用在哪 | 状态 |
|---|---|---|---|
| 编码助手 | ZCode 里的编码智能体，模型 GLM-5.4 | 协议、假桥接、录制脚本、云端安装与取数脚本、跑分脚本、显存探针、桥接 v0（`bridge/bridge.py`）、传输编码的实测脚本、A4 C++20/Vulkan 渲染器骨架（含 HUD 与指标）、文档草稿；经 SSH 在 pod 上代跑安装、基线、录制和显存测试 | 12 月 7 日起，一直在用 |
| 运行时模型 | LingBot-World 2.0 Small（1.3B），`robbyant/lingbot-world-v2-1.3b-causal-fast`，许可 CC BY-NC-SA 4.0 | 生成神经背景的视频帧。通过第三方实时引擎 `kaarelkaarelson/lingbot-world-v2-realtime` 运行 | 12 月 7 日跑通基线并录制 |
| 运行时模型 | CLIP（旁路判定，每秒取 1 帧和地标描述比对） | 判断玩家有没有看到地标 | 计划中，未开始 |
| 运行时模型 | 深度估计、RIFE 插值 | 逐像素遮挡、插到 32 或 48 FPS | 可选，未开始 |
| 素材生成 | 无 | 关卡的 `first_frame` 锚点图、图标 | 尚未使用 |
| 运行时代理 | 无 | 提示词导演（把玩家的动作改写成提示词） | 未定是否做 |

模型名是当前会话的环境信息给出的。更早几次会话用的是哪个模型，待补：在应用的历史记录里核对。

## 2. 分工

| 事项 | 谁做 |
|---|---|
| 定位、架构、优先级和砍需求的顺序 | 本人决定，讨论记录在 `docs/讨论纪要与路线图.md` |
| 云端账号、pod 的开通和计费、系统盘扩容、实例的开和关 | 本人 |
| Mac 上的网络（关掉 VPN 后 pod 到 Mac 的带宽从 1.2 升到 2.86 MB/s） | 本人 |
| 渲染器的 Vulkan 基础 | 本人在这个项目之外写的引擎 o-5m（仍在编写）。12 月 7 日决定裁剪后放进仓库的 `third_party/o-5M/`，可以改 |
| 协议、假桥接、录制脚本、安装与取数脚本、跑分脚本 | AI 助手写，本人审阅 |
| pod 上的安装、基线、录制、显存测试 | AI 助手经 SSH 代跑，本人同意。清单在 `docs/sessions/G1-云端基线.md` |
| 桥接 v0 | AI 助手写，方案经本人批准，先在 Mac 上对着引擎的 CPU 假模型验证。对真模型的验证（G2）由 AI 助手经 SSH 代跑、本人在窗口里按键，清单在 `docs/sessions/G2-桥接v0.md` |
| 清单、日记、结果表、本记录、报告草稿 | AI 助手起草，本人过目 |
| 路线图文档 | 整理自围绕题目的几轮讨论，讨论用的是哪个工具待补 |

o-5m 是本人在这个项目之外单独写的代码，报告里要和本项目的代码分开说明。裁剪、构建文件和 `接入说明.md` 由 AI 助手做。引擎的 C++ 有六处改动，都由 AI 助手完成，本人同意：`O5MRendergraphType.h` 里几段不返回值的路径改成抛异常；新增 `O5MInstance`，把实例、设备和队列的建立收进 `core`；`O5MPipeline` 的颜色混合状态；`O5MDevice` 为此多了一个构造参数和两个访问器；`O5MWindow::getNativeWindow()` 暴露 `GLFWwindow*` 给内容缩放和遮挡检测；`O5MRendergraph::compile()` 让 `TexWrite::Present` 后台缓冲的首个屏障从 `COLOR_ATTACHMENT_OUTPUT` 起算以对齐 `imageAvailable` 信号量等待阶段。接口的形状由本人定，例如混合状态用枚举、每个颜色附件一个。引擎的每一处改动在 git 历史里都有，提交信息以 `third_party/o-5M:` 开头。另引入未修改的 Dear ImGui v1.93.1 源码于 `third_party/imgui/`（MIT 许可，逐文件校验 GitHub blob 哈希）。

## 3. 手动解决的工程问题

12 月 7 日在 pod 上部署引擎时出过一连串问题，安装到第七次才跑通。每一条写明是谁发现、谁解决的。

| 问题 | 怎么发现的 | 谁解决 | 怎么解决的 |
|---|---|---|---|
| pod 上从 GitHub 克隆握手失败，压缩包下到 0.8 MB 就停 | 第一次安装卡住 | AI 助手 | 改成逐个文件取，每个文件和 GitHub API 给的哈希比对后才落盘（`bridge/fetch_engine.py`） |
| 从 Hugging Face 下载权重只有 0.17 MB/s，18.7 GB 要 30 小时 | 部署前测速 | AI 助手找到替代源，本人决定可以现场下载 | 权重从魔搭取，大文件逐个核对 sha256（`bridge/setup_pod.sh`） |
| uv 把所有下载压在一条长连接上，这条连接在 pod 上一次次塌掉，装 PyTorch 的五次尝试都停在同样的几个包上 | 装到第五次，日志里的速度不对 | AI 助手 | 让 uv 只解析出锁文件，`bridge/fetch_wheels.py` 用 curl 逐个下载并校验，uv 再从本地安装 |
| `pypi.nvidia.com` 会跳到 `pypi.nvidia.cn`，跳转后的域名仍走代理，只有 0.78 MB/s | 绕过代理后速度没变 | AI 助手 | 跳转后的域名也加进 `NO_PROXY`，变成 11.2 MB/s |
| uv 的下载超时默认 30 秒，装大包时中断 | 一次安装中途报错 | AI 助手 | 放到 300 秒 |
| 封装 uv 的 shell 函数把失败也记成成功，另有一处变量写法不对 | AI 助手为它写的假 uv 测试，在 pod 上跑出来的 | AI 助手 | 改掉两处，测试留着（`bridge/test_uv_wrapper.sh`） |
| `timeout 120` 到点没有杀掉 git，回退的下载一直没开始 | 手动查看进程 | AI 助手 | 改成 `timeout -k 10 120` |
| 预热时报 `InvalidCxxCompiler`：`torch.compile` 运行时需要 g++，镜像里只有 gcc | 第六次安装的日志 | AI 助手 | 装上 g++，写进安装脚本 |
| apt 走代理只有 0.13 MB/s，装 g++ 很慢 | 测速 | AI 助手 | apt 临时改用清华的 Ubuntu 镜像，不改系统里的 sources.list |
| 杀掉卡住的安装后留下孤儿进程；手动杀 uv 又触发了重试，两个安装抢同一个目录 | 看进程树 | AI 助手，是自己造成的 | 按完整的命令行匹配，把整棵进程树一起结束 |
| 盯日志的脚本在数字很大时崩了（awk 把字节数印成科学计数法） | 盯安装时 | AI 助手 | 改成整数输出 |
| macOS 窗口被完全遮挡时 MoltenVK 帧率异常飙到 120 FPS 或在切换瞬间卡 1 秒 | A4 骨架实测帧间隔 | AI 助手 | 查明 AppKit `occlusionState` 为 0 时无垂直同步回传；增加 `WindowVisibility.mm`，被挡住时跳过呈现、按 60 Hz 节拍继续走控制与节拍器 |
| 同一台 Mac 上 Python 与 C++ 的单调时钟差 34.8 天，且 `PROTOCOL.md` 时钟偏移换算符号写反 | `net_cpp` 测试与延迟拆解核对 | AI 助手 | 查明 Python 用 `CLOCK_UPTIME_RAW`、C++ 用 `CLOCK_MONOTONIC_RAW`，改测试为校验偏移稳定性；按 `offset = server - client` 修正网络段公式为 `t_recv - (t_send - offset)` 并同步修文档 |
| 稳态测试卡 2 秒内出现 1 次假欠载和 6 帧跳过 | A4 端到端实测 | AI 助手 | 查明首 chunk 仅 13 帧（0..12），按 `chunk * stride + idx` 会在 chunk 0/1 间造出 3 帧假空洞；`DecodeLoop` 改为按 chunk 连续性分配播放序号并补回归测试 |
| `g1_lake` 真帧回放在默认 500 ms 缓冲下每 chunk 欠载 | A4 30 秒端到端实测 | AI 助手 | 分析 `chunks.jsonl` 发现真模型 16 帧在 300 ms 突发到达后有约 644 ms DiT 静默，锯齿振幅约 11.2 帧高于默认上限 10 帧；验证 `--buffer-ms 750` 后 30 秒 0 欠载，留作 B3 细策略依据 |
| 后台缓冲重建分支在 `acquire` 之前 `resetFences` 的潜在死锁与首个屏障阶段不匹配 | 代码复查与验证层测试 | AI 助手 | 改为仅在 `acquire` 成功后 `resetFences`；修改 `O5MRendergraph::compile()` 使 `Present` 后台缓冲首屏障从 `COLOR_ATTACHMENT_OUTPUT` 起算 |
| G1 实测 RTX 5090 显存两档交替（19 GB ↔ 29 GB）并在重开时冲到 32020 MiB（98.2%） | G1 200 ms 显存曲线分析 | AI 助手诊断，本人批准上 pod 实测 | 写 `bridge/probe_vram.py` 经 `chunk_gate` 逐 chunk 记录 `allocated/reserved`：证实活张量峰值恒定 14983 MiB、无泄漏，尖峰系每轮新建 `vae_stream` 引起的 CUDA 缓存分配器碎片；在 `chunk_gate(0)` 调 `torch.cuda.empty_cache()`（耗时 25–32 ms）将整卡峰值压至 20154 MiB（61.8%） |
| 协议里 Shift 那一位译回的键名是 `Shift`，引擎和假桥接都只认 `ShiftLeft`、`ShiftRight`，按住 Shift 两头都还是走路 | 写桥接前读引擎的 `control.py` | AI 助手 | `bits_to_keys` 对这一位给出两个名字；`keys_to_bits` 从求和改成按位或，否则两个名字会加成别的位 |
| ACK 要的是引擎采样输入的结果，而 `InputState.sample()` 有副作用，会消费按键和鼠标，桥接自己调就抢了模型的输入 | 读 `control.py` 的 `sample()` 和 `make_pose_provider()` | AI 助手 | 不调 `sample()`：包一层 `pipe.pose_provider`，调用前记时刻，调用后读 `control.consumed[-1]` |
| CPU 假模型一起来就采样第一个 chunk，赶在钩子装好之前，这个 chunk 没有 ACK | 端到端测试的输出文件里有一行缺 `ack` | AI 助手 | 假模型下把第一个 chunk 算作预热。真模型的首 chunk 要编译好几秒，没有这个问题 |
| 桥接没有记每个 chunk 的编码耗时，输出文件里是空的 | 端到端测试断言 `enc_ms` 不为空 | AI 助手 | 编码器记下最近一次的耗时，按 chunk 汇总 |
| G2 要先跑脚本按键、再跑客户端按键，中间要重启桥接，模型重新加载并再预热一两分钟 | 写 G2 清单时发现 | AI 助手 | 给桥接发 SIGUSR1 在两种按键来源之间切换，同一个进程，模型只加载一次。信号处理函数只置标志，切换由输入线程做 |
| 渲染器自己发退出标志以后，桥接先一步关连接，渲染器多打一行“连接断了” | 端到端运行的输出 | AI 助手 | 收尾期间的断开不提示，桥接真断掉时照旧报 |
| 测试用的假帧源里 `bytes(n)` 写成了想表示“值为 n 的一个字节”，实际是 n 个零字节 | 桥接报帧长度不对 | AI 助手 | 改成 `bytes([n])`；测试脚手架改成把消费线程的异常报到测试里，不再只表现为超时 |
| 把 G1 日志里进度条的 `0/22`（一轮 22 个 chunk）读成“重开的首个 chunk 是 22 步去噪”，写进了 G1 结果、报告草稿和日记 | A6 学习 spike 讲解前，对照引擎的去噪循环 | AI 助手，是自己造成的 | 更正 G1 结果和报告草稿，日记保留原文并记下更正；顺带查清去噪步数能不能调 |

“本人手动解决”的条目里，AI 助手看得到的只有关 VPN 这一条，以及 pod 的开通、扩容和保持开机。其余待补。

## 4. 关键提示词

- **素材生成**：还没有。
- **运行时代理**：还没有。提示词导演做不做没定。
- **指挥编码助手**：没有逐字保存提示词。要点是每个文件写明用途和取舍、性能数字必须实测并写明出处、卡住先报告、pod 上的操作先征得同意。每天的记录在 `JOURNAL.md`，逐次的改动在 git 历史里。

## 5. 按日记录

### 12 月 7 日

- 建仓库骨架，写协议 `protocol/`、假桥接 `mock/`、录制脚本 `bridge/record_chunks.py`、GPU 会话 G1 的清单。
- 在 pod 上部署引擎（第七次成功），跑基线，录了 132 个 chunk、2091 帧。数字在 `data/metrics/2026-12-07_G1/RESULTS.md`。
- 评估本人的引擎 o-5m 能否接入：本机构建通过，结论是只接 `o5m_core`。随后本人决定裁剪后放进仓库：AI 助手裁出 RHI、RenderGraph、Resources、Platform、Events 五个模块和测试，内置了 tinygltf，MoltenVK 上 5 个测试全过。
- 按本人的决定改 o-5M：补齐 `O5MRendergraphType.h` 里不返回值的路径，属于顺手改的小纰漏，不加功能、不改接口；GLM 的深度范围定义改为随 `o5m_core` 传给使用方。两处由 AI 助手改，本人同意。测试套件按本人的意思不改。

### 12 月 8 日

- 按本人的决定改 o-5M：新增 `O5MInstance`，把实例、物理设备和逻辑设备的建立收进 `core`，由 AI 助手设计；`O5MPipeline` 加颜色混合状态，形状由本人选（枚举，每个颜色附件一个）；`O5MDevice` 多一个构造参数和两个访问器。新增两个测试 `instance_verify` 和 `blend_verify`，都在两个 Vulkan 运行时上通过。本人同意。
- 交换链和每帧资源分配按决定不改；`readwrite` 等用到再改。
- 完成 A4 渲染器骨架全部 9 步：协议 C++ 编解码与对拍、收发与解码线程、抖动缓冲、节拍器、4 槽纹理环、全屏合成与离屏截图、Dear ImGui v1.93.1 引入与 Retina HUD/输入叠层、三份 CSV 指标。补充 o-5M 两处小改动（`getNativeWindow`、`Present` 首屏障阶段）。跑完 5 个 30 秒离屏场景（含 `--validate` 零告警与 KosmicKrisp 对照），数据记入 `data/metrics/2026-12-08_A4/RESULTS.md`。按本人要求不抢占窗口焦点，可见窗口帧率验收留给本人运行。
- 经本人同意在 pod 上完成连续 5 分钟显存与 `empty_cache()` 对照测试（`bridge/probe_vram.py`，数据在 `data/metrics/2026-12-08_G1b_vram/`），查明 32 GB 尖峰根因并验证 25–32 ms 的 `empty_cache()` 钩子可将整卡峰值从 32004 MiB 降至 20154 MiB。
- 建本记录和报告草稿 `docs/报告草稿.md`。

### 12 月 9 日

- 实测各档 JPEG 质量的码率：AI 助手写 `data/metrics/2026-12-09_jpeg_quality/measure.py`，在 `g1_lake` 的录制帧上跑，定下 JPEG、默认质量 75、4:2:0。
- 完成 A5 桥接 v0（`bridge/bridge.py`）：AI 助手先在计划模式里读引擎源码定下接法，方案经本人批准后实现，四步各一个提交。全程没有使用 pod，验证是对着引擎的 CPU 假模型做的，数据在 `data/metrics/2026-12-09_A5_bridge_dry/`。测试 `mock/test_bridge.py` 也是 AI 助手写的。
- 写 G2 清单 `docs/sessions/G2-桥接v0.md`，并把 Mac 这边的步骤对着假模型排练了一遍。
- A6 学习 spike：本人要求从零讲解扩散、流匹配和蒸馏。AI 助手对照引擎源码和论文方法节核实后讲解，没有另存文件。讲解前更正了 12 月 7 日的一处误读（见第 3 节最后一行），并把“去噪步数能不能调”查清后写进路线图第 13 节。
- 本人在这个会话里做的：批准 A5 的方案。其余待补。
