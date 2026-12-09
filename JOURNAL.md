# JOURNAL

每日站会记录，每天 10 分钟。周六的评审和回顾也记在这里。

## 12 月 9 日，周三（冲刺 1，第 3 天）

### 今天的三件事

| 谁 | 事项 | 状态 |
|---|---|---|
| 我 | A5 桥接 v0：先在 Mac 上对着 CPU 假模型和渲染器跑通，G2 只做真模型验证 | 完成。真模型的验证排在 G2，清单已写好 |
| 我 | 传输编码定案：用真帧实测各档 JPEG 质量的码率 | 完成，定为 JPEG，默认质量 75 |
| 我 | B2 客户端相机和位姿链路：相机搬到客户端，位姿发给引擎，ACK 回显 | 完成，在 Mac 上对着假桥接和 CPU 假模型通了；真模型排在 G3 |
| 我们 | 本人：可见窗口验收、A7 游戏提案、G2 前重开实例 | 等用户 |

### 环境核对

- 12 月 9 日核对：`ssh penelopeia-pod` 连接被拒，实例应已关闭。引擎、权重和 pod 上的文件随容器盘清空。Mac 上有引擎源码快照（`third_party/lingbot-world-v2-realtime`）和 `data/recordings/g1_lake`，客户端开发不受影响。G2（12 月 11 日）前要重新开通实例，按 `docs/sessions/G1-云端基线.md` 第 3 步重装，约 50 分钟，这一段也计费；新实例的 SSH 地址如果变了，`~/.ssh/config` 由用户自己改。

### 今天完成了什么（第一次会话）

- **传输编码定了：JPEG，质量和色度采样做成桥接的参数，默认质量 75、4:2:0。** 用 `g1_lake` 的真帧实测各档码率（每 5 帧取 1，共 419 帧），数据在 `data/metrics/2026-12-09_jpeg_quality/`。质量 90 是每帧 85.5 KB、每秒 1.34 MB，高于链路下限 1.2 MB/s；质量 75 是每帧 49.6 KB、每秒 0.78 MB，占链路的 27% 到 65%；质量 70 配 4:4:4 是每秒 0.90 MB。放大 2 倍的局部对比图里，90、80、75、70 四档在看图的尺寸下分不出差别，60 和 50 略软。不引入 H.264：两头都要加依赖，JPEG 逐帧独立，按帧打时间戳、丢帧和回放录制都简单，留到 C10 再评估。
- 这台 Mac 上 Pillow 编一帧的中位数是 1.5 到 2.6 毫秒，不是瓶颈；pod 上的编码耗时在 G2 上量（B9）。
- 路线图文档第 13 节补上两条已查清的事：显存两档交替的原因和解法（12 月 8 日的 G1b），渲染器骨架在两个运行时上跑过（A4）。

### 今天完成了什么（第二次会话：A5 桥接 v0）

方案获用户批准后按四步做，全程没有碰 pod。测试从 26 条加到 37 条，渲染器的 5 个 ctest 不变，全过。

- **Shift 的修复（`eaf46f7`）。** `wire.bits_to_keys` 一直把第 10 位译成 `"Shift"`，而引擎的 `InputState` 和假桥接的 `HistoryInput` 只认 `ShiftLeft`、`ShiftRight`，所以客户端按住 Shift，两头都还是走路。现在这一位给出两个名字；`keys_to_bits` 同时从求和改成按位或，两个名字是同一个位，求和会把它加成别的位。
- **假桥接的 JPEG 参数（`116e2ee`）。** `--jpeg-quality`（默认 75）和 `--jpeg-subsampling`（默认 4:2:0），和桥接一致，以后对着假桥接调缓冲深度时码率和真桥接相同。
- **桥接 v0（`2295b65`，之后 `589997a`、`b9461f3` 两次修补）。** `bridge/bridge.py` 分两半：`BridgeServer` 只管协议和网络，不依赖引擎，测试用假帧源驱动；`build_source()` 管引擎接线，`torch` 和 `lingbot` 到这里才导入。线程是主线程取帧和编码、会话线程发送、每个客户端一个接收线程、一个输入线程。引擎只用钩子接入。每个 chunk 的顺序和假桥接一样：ACK、帧、STATS。`--out` 写引擎的 `timing.tsv`、每 chunk 一行的 `bridge_chunks.jsonl` 和 `summary.json`，G2 的数从这里取。
- **Mac 上的端到端，数据在 `data/metrics/2026-12-09_A5_bridge_dry/`。** 渲染器离屏 8 秒：收到 106、解出 106、失败 0，五段延迟都有数。切到客户端按键后，C++ 的 `penelopeia_net_test` 按住 W 和 Shift，ACK 的 forward 是 1.00；脚本点按是 0.20 左右。开验证层跑 6 秒没有任何输出。
- **G2 清单（`d0f66e2`）。** `docs/sessions/G2-桥接v0.md`，9 步，预计 3.5 小时，其中 50 分钟是重装。Mac 这边的步骤对着假模型排练过一遍。

读引擎代码时定下来的几件事，和生成模型有关，记在这里：

- **ACK 只能从 `control.consumed` 里取。** 引擎每个 chunk 开头调一次 `InputState.sample()`，把这段时间的按键切成 4 个槽，算出相机控制量。它有副作用：消费掉按键的边沿、鼠标位移和重开标志。桥接如果自己再调一次，模型拿到的是空的输入。做法是包一层 `pipe.pose_provider`：调用前记下采样的时刻，调用后读 `consumed[-1]`，那一条就是这个 chunk 的采样结果。
- **历史模式（`history`）下，按键有一到两个 chunk 的滞后。** 采样时只看上一个 chunk 到现在这段窗口，窗口均分成 4 个槽，每个槽的按键占比决定这一步走多少。所以点按 0.4 秒 W，在 1 秒的窗口里平均下来是 0.4，再乘步行的 0.5，ACK 里看到 forward 约 0.2。Shift 把 0.5 的步行放大到 1.0 的奔跑。
- **引擎的 chunk 号跨轮单调递增**（`LiveSource` 的 `_chunk_base`），所以渲染器不会看到倒退，重开也认得出来。每轮的第一个 chunk 是 13 帧。
- **`lingbot/worker.py` 只服务离线生成**，驱动不了实时引擎。路线图 B1 里的“常驻”改由桥接进程自己做到：模型只加载一次，客户端断开后等下一个连接。

### 今天完成了什么（第三次会话：A6 学习 spike 的讲解）

本人对扩散、流匹配和蒸馏不了解，要了从零讲的讲解。讲之前对照了引擎源码和论文的方法部分（arXiv 2607.07534 第 3 节），下面是核实过的内容。讲解只在会话里，没有另存文件。

- **快速模型每个 chunk 做 5 次 DiT 前向：4 次去噪，加 1 次写记忆。** 循环在 `lingbot/pipelines/lingbot_world.py` 的 `generate()`。4 次去噪的输入噪声水平是 σ 等于 1.0、0.9375、0.8333、0.625（按调度器的公式算，和引擎 README 写的 100%、94%、83%、63% 一致）。每次由网络预测的速度还原干净结果，`x0 = x − σ·v`，再换一份新噪声加到下一档。第 5 次在 t 等于 0 时跑干净的 chunk，输出不用，只为把它的 K/V 写进缓存，给后面的 chunk 看。
- **基础模型每个 chunk 是 40 步、每步两次前向做 CFG，共 82 次**（`reference/wan/image2video.py` 的 `_generate_causal_pretrain`）。学生每次前向约 0.126 秒（G1 的 DiT 0.631 秒除以 5，是估计），82 次按同样的速度是 10.3 秒（估计），做不到实时。
- **蒸馏是模型作者做的，在论文第 3.3 节。** 一致性蒸馏让学生沿老师的轨迹学会跳步；分布匹配蒸馏在学生自己滚出来的长轨迹上做，减少误差累积。公开的 1.3B 只有蒸馏过的 `causal-fast` 一个版本。
- **更正一处文档错误。** 12 月 7 日写的“重开的首个 chunk 是 22 步的完整去噪”是错的。22 是一轮生成的 chunk 数，来自 `headless.log` 里进度条的 `0/22`。每个 chunk 都是 4 步，重开后的首个 chunk 也一样。`data/metrics/2026-12-07_G1/RESULTS.md` 和报告草稿已改，12 月 7 日的日记保留原文。每轮 22 个 chunk、349 帧，和 `g1_lake` 的录制对得上：chunk 0、22、44、66、88、110 都是 13 帧，前面都隔 0.68 到 0.74 秒。
- **去噪步数能调，命令行没有开关。** 详见路线图第 13 节。

### 今天完成了什么（第四次会话：B2 客户端相机和位姿链路）

用户的意思是先绕开实例、快进到图形部分。图形部分里凡是和神经流打交道的渲染（重投影、混合合成）都要知道两件事：每一帧神经画面是按哪个相机位姿生成的，玩家此刻的相机在哪。以前相机在云端引擎内部，客户端两样都不知道。方案在计划模式里读代码定下，经用户批准，按五步做、五个提交，全程没有碰 pod。测试从 37 条加到 48 条，渲染器的 ctest 从 5 个加到 7 个，全过。

- **客户端相机（`renderer/src/camera/Camera.{h,cpp}`，`1505939`）。** 按键和鼠标位移变成相机轨迹，纯数学、不开窗口。平移是三个轴各一个临界阻尼弹簧，按解析解积分，30、60、144 Hz 下轨迹一样；转向的常数都取引擎的：鼠标每秒 1200 像素等于全速转向，方向键每秒 45°，合起来的角速度不超过 45°/秒，俯仰限在 ±45°。再从轨迹上切出每个 chunk 的 4 个相对位姿。
- **和引擎对拍（`mock/test_camera_cpp.py`）。** 客户端的单步公式就是引擎 `CameraMotionPlanner` 的那一条，拿引擎自己的规划器当标准答案，705 组输入上最大差 5×10⁻¹⁰；常数和按键映射对过引擎的 `InputState`（`data/metrics/2026-12-09_B2_camera/tests.log`）。
- **协议：ACK 回显（`20a0fc7`）。** 引擎在 chunk 开头取的是最新一条 CONTROL，客户端不知道会是哪一条，差一条就每秒丢掉一段运动。所以 ACK 在固定 53 字节后面多一段：被消费的那条的 `t_client` 和实际用的位姿。有没有按长度判断，旧的收方不受影响。
- **两个桥接（`072b60b`）。** 桥接包一层位姿提供器：引擎自己的采样照常跑，最新一条 CONTROL 带位姿就把交给模型的换成客户端的，一轮的第一个 chunk 换成单位矩阵。假桥接照这个做，并且会真的重开一轮了（以前只在 ACK 里带个标志）。
- **渲染器接起来（`c613525`）。** `--poses` 默认关，`--script-keys` 给离屏测量用。引擎相机的记录从 ACK 来（`EngineTrack`），HUD 多一节“相机”，`client_frames.csv` 多 11 列。
- **Mac 上的端到端，数据在 `data/metrics/2026-12-09_B2_camera/RESULTS.md`。** 对假桥接 12 秒：相机随点按每次前进 0.80，帧的位姿都精确停在同一个值上，差小于 0.00001，窗口加回显的往返没有丢运动。假桥接每 22 秒重开一轮跑 30 秒：23.16 秒相机归零，新一轮的首帧 23.90 秒上屏时帧位姿也是 0。对 CPU 假模型的桥接 10 秒：10 个 chunk 里 8 个用了客户端的位姿，桥接 `error=None`。G2 清单里 Mac 这边的步骤重排过，和 A5 时一样（同目录的 `g2_rehearsal/`）。

动手时定下来的几件事：

- **引擎的结构，俯仰着转向会歪。** 引擎把每一步右乘在相机自身上。用它自己的规划器算，先俯视 45° 再右转 90°，视线回到水平而地平线歪 45°；再转 90°，变成仰视 45°、朝后，偏航成了绕着斜轴转一圈。客户端改成没有滚转的朝向：偏航绕世界的竖直轴，俯仰绕相机自己的横轴。这和计划里写的“每拍右乘”不同，是动手时改的，对拍测试里把引擎的这两种情况都钉住了。上一轮我口头总结的“转满 180° 上下颠倒”是错的，已更正。
- **4 个位姿是一段窗口的四等分。** 窗口从上一个被消费的窗口末尾到此刻。不做成“把此刻的速度保持 4 个隐帧”，那样一次 0.4 秒的点按会被放大成一整秒。
- **一轮的第一个 chunk 的 ACK 比画面回到首帧早**，Mac 上是 0.73 秒。这期间上屏的还是上一轮的帧，所以相机归零前的位姿记下来，和那些帧比的时候先把相机换回那一轮的基准。这是计划里没有、写主循环时补上的；脚本只点按 W，端到端里看不出它的作用，单元测试里用转向验过（该是 45°，不换算是 135°）。

测试抓到的三个 bug，都在提交前修掉：位置积分多除了一次 0.25 秒，位移只有应有的十五分之一；限旋转的函数把平移丢了；假桥接重开以后 ACK 里的 chunk 编号变成了一轮内的序号。

### 阻塞和风险

- **pod 关着。** G2 要重开实例并重装，约 50 分钟，也计费。重开和改 `~/.ssh/config` 要用户本人做。
- **GIL 争用没有测过。** 引擎的生成线程对它敏感，引擎自己的注释写过：别的线程空转会把它拖慢。桥接的线程都阻塞在 I/O 上，但 60 Hz 的 CONTROL 和每秒 16 次编码仍会抢 GIL。G2 第 8 步拿 `s_per_chunk_median` 和 G1 的 1.002 秒比。
- **节拍器遇到中途缺帧，或者链路持续低于码率时，会停在欠载态等缓冲攒满。** G2 的条件下够用；下一步给假桥接加带宽上限参数，在 B3 里改。
- **渲染器的 `seq` 每拍加 1**，和协议写的“按键边沿计数”不一致，B5 做按键到像素的回推时再改。
- **位姿注入没有在真模型上验证过。** 四件事排在 G3：转向的符号（按引擎的公式推，ArrowUp 是向下看、鼠标往下是抬头，和一般的 FPS 相反）；模型能接受多大的俯仰角；`--frame_num` 能不能调大，不然每 22 秒自动重开一次，等于每 22 秒传送回起点；每 chunk 的耗时明显高于 1 秒时，位姿会被限幅。退路是只发按键，位姿留给引擎算。
- **重投影能盖住的角度有限。** 延迟 1.5 到 2 秒，转向每秒 45°，上屏的那一帧可能偏离当前视角几十度。这是延迟的固有限制，不是位姿链路的问题；G3 用 `client_frames.csv` 的 `pose_delta_deg` 量出分布，再定 B4 的钳制阈值。

### 下一步

- 用户本人：G2 前重开实例；可见窗口的验收可以并在 G2 第 6 步做；A7 游戏提案（进冲刺 3 之前）。
- 我：按用户的意思先做图形部分，B2 做完了。接下来 A9 各通道的 GPU 时间戳、B4 重投影（先只做旋转）。假桥接加 `--mbps` 和节拍器对缺帧、限速的处理（B3）、A10 报告骨架排在 G2 之后。

## 12 月 8 日，周二（冲刺 1，第 2 天）

### 今天的三件事

| 谁 | 事项 | 状态 |
|---|---|---|
| 我们 | o-5M 的引导封装和混合状态，A4 的前置 | 完成 |
| 我 | A4 渲染器骨架（窗口/离屏、协议、收发/解码/缓冲/节拍器、纹理环与合成、HUD、三份 CSV） | 完成，实测数据在 `data/metrics/2026-12-08_A4/RESULTS.md`；可见窗口帧率验收留给本人跑 |
| 我们 | pod 上的显存测试；pod 开着还是先释放 | 完成 5 分钟显存与 `empty_cache()` 对照，数据已拉回 Mac，待用户关实例 |

### 今天完成了什么（第一次会话）

用户定了四件事：引导收进 `core`，用 `O5M` 的命名，由我来设计；混合状态照渲染图的枚举风格，每个颜色附件一个；交换链和每帧资源分配由我来定；`readwrite` 是计算通道用的，用到再改。

- **`O5MInstance`**（RHI 模块的新文件）：实例、物理设备的选择、逻辑设备和队列的建立，原来每个程序各写一段。`VK_KHR_portability_enumeration` 只在加载器列出它时才请求，`VK_KHR_portability_subset` 只在物理设备列出它时才启用，所以两个运行时上都能跑。要了验证层而它没装时抛异常。`O5MDevice` 多了 `getQueueFamilyIndex()` 和 `getEnabledExtensions()`，原来的构造函数不变。
- **颜色混合状态。** `ColorBlend { Off, Alpha, Premultiplied, Additive }` 加 `fromBlendToAttachmentState`；`O5MPipelineSpec` 多了和 `colorFormats` 平行的 `colorBlends`，留空就是不混合，已有管线的行为不变。
- **验证。** 单独构建零警告。MoltenVK 上 ctest 7 个全过。KosmicKrisp 上 `resmgr_cycle`、`instance_verify`、`blend_verify` 过；四个旧测试自己建设备，无条件启用 `VK_KHR_portability_subset`，按决定没改，仍停在那里。仓库外一个从不显示的窗口走完实例、surface、设备、交换链，三帧带混合的三角形画到后台缓冲并呈现，两个运行时上带不带验证层共四遍都通过，验证层没有任何输出。`blend_verify` 的读回值和手算的期望一致：Alpha 和 Premultiplied 得到同一个结果，只差 alpha 通道 1，是 8 位定点混合的舍入。
- **决定不改的。** 交换链保持 FIFO 和颜色附件的用途，渲染器直接画到后台缓冲。每个资源单独分配显存、渲染图每帧重建也不改：神经帧的纹理长期存在，每帧用 `importTexture` 导入。

### 今天完成了什么（第二次会话：A4 渲染器骨架）

方案获用户批准后按 9 步顺序实现，按用户要求不抢占焦点、不测可见窗口帧率（改用离屏 `--headless` 与 `--screenshot` 读回 PNG 核对画面与排版，可见窗口命令留给用户本人运行）。

- **o-5M 的两处小改动**（均已记入 `third_party/o-5M/接入说明.md`）：`O5MWindow::getNativeWindow()` 暴露 `GLFWwindow*`（给 Retina 缩放和窗口遮挡检测，提交 `93afff8`）；`O5MRendergraph::compile()` 让 `TexWrite::Present` 的后台缓冲首个屏障从 `COLOR_ATTACHMENT_OUTPUT` 起算而非 `TOP_OF_PIPE`，与 `execute()` 等待 `imageAvailable` 的阶段对齐，新增 3 项测试（提交 `78af0a6`）。
- **协议、网络、视频管线**：C++ 协议编解码与 `wire.py` 双向对拍（`wire_cpp`）、`NetClient` 收发双线程与时钟偏移（`net_cpp`）、`FrameBuffer` + `Pacer` + TurboJPEG `Decoder` + `DecodeLoop`（`pacer`、`framebuffer`、`decoder` 五个 ctest 全过）。在 `g1_lake` 前 32 帧上 TurboJPEG 解 832×464 JPEG 到 256 字节对齐 RGBA 中位数 1.75 毫秒（此前一次单跑 0.80 毫秒）。
- **GPU 通路、离屏截图与 Dear ImGui HUD**：4 槽常驻映射 `TextureRing`（`eR8G8B8A8Srgb`）、每帧按需建 `upload -> composite（保持宽高比全屏三角形 + 叠层）-> 可选 readback` 的 `Composer`、`OffscreenTarget`（`--headless` / `--screenshot`）；扩展 `bridge/fetch_engine.py --repo` 拉取并逐文件校验哈希引入 Dear ImGui v1.93.1（`third_party/imgui/`）；实现 7 块左上 HUD 面板（含 256 项 sRGB→线性顶点色查表、macOS SFNSMono + 系统黑体动态字图、Retina 2× 缩放）和右下输入叠层。
- **三份 CSV 指标与 5 场景 30 秒实测**：实现 `Metrics`（内存攒记录、退出时一次写盘，不干扰 60 Hz 渲染循环），修正 `protocol/PROTOCOL.md` 第 5 节偏移换算的符号（`t_send - offset`）。在 `data/metrics/2026-12-08_A4/` 跑完 5 个 30 秒离屏场景：Release 与 Debug 构建零警告，MoltenVK 开 `--validate`（含同步验证）30 秒零告警，MoltenVK 与 KosmicKrisp 结果与截图一致。
- **四个实测发现**：
  1. **窗口完全被挡住时 macOS 不回传垂直同步**：AppKit `occlusionState` 为 0 时 MoltenVK 渲染循环会空转或卡 1 秒。`WindowVisibility.mm` 在被挡住时跳过呈现、按 60 Hz 节拍继续跑控制和节拍器。
  2. **本机时钟起点差 34.8 天**：macOS 上 Python `time.monotonic_ns()` 走 `CLOCK_UPTIME_RAW`（不含休眠），C++ `steady_clock` 走 `CLOCK_MONOTONIC_RAW`（含休眠），偏移为稳定大常数（约 `-3006164 s`）且走速一致。
  3. **首 chunk 13 帧空洞 bug（已修）**：原用 `chunk * stride + idx` 做播放序号会在 13 帧的首 chunk 和下一 chunk 之间产生 3 帧假空洞导致假欠载；改为 `DecodeLoop` 按 chunk 连续性分配播放序号后消除。
  4. **真模型 644 ms DiT 空窗与缓冲上限（留给 B3）**：`g1_lake` 16 帧在 300 ms 内集中到达，随后约 644 ms 无帧，自然锯齿振幅约 11.2 帧；默认 `--buffer-ms 500`（8 帧）配 `overDepthMargin = 2`（上限 10 帧）每次峰值都被削掉导致 30 秒 16 次欠载，换 `--buffer-ms 750`（12 帧）后两套运行时均 30 秒 **0 欠载**。另外 `mock_bridge` 30 秒累计慢 71.5 ms 会触发 1 次欠载，印证 B3 需要自适应播放速率。

### 今天完成了什么（第三次会话：pod 连续 5 分钟显存与 `empty_cache()` 对照）

用户同意在关闭实例前先跑完连续 5 分钟显存测试。写 `bridge/probe_vram.py`（提交 `b1c50cd`），先在本机 `DryPipe` 验过接线，再经 `bridge/pod_job.sh` 在 `penelopeia-pod` 上一次跑完两阶段（总计 497 秒、18 轮、403 chunk、6368 帧，0 OOM、0 丢弃），全部原始数据拉回 `data/metrics/2026-12-08_G1b_vram/`（`RESULTS.md`）：

- **5 分钟稳态（原样 299 秒，14 轮重开）**：全程无 OOM、无显存泄漏；活张量 `allocated` 稳态 8673–10547 MiB、峰值 14983 MiB（18 轮恒定）。两档交替（19 GB ↔ 29 GB）和 32 GB 尖峰（`peak_reserved` 31420 MiB、`nvidia-smi` 32004 MiB）完全来自 `memory_reserved`——每轮重开 `generate()` 新建 `vae_stream`，PyTorch CUDA 缓存分配器跨流复用失败另开新段，偶数轮撞到显存上限触发内部清缓存才回落，同时把该轮首 chunk 拖到 2.78–3.26 秒。
- **`empty_cache()` 对照（同一预热进程内 90 秒，4 轮 `r=15..18`）**：仅在 `pipe.chunk_gate(0)` 调一次 `torch.cuda.empty_cache()`，单次耗时 **25.4–31.6 ms**，两档交替和 32 GB 尖峰完全消失，`peak_reserved` 从 31420 MiB 降至 **19428 MiB**，`nvidia-smi` 峰值从 32004 MiB（98.2%）降至 **20154 MiB（61.8%，直降 11.85 GB）**，首 chunk 中位数从 1.55 秒降到 1.40 秒，稳态每 chunk 仍为 0.967 秒。A5 真实桥接将直接内置这条两行钩子。

### 阻塞和风险

- **pod 数据已全部拉回并核对完毕，等待用户关实例停计费。** G2 重开实例时按 `docs/sessions/G1-云端基线.md` 第 3 步重装（约 50 分钟）。
- **峰值显存风险已解除**（`empty_cache()` 把峰值压到整卡 61.8%，剩余 >12 GB 余量）。
- **可见窗口下的帧率验收（≥ 58 FPS）与手动按键/缩放核对**留给用户本人运行（命令记在 `data/metrics/2026-12-08_A4/RESULTS.md`）。
- 仍待定：传输编码（JPEG 质量 vs H.264），pod→Mac 带宽实测 1.2–2.9 MB/s。

### 下一步

- 用户关掉 pod 实例；确认传输编码方案。
- 冲刺 1 下一项：A5 真实桥接（`bridge/bridge.py`，内置 `chunk_gate(0)` 的 `empty_cache()`，先在 Mac 上对 `DryPipe` 与渲染器联调，再在 G2 上连真模型）。

## 12 月 7 日，周一（冲刺 1，第 1 天）

### 今天的三件事

| 谁 | 事项 | 状态 |
|---|---|---|
| 我们 | G1 云端会话：部署、基线、录制（A1）。pod 上的安装和基线由 ZCode 经 SSH 代跑，用户同意；清单是 `docs/sessions/G1-云端基线.md` | 完成，数字在 `data/metrics/2026-12-07_G1/RESULTS.md` |
| 我 | 开工包：仓库骨架、协议、指标格式、假桥接、录制脚本、G1 清单（A2、A3 的第一版） | 完成 |
| 我们 | 下一步：渲染器骨架（A4） | 未开始 |

### 环境核对

- Vulkan SDK 1.4.350.1 已装，`glslc` 和 `vulkaninfo` 在 PATH 上。两个运行时的驱动清单都在：MoltenVK 和 KosmicKrisp。第三次会话跑了 `vulkaninfo`：默认枚举顺序里 MoltenVK 在前（1.4.1，Vulkan 1.4.334），KosmicKrisp 是 Mesa 26.2.0-devel（Vulkan 1.3.350）。
- pyenv 里是 Python 3.12.13，和引擎要求的 3.12 一致。这个 Python 里有 torch 2.13、numpy、Pillow，所以引擎的 CPU 假模型能在本机跑。
- 第一次核对时缺 `ninja`，`cmake` 只有 pip 装的那份。第三次会话再看，cmake 4.4.3、ninja、glfw 3.5.1、glm 1.0.3 都已用 Homebrew 装好；PATH 上先碰到的 `cmake` 仍是 pip 装的 3.31，要用 `/opt/homebrew/bin/cmake`。
- 这台 Mac 是 Apple M5、24 GB 内存、macOS 26.6（第三次会话查到），比原来按 16 GB 的假设宽裕。
- 云端实例已核对（只读）：`ssh penelopeia-pod` 可连。RTX 5090（32607 MiB，驱动 610.57.04），Ubuntu 22.04.5，14 核，64 GB 内存，根盘扩容后 100 GB、可用 98 GB。只有 Python 3.10，没有 git、tmux、uv、pip。16:50 再看时家目录是空的，说明扩容时实例被重启过，容器盘上的东西都清掉了。

### 今天完成了什么（第二次会话）

- `third_party/lingbot-world-v2-realtime`：引擎源码的本地快照，215 个文件，对应提交 `89e8b7f`，逐个核对过大小。这个网络下 `git clone` 卡死、压缩包只有约 54 KB/s，所以改为按文件从 raw 地址抓取。
- 用这份快照把录制脚本的 CPU 假模型接线检查又跑了一遍，通过。
- `bridge/setup_pod.sh`：pod 上的安装脚本，权重从魔搭取，见下面“阻塞和风险”的第三条。自检在 Mac 上通过；第三次会话在 GPU 上跑通了，中间改了六次。
- G1 清单按这台 pod 的实测情况重写。

### 今天完成了什么（第三次会话：服务器端部署）

用户同意在这台 pod 上下载、部署并跑基线，并关掉了 Mac 上的 VPN。下面是实测，不是估计。

- **带宽复测。** pod 到 Mac 2.86 MB/s（之前测是 1.2），Mac 到 pod 1.42 MB/s。pod 出网总带宽约 12 MB/s，几条下载并行时按这个总数分。各个源的速度差上百倍：魔搭 6.4 到 11.6 MB/s，清华 PyPI 镜像 5.7，download.pytorch.org 4.5，GitHub 镜像 gh-proxy.com 3.6 到 6.6；PyPI 直连 0.32，GitHub 发布文件 0.2，GitHub raw 0.012，克隆和压缩包走不通。
- **pod 上装了 git、tmux、libgl1、g++。** git 是引擎常驻 worker 算代码指纹要用的；镜像里没有 libGL.so.1，OpenCV 一 import 就失败；g++ 是 `torch.compile` 在运行时要的，只跑 GPU 也一样。
- **引擎文件改成逐个取并校验。** `bridge/fetch_engine.py` 向 GitHub API 要提交的文件清单，每个文件下载后和清单里的 git 哈希比对，一致才落盘，所以可以先走镜像。150 个文件 17 MB，0 个失败。两个预编译内核同一办法，和 API 的 sha256 比对：flash_attn 256 MB 走镜像 39 秒，直连要 21 分钟。本机快照的 215 个文件也按 blob 哈希复核了一遍，全部一致。
- **`bridge/pod_job.sh`**：在 pod 上后台跑长任务，从 Mac 启动和盯日志，断线不影响。
- **`bridge/setup_pod.sh`** 改成两个进程：`--weights` 先下权重，另一个装环境，同一批文件按目录加锁，不会同时写。uv 的超时从 30 秒放到 300 秒（装 PyTorch 时中断过一次），uv 的索引指向清华镜像。PyTorch 这一组不让 uv 下载：uv 把下载全压在一条长连接上，这条连接在 pod 上一次次塌掉，所以改成 uv 解析出锁文件、`bridge/fetch_wheels.py` 用 curl 逐个下载并按 sha256 校验、uv 再从本地安装，28 个包 3.95 GB 用了 5 分 43 秒。apt 走清华的 Ubuntu 镜像。
- **`bridge/baseline.sh`**：G1 的跑分、端到端跑分、无窗口两分钟和显存记录，一次跑完。
- **基线跑出来了。** 跑分稳态每 chunk 0.951 秒（DiT 0.631 加 VAE 解码 0.320），16.8 FPS；无窗口连跑 120 秒是每 chunk 1.002 秒、16.0 FPS；按键到像素 onset 中位数 1681 毫秒、visible 1766 毫秒；欠载 1 次、丢弃 0。作者在 RunPod 的 5090 上是 0.98 秒、16.1 FPS。全部在 `data/metrics/2026-12-07_G1/`。
- **录制成功，真帧可以在本机回放了。** 132 个 chunk、2091 帧，一轮生成的第一个 chunk 是 13 帧。JPEG 质量 90 每帧平均 88 KB。已用假桥接回放验证：客户端按 16.0 FPS 收到帧。
- **评估了用户的 Vulkan 引擎 o-5m。** 快照在 `third_party/o-5M/`，提交 `2d26c70`。本机构建通过，`ctest` 3/3，三个离屏验证程序在 MoltenVK 上全过。结论是只接它的核心库 `o5m_core`，不接 viewer 和 ECS。KosmicKrisp 上因为无条件启用 `VK_KHR_portability_subset` 而失败；viewer 在 HEAD 上着色器改到一半，跑不起来。接入方式在第五次会话定了，见下。

### 今天完成了什么（第四次会话：收尾）

- G1 的数据入库并提交（`data/metrics/2026-12-07_G1/`），G1 清单按实际跑通的步骤重写。
- **重看基线数据，得到客户端缓冲的依据。** 重开会断供：每次重开，上一轮最后一帧解码完到新一轮开始生成隔 0.68 到 0.74 秒，新一轮的首个 chunk 节奏 1.33 到 1.39 秒，之后四个 chunk 加速追回。引擎自带的播放队列中位数 9 帧（约 0.56 秒），最多 14 帧；120 秒里 5 次重开欠载了 1 次，欠载前队列是 9 帧，欠载时是 0。客户端的缓冲要比这段断供加上网络抖动更深。显存的两档交替见下面“阻塞和风险”的最后一条。`summarize.py` 能把这两组数从原始日志里算出来。
- 重读题目，确认交付要求：报告是 4 到 6 页的 SIGGRAPH 风格 PDF；`AI_Usage_Log.md` 要写明用了哪些 AI 工具和模型、关键提示词、手动解决的工程问题。建了 `AI_Usage_Log.md` 和报告草稿 `docs/报告草稿.md`，G1 的数字写进了实验一节。两份都是草稿，要本人过目。
- `bridge/test_uv_wrapper.sh`：安装脚本里 uv 封装的测试，之前只放在临时目录，现在收进仓库，Mac 和 pod 上都能跑。

### 今天完成了什么（第五次会话：o-5M 进仓库）

用户定了：可以改引擎，只保留 `core` 的渲染部分，裁剪后放进 `third_party`，修改的事以后再讨论。

- **`third_party/o-5M/` 是裁剪版，进 git。** 留 `core` 的 RHI、RenderGraph、Resources、Platform、Events 五个模块，依赖是单向的：Events 和 RHI 在底，Platform 只依赖 Events，RenderGraph 和 Resources 只依赖 RHI。裁掉 Scene（ECS 和挂在它上面的自由视角相机）、Renderer（剔除、绘制项、材质表，`core` 里没有别的模块引用它）、两个示例程序、`shaders/`、`assets/`（共 12.5 MiB）。快照 114 个文件，留了 54 个。`core` 的 C++ 源码没有改。
- **tinygltf 改成内置。** 上游用 FetchContent 从 GitHub 拉 v2.9.4，这个网络下取不到。`tiny_gltf.h`、`json.hpp`、许可证和 `stb_image_write.h` 取自同一标签，每个文件的 git 哈希和 GitHub API 给出的一致。补了 `stb_image_write.h`，上游是从 tinygltf 的检出里拿到的。
- **验证。** 单独构建通过；ctest 在 MoltenVK 上 5 个全过；作为子目录被仓库外的工程 `add_subdirectory`，构建、链接、运行通过。完整的快照移到 `third_party/o-5M-upstream/`，不进 git。
- **`o5m_core` 在 KosmicKrisp 上也能跑，卡点在建设备的那一段。** 测试程序在 Apple 上无条件启用 `VK_KHR_portability_subset`，KosmicKrisp 没有这个扩展，四个建设备的测试停在 `ErrorExtensionNotPresent`。`core` 里没有任何 `__APPLE__` 代码。在仓库外的副本上把这一段改成只启用设备支持的扩展，KosmicKrisp 上 4 个全过。仓库里的文件没有改。
- **编译警告指向 `O5MRendergraphType.h` 的三处**：第 266 行和第 332 行的 lambda 有不返回值的路径，走到是未定义行为，作者在注释里已经记了；第 239 行的 switch 漏了一个枚举值。连同其余已知问题记在 `third_party/o-5M/接入说明.md` 的“要改的地方”，等讨论。

### 今天完成了什么（第六次会话：o-5M 的两处修改）

用户定了三件事：测试套件不用管；渲染图的小纰漏顺手改，不加功能、不改接口；GLM 的定义直接改。

- **`O5MRendergraphType.h`**：`fromUseToSyncScope`、`toImageUsage`、`toBufferUsage` 里，用法和分支对不上时原来走到 lambda 的末尾，是未定义行为，编译器报 45 条警告。现在都抛异常，合法输入不变，签名没有改。`rendergraph_tests` 加了 9 项检查，15 项变 24 项；对着旧头文件编时其中 6 项失败。
- **`GLM_FORCE_DEPTH_ZERO_TO_ONE`** 从顶层的 `add_compile_definitions` 改成 `o5m_core` 的 PUBLIC 定义。改之前，仓库外的工程不自己定义时 `glm::perspective(1, 1, 1, 2)[2][2]` 是 -3，`o5m_core` 自己编出来的是 -2，两边的 glm 配置不一致；改之后外面也是 -2。
- **验证**：单独构建没有警告；MoltenVK 上 ctest 5 个全过。仓库外的副本只改了测试程序建设备的那一段，在 KosmicKrisp 上 4 个全过，MoltenVK 上也是 4 个全过。仓库里的测试程序没有为 KosmicKrisp 改动。
- **发现但没有动**：`O5MPassBuilder::readwrite()` 声明的读写不进依赖图，`compile()` 只用 `reads` 和 `writes` 建边。目前没有调用方。记在接入说明里，等讨论。

### 阻塞和风险

- **pod 到 Mac 带宽 1.2 到 2.9 MB/s**（SSH 实测，12 月 7 日两次，关掉 VPN 后是 2.86），是帧链路的风险。触发条件：单流实测确认上限后仍低于帧流需求，就换机房或加深缓冲 + 降画质。对应路线图风险表“网络延迟或抖动大”一条，触发条件从延迟改为带宽。
- 权重下载在 pod 上极慢（hf-mirror 实测 229 KB/s，6.84 GB 约需 8.5 小时），G1 前 **不要在云端会话里现场下载权重**，需要提前预热或确认 `/model` 平台盘的获取渠道。
- **上一条的解法（12 月 7 日 16:50 实测），现场下载可以做了。** 模型在魔搭（ModelScope）上有一份：`robbyant/lingbot-world-v2-1.3b-causal-fast` 的全部文件，以及 14B 仓库里需要的 7 个共享文件。同一台 pod 上实测下载速度，魔搭是 8.00 MB/s，hf-mirror 是 0.17 MB/s。约 18.7 GB 权重按 8 MB/s 算是 40 分钟。正确性核对过：大文件的 sha256 在两个站点逐个相同，几个小的配置文件下发的字节逐个相同。魔搭的文件清单里非大文件的 `Sha256` 字段不是内容的 sha256，不要拿它校验小文件。`bridge/setup_pod.sh` 用一个 shell 函数顶替 `hf download`，其余照跑引擎自己的 `setup.sh`，大文件下载后校验 sha256。
- **带宽上限对帧链路的含义（估计，等真实帧再定）。** 1.2 MB/s 约合 9.6 Mbps。原始帧每秒 16 帧要 18.5 MB/s，走不了这条链路。JPEG 质量高时每帧估计 60 到 110 KB，即每秒 1.0 到 1.8 MB/s；录制拿到真实帧后实测，质量 90 每帧平均 88 KB，16 FPS 下每秒 1.40 MB，落在估计区间里，占这条链路的一半到全部；质量降到 50 到 60，估计每秒 0.4 到 0.6 MB/s。H.264 或 H.265 视频流估计每秒 0.25 到 0.5 MB/s。所以编码方式从“可选实验”变成必须先定的事。
- **峰值显存占整卡 98%。** 基线连跑时峰值 32020 MiB，整卡 32607。第四次会话按每次重开重看了采样：显存是两档交替的，一轮稳在 19500 到 20100 MiB，下一轮稳在 29200 到 29900 MiB；32 GB 的尖峰只出现在从高档那一轮重开的时刻，冲上去之后立刻回到 19 GB。`play` 默认每 361 帧重开，重开的首个 chunk 是 22 步的完整去噪，120 秒里重开 5 次。引擎在提示词第一次编码后就把 11 GB 的 T5 编码器挪回 CPU（`lingbot/pipelines/lingbot_world.py`），读了重开路径（`lingbot/play/live.py`）：重开是用同一个 `pipe` 对象再调一次 `generate()`，播放模式下没有任何地方调 `torch.cuda.empty_cache()`。两档的差别是上一轮留下的活张量，还是缓存分配器留着的空闲块，光读代码分不出来。桥接可以在 `pipe.chunk_gate` 钩子里每个 chunk 记一次 `torch.cuda.memory_allocated()` 和 `memory_reserved()`，不改引擎；如果只有后者高，重开后调一次 `empty_cache()` 就能消掉尖峰。G2 之前要专门测连续 5 分钟。

### 明天

- 和用户讨论接入说明里还没动的几条：实例、设备、队列的建立放在哪，混合状态，交换链的用途和呈现模式，每帧的资源分配，`readwrite` 进不进依赖图。讨论完出 A4 的方案。
- 开始 A4 渲染器骨架，对着假桥接开发。现在有真帧可以回放：`python3 mock/mock_bridge.py --replay data/recordings/g1_lake --replay-timing recorded`。
- G2 之前在 pod 上测连续 5 分钟的显存，重点看重开那一刻。桥接先在 `pipe.chunk_gate` 里加上 `memory_allocated` 和 `memory_reserved` 的记录，和测试一起跑。
- 通读 `AI_Usage_Log.md` 和报告草稿，补上只有本人知道的条目；定报告用中文还是英文、用什么排版。
- 给假桥接加带宽限制参数，对着 1.2 到 2.9 MB/s 的上限开发客户端缓冲。
- 学习 spike A6：扩散、流匹配、蒸馏，4 小时时间盒。
