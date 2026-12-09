# A9 各通道的 GPU 时间戳：2026-12-09

**这一版只作功能核对，不是性能数据。** 测的时候这台 Mac 在用电池，上面还有游戏在跑（Slay the Spire 2）：离屏的节拍从平时的 60.0 帧/秒掉到约 19 帧/秒（间隔 p95 约 116 毫秒），一个只做 `sleep_until` 的空循环也被晾到一百多毫秒，和渲染器无关（`machine_state.txt`）。所以下面的绝对值都偏大而且散，同一次运行里交替着测出来的差值才作数。机器空下来、最好插上电之后要重测，命令在最后一节。

## 做了什么

每一拍提交的命令缓冲里打三个标记（`renderer/src/render/GpuTimer.h`，`vkCmdWriteTimestamp`，阶段是 `eAllCommands`，也就是它之前的命令全部做完时写下）：命令缓冲的开头、上传之后、末尾。等过这一拍的 fence 之后取回来，进 `client_frames.csv`、`client_session.csv`、HUD 的“渲染”一节和退出汇总。

| 数 | 含义 |
|---|---|
| 上传 | 神经帧从上传缓冲搬进纹理（`copyBufferToImage`）。只在换了神经帧的那一拍有 |
| 合成 | 上传之后到这一拍结束，包括 HUD。合成和 HUD 分不开，见下面 |
| 帧 | 命令缓冲的第一个标记到最后一个标记。不含等垂直同步、呈现和交换链图像，和 CPU 侧的帧间隔（约 16.7 毫秒）不是一回事 |

标记只打在通道的边界上，也就是任何 rendering 之外。o-5M 的渲染图没有动。

## 时间戳本身可靠吗（`penelopeia_gpu_timer_test`，ctest `gpu_timer`）

| 检查 | 结果 | 出处 |
|---|---|---|
| 两个运行时 | MoltenVK 1.4.1 支持：周期 1 纳秒，有效 64 位。KosmicKrisp（Mesa 26.2.0-devel）的 `timestampComputeAndGraphics` 是假，量不了，测试在它上面跳过 | `gpu_timer_test.log`、`gpu_timer_test_kosmickrisp.log` |
| 是 GPU 的时间，还是 CPU 提交的时刻 | 两个标记之间放 32 MB 的拷贝，时间戳和墙钟时间（提交到 fence）之比 0.88 到 0.98，五次运行 | `gpu_timer_test.log` |
| 量级对不对 | 拷贝从 2 次加到 8 次，时间戳的比值 3.5 到 10.0。理想是 4；8 次那组在 4.7 到 11.8 毫秒之间忽快忽慢，是机器状态 | 同上 |
| rendering 里面的标记分不分得开 | 分不开。叠层从 1 次全屏三角形加到 8 次，标记之前多 5 到 26 微秒，标记之后始终在 0 附近（−0.04 到 +0.08 微秒）。MoltenVK 把它挪到渲染实例结束才取样 | 同上 |
| 带上传的拍贵多少 | 只留首尾两个标记时，带上传的拍比不带的帧多 31 到 55 微秒 | 同上 |
| 上传之后那个标记的代价 | 没有稳定地变慢：打了它，上传加合成合计 68 到 187 微秒；不打，带上传的拍 53 到 187 微秒。五次里三次不比不打慢。这几段是先后测的，受漂移影响 | 同上 |
| 首尾两个标记的代价（GPU） | 一批 120 拍连着提交、GPU 满载，每拍的墙钟时间不打点是 72 到 84 微秒，打了多 8 到 21 微秒 | 同上 |
| 打点的代价（CPU） | 录命令加提交每拍多 5 到 13 微秒（最小值）。p50 是 8 到 49 微秒，受当时的负载影响 | 同上 |
| 一次取样本身 | 不用切换编码器时 1 到 2 微秒 | 同上 |
| 时间戳只看到标记之间 | 连着提交时不打点的一拍 72 到 84 微秒，同一批里时间戳报 30 到 40。命令缓冲首尾的开销不在标记里面 | 同上 |
| 验证层 | 开验证层跑一遍，标准输出和标准错误里都没有验证层的消息 | `gpu_timer_test_validate.log` |

读数：

1. **贵的是命令缓冲首尾的两个标记**，各要为取样单开一个 blit 编码器。上传之后那个落在还开着的拷贝编码器里，代价测不准，但最多也就和首尾那两个一样。
2. **比标记还小的段不作数。** 现在一拍本身只有几十微秒，和打点的代价是同一个量级，所以上传和合成的拆分现在只能看量级。重投影、混合合成、后处理加上去以后每个通道会到几百微秒，那时在每个通道边界加一个标记才量得出东西。每加一个通道：`GpuTimer::Mark` 加一项、`client_frames.csv` 加一列、HUD 加一个数。
3. **合成和 HUD 只能合成一个数。** 要分开只能拆成两个通道，TBDR 上要多一次 tile 的存和读。HUD 的开销用开着和关着 HUD 的两次运行相减。
4. **GPU 的时钟随负载和电源状态变。** 同一组测量的绝对值前后能差一倍多，要互相比的都放在同一段里交替着测，测试先预热半秒。

## 端到端（离屏，假桥接回放 `g1_lake`，目标 1664x928，缓冲 750 毫秒，10 秒）

| 目录 | 内容 | 核对 |
|---|---|---|
| `molvk_hud/` | MoltenVK，带 HUD | 180 行全有 GPU 的时间，其中 92 行有上传；退出汇总有 GPU 一行 |
| `molvk_nohud/` | MoltenVK，`--no-hud` | 187 行全有，96 行有上传 |
| `kk_hud/` | KosmicKrisp，带 HUD | GPU 的三列全空，会话的五个分位数全空；HUD 和退出汇总写明这个运行时不支持 |
| `validate/` | MoltenVK，`--validate` | 退出码 0，标准错误 0 字节，标准输出里没有验证层的消息 |
| `hud_molvk.jpg`、`hud_kk.jpg` | 两个运行时下的截图，“渲染”一节多了 GPU 一行 | |
| `tests.log` | ctest 8 个全过，Python 48 条全过 | |
| `machine_state.txt` | 测量时的电源和负载，空循环和纯自旋的对照 | |

每个目录里 `renderer.out`、`renderer.err` 是渲染器的标准输出和标准错误，`bridge.log` 是假桥接的，`exit_code.txt` 是退出码。每一行都是 31 个字段。帧的时间不小于上传加合成，有几行差几个纳秒，是 CSV 只留 6 位有效数字。

这些运行里 GPU 每拍 p50 是 0.20 到 0.26 毫秒、p95 是 1.0 到 2.8 毫秒（各目录的 `client_session.csv`）。**这是游戏抢 GPU 时量到的，不能当性能数据用。**

## 要重测的

机器空下来（游戏关掉）、最好插上电以后，在仓库根目录：

```bash
renderer/build/penelopeia_gpu_timer_test                 # 存进本目录的 gpu_timer_test.log，跑三到五遍
VK_ICD_FILENAMES=/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json renderer/build/penelopeia_gpu_timer_test
python3 mock/mock_bridge.py --port 9000 --replay data/recordings/g1_lake --replay-timing recorded   # 单独一个终端
renderer/build/penelopeia_renderer --port 9000 --window 1664x928 --buffer-ms 750 --headless --duration-s 12 --source mock --session A9 --metrics-dir data/metrics/2026-12-09_A9_gpu_timestamps/molvk_hud
renderer/build/penelopeia_renderer --port 9000 --window 1664x928 --buffer-ms 750 --headless --duration-s 12 --source mock --session A9 --no-hud --metrics-dir data/metrics/2026-12-09_A9_gpu_timestamps/molvk_nohud
VK_ICD_FILENAMES=/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json renderer/build/penelopeia_renderer --port 9000 --window 1664x928 --buffer-ms 750 --headless --duration-s 12 --source mock --session A9 --metrics-dir data/metrics/2026-12-09_A9_gpu_timestamps/kk_hud
renderer/build/penelopeia_renderer --port 9000 --window 1664x928 --buffer-ms 750 --headless --duration-s 12 --source mock --session A9 --validate --metrics-dir data/metrics/2026-12-09_A9_gpu_timestamps/validate
```

先看 `渲染：` 那一行是不是 60.0 帧/秒，不是就说明机器还忙，别记。重测之后更新这张表、`docs/报告草稿.md` 的 6.5 节和 `AGENTS.md` 里“Mac 上的 Vulkan”的数字。
