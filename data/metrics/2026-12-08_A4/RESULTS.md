# A4：2026-12-08 渲染器骨架实测结果

客户端构建 `f8c5d34`（Release），硬件 `Mac17,3 (Apple M5)`、24 GB 内存、macOS 26.6。Vulkan 运行时为 MoltenVK 1.4.1（Vulkan 1.4.334）与 KosmicKrisp（Mesa 26.2.0-devel，Vulkan 1.3.350）。

所有端到端场景均在 `--headless --window 1664x928`（离屏 `B8G8R8A8Srgb`，Retina 2× 缩放，含全套 ImGui HUD 与输入叠层，60 Hz 节拍）下跑 30 秒，每个场景的前 2 秒为预热、后 28 秒汇总入 `client_session.csv`。可见窗口垂直同步下的真实帧率验收留给用户本人运行（见文末命令）。

## 端到端 5 场景汇总（2 秒预热后 28 秒）

| 场景 | 运行时 / 验证层 | 输入流 | 缓冲目标 | 渲染帧率 (mean) | 帧间隔 p50/p95/p99 (ms) | 播放帧率 p50 | 欠载 / 重复 | 客丢 / 云丢 | 平均缓冲深度 | RTT p50/min (ms) | 五段延迟中位数：生/编/网/缓/显 (ms) | 出处 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `testcard_val` | MoltenVK + `--validate` | 测试卡 RAW 832×464 | 8 帧 (500 ms) | 59.99 | 16.66 / 19.70 / 20.51 | 15.78 | 1 / 9 | 5 / 0 | 4.09 | 0.25 / 0.15 | 875.2 / 0.8 / 0.4 / 263.1 / 0.06 | `testcard_val/client_session.csv` |
| `g1_lake_buf500` | MoltenVK | `g1_lake` JPEG 回放 | 8 帧 (500 ms) | 60.00 | 16.66 / 18.66 / 20.46 | 13.98 | 16 / 140 | 69 / 0 | 4.57 | 0.26 / 0.15 | 816.4 / 0.0 / 0.1 / 294.6 / 0.01 | `g1_lake_buf500/client_session.csv` |
| `g1_lake_buf750` | MoltenVK | `g1_lake` JPEG 回放 | 12 帧 (750 ms) | 59.98 | 16.65 / 20.30 / 20.71 | 15.99 | 0 / 0 | 15 / 0 | 8.21 | 0.26 / 0.11 | 743.5 / 0.0 / 0.1 / 508.2 / 0.01 | `g1_lake_buf750/client_session.csv` |
| `jitter` | MoltenVK | 测试卡抖动剖面¹ | 8 帧 (500 ms) | 60.00 | 16.65 / 19.79 / 20.52 | 12.98 | 14 / 386 | 107 / 4 | 3.71 | 0.28 / 0.15 | 849.3 / 1.1 / 0.5 / 285.3 / 0.01 | `jitter/client_session.csv` |
| `g1_lake_kk_buf750` | KosmicKrisp | `g1_lake` JPEG 回放 | 12 帧 (750 ms) | 60.00 | 16.66 / 18.68 / 20.39 | 15.98 | 0 / 0 | 15 / 0 | 8.29 | 0.52 / 0.18 | 742.7 / 0.0 / 0.2 / 512.0 / 0.02 | `g1_lake_kk_buf750/client_session.csv` |

¹ 抖动剖面：`--jitter-ms 40 --drop-every 7 --stall-every 11 --stall-ms 300`。

## 解码耗时（`penelopeia_decoder_test`）

- 对照 `mock/fixtures/decoder/`：RAW 逐字节一致，JPEG 与 Pillow 最多差 0，16 项检查全过。
- `data/recordings/g1_lake/` 前 32 帧（832×464，JPEG 质量 90，平均 90.6 KB）：TurboJPEG 解成 256 字节对齐 RGBA，中位数 1.75 毫秒，最大 2.13 毫秒（`decoder_test.log`；另一次冷机单跑曾测得中位数 0.80 毫秒、最大 1.20 毫秒，差异来自单核睿频状态）。16 FPS 下帧间隔 62.5 毫秒，解码占 CPU 预算不足 3%。

## 验证层与跨运行时

- **Vulkan 验证层（含同步验证）**：`testcard_val` 跑满 30 秒（1800 帧，含纹理环上传、重复采样、Dear ImGui v1.93.1 动态渲染与字图上传），`testcard_val/run.log` 验证层输出 **0 行**。
- **MoltenVK 与 KosmicKrisp 一致性**：`g1_lake_buf750` 与 `g1_lake_kk_buf750` 播放帧率（15.99 vs 15.98 fps）、欠载（0 vs 0）、客丢（15 vs 15）、平均缓冲深度（8.21 vs 8.29）与五段延迟中位数一致；离屏 1664×928 截图目视画面、sRGB 色彩和 HUD 排版一致。
- **单元测试与构建**：Release 与 Debug 构建均零警告；渲染器 ctest 5/5、`mock/` unittest 26/26、`third_party/o-5M` ctest 7/7（MoltenVK）全过。

## 从实测中发现的三件事（直接输入 B3）

1. **真模型 644 ms DiT 静默导致的锯齿峰谷**：`g1_lake` 的 16 帧在约 300 ms 的 VAE 解码内集中到达，随后是约 644 ms 的 DiT 静默空窗（`chunks.jsonl` 实测 `first_ready ≈ 611 ms`、`last_ready ≈ 913 ms`、`s_per_chunk ≈ 0.945 s`）。稳态下缓冲深度自然呈锯齿波动，峰谷差约 11.2 帧。A4 默认 `--buffer-ms 500`（目标 8 帧）配 `overDepthMargin = 2`（上限 10 帧）时，上限低于自然锯齿振幅：每次 chunk 峰值都被过载规则削回 8 帧（500 ms），紧接着的 644 ms 空窗必定欠载（30 秒内 16 次欠载、客丢 69 帧）。把缓冲目标抬到 `--buffer-ms 750`（12 帧，上限 14 帧）后，两个运行时上 30 秒均为 **0 欠载、0 重复**，仅因真模型 16.93 fps 略快于 16.0 fps 正常丢弃 15 帧。B3 的过载判据应当基于谷底深度或高于单个 chunk 的突振幅，而不是固定 `target + 2`。
2. **微小速率漂移的累积**：`testcard_val` 30 秒内 `mock_bridge` 的 `s_per_chunk` 均值为 1.0025 秒（`testcard_val/engine_chunks.csv`，29 个 chunk 累计慢了 71.5 ms，约 15.96 fps）。固定 16.0 fps 节拍器在累计漂移超过 50 ms 宽限时仍会触发 1 次欠载。这证明 B3 的自适应播放速率（±3% 到 5%）即使在无网络抖动时也有必要。
3. **本机时钟与偏移符号**：同一台 Mac 上 Python `time.monotonic_ns()` 走 `CLOCK_UPTIME_RAW`（不含休眠），C++ `steady_clock` 走 `CLOCK_MONOTONIC_RAW`（含休眠），差值为一个稳定的大常数（本次会话约 `-3006164 s`），且唤醒时走速一致。`offset = server - client`，因此云端时间戳换算到客户端时钟为 `t_send - offset`，网络段为 `t_recv - (t_send - offset)`（本机回环实测中位数 0.14 到 0.46 ms）。

## 待用户本人运行的可见窗口验收命令

按要求未在无人交互时抢占焦点测可见窗口垂直同步帧率，可在需要时运行：

```bash
# 终端 1：真帧回放
python3 mock/mock_bridge.py --port 9000 --replay data/recordings/g1_lake --replay-timing recorded -v

# 终端 2：渲染器（窗口保持可见 30 秒，按 H / 空格 / R / Esc 与 WASD 核对交互和帧率 >= 58 FPS）
renderer/build/penelopeia_renderer --port 9000 --buffer-ms 750 --duration-s 30 \
  --source mock --session A4_visible --metrics-dir data/metrics/2026-12-08_A4/visible
```

## 目录内容

每个场景子目录包含 `client_frames.csv`、`client_session.csv`、`engine_chunks.csv`、`run.log`、`mock.log`；本目录另含 `decoder_test.log`。
