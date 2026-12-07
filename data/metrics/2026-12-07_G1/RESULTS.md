# G1：2026-12-07 云端基线

引擎 `kaarelkaarelson/lingbot-world-v2-realtime`，提交 `89e8b7f`，预设 `fast`，分辨率 832×464，单张 RTX 5090（32607 MiB，驱动 610.57.04），UCloud compshare 的 pod。全部数字在 pod 本地测得，没有网络介入。每一行都能在下面的日志里找到出处；派生的百分位数由 `python3 summarize.py` 从原始文件算出。

## 基线

| 指标 | 实测 | 出处 |
|---|---|---|
| 每 chunk 耗时，跑分稳态 | DiT 0.631 秒，VAE 解码 0.320 秒，合计 0.951 秒 | `bench_fast.log` 的 `BENCH` 行 |
| 实际播放帧率，跑分 | 16.8 FPS（16 帧除以 0.951 秒） | 同上 |
| 每 chunk 耗时，无窗口连跑 120 秒 | 中位数 1.002 秒，p5 0.809，p95 1.004，最小 0.685，最大 1.010（120 个稳态 chunk） | `headless.tsv` 的 `s_per_chunk` |
| 实际播放帧率，连跑 | 16.0 FPS | `headless.log` 的 `PLAY` 行 |
| 首帧延迟，冷启动含编译 | 67491 毫秒 | `bench_e2e.log` |
| 帧就绪间隔，端到端跑分 | p50 944.6，p95 951.7，p99 951.9 毫秒 | 同上 |
| 首次编译 | 跑分第 1 个 chunk 58.3 秒，第 2 个 8.9 秒，第 5 个 10.5 秒；预热时第 1 个 chunk 131.1 秒 | `bench_fast.log`、`setup.log` |
| 预热时长 | 86.0 秒 | `headless.log` |
| 按键到像素，onset 中位数 | 1681 毫秒（47 次） | 同上 |
| 按键到像素，visible 中位数 | 1766 毫秒（47 次） | 同上 |
| 欠载次数，120 秒内 | 1 | 同上 |
| 丢弃的 chunk，120 秒内 | 0 | 同上 |
| 峰值显存，整段基线 | 32020 MiB，占整卡 32607 的 98.2% | `vram_200ms.csv` |
| 峰值显存，分阶段 | 跑分 27690，端到端跑分 31896，连跑 32020 MiB | 同上 |
| 显存在 30000 MiB 以上的时间 | 56 个采样，约 11 秒 | 同上 |
| GPU 利用率，连跑期间平均 | 69% | 同上 |

作者的参考值是每 chunk 0.98 秒、16.1 FPS（RunPod 的 5090）。这台机器是 0.951 秒、16.8 FPS。

## 峰值显存在哪里

连跑的显存平时在 24000 MiB 上下，重开一轮时冲到 32000 MiB。`play` 默认每 361 帧重开一轮，重开的首个 chunk 是 22 步的完整去噪，120 秒里重开了 5 次。最高的几个采样是 11:11:53、11:12:49、11:13:33，唯一一次欠载在 11:13:35。离显存溢出只剩约 590 MiB，“连续 5 分钟不 OOM”要专门测。

## 安装

| 段 | 实测 | 出处 |
|---|---|---|
| 权重，18.7 GB，魔搭 | 30 分 33 秒，单文件 6.4 到 11.6 MB/s | `weights.log` |
| PyTorch 这一组，28 个包 3.95 GB，curl 逐个下载 | 5 分 43 秒 | `wheels.log` |
| 引擎文件 150 个和两个预编译内核 | 约 2.5 分钟 | `setup_attempt1.log` 的时间戳 |
| 最后一次 `setup.sh`，下载都已完成 | 10 分 32 秒，其中装 g++ 约 3 分钟，加载模型加预热 6 分 58 秒 | `setup.log`、`setup_attempt6.log` |
| 预热本身 | 生成 2 分 26 秒，另有保存视频时的自动调优约 4 分钟 | `setup.log` |

第一次从零装到 READY 没有一次干净的端到端测量，中间改了六次脚本。按各段估计约 50 分钟：下载并行 35 分钟，安装和预热 15 分钟。这是估计，不是实测。

## 录制（清单第 6 步，`bridge/record_chunks.py`）

真模型，湖边场景，脚本式每 2.5 秒点一下 W，录 120 秒，JPEG 质量 90。原始 chunk 在 `data/recordings/g1_lake/`（不进 git），格式见协议附录 A。

| 指标 | 实测 | 出处 |
|---|---|---|
| 录到的 chunk 和帧 | 132 个 chunk，2091 帧；一轮生成的第一个 chunk 是 13 帧，之后每个 16 帧 | `session.json`、`chunks.jsonl` |
| 每 chunk 耗时，16 帧的 chunk | 中位数 0.964 秒（125 个） | `chunks.jsonl` 的 `s_per_chunk` |
| 到第一帧 | 84.3 秒，其中加载和建管线 6.7 秒 | `session.json` |
| 丢弃的 chunk | 0 | 同上 |
| 显存峰值，整卡 | 29761 MiB | 同上 |
| 每帧 JPEG 大小，832×464，质量 90 | 平均 88 KB，中位数 88，p10 83，p90 91，最大 98 | `frames/` 下的文件大小 |
| 折合码率 | 16 FPS 下每秒 1.40 MB，约 11 Mbps | 由上一行算出 |

码率这一行是传输编码的依据：pod 到 Mac 实测 1.2 到 2.9 MB/s，质量 90 的 JPEG 要占其中的一半到全部。

这份录制已用假桥接回放验证过（12 月 7 日在 Mac 上）：`python3 mock/mock_bridge.py --replay data/recordings/g1_lake --replay-timing recorded`，客户端收到 HELLO（832×464、16 FPS、JPEG），按 16.0 FPS 收到帧，每个 chunk 一条 STATS。带 `--include-warm` 时第一帧要等 60 多秒，因为录的是真实的预热。

## 文件

| 文件 | 内容 |
|---|---|
| `baseline.log` | `bridge/baseline.sh` 的输出，三个阶段的退出码、用时和汇总行 |
| `bench_fast.log` | `lingbot bench`：10 个 chunk，前 5 个含编译和预热 |
| `bench_e2e.log` | `lingbot bench --bench_e2e` |
| `headless.log`、`headless.tsv` | `SDL_VIDEODRIVER=dummy lingbot play --headless-seconds 120`，每秒一行状态和逐 chunk 的时间 |
| `vram_200ms.csv` | `nvidia-smi` 每 200 毫秒一行，共 2208 个采样 |
| `setup.log` | 成功的那次安装。`setup_attempt1` 到 `6` 是之前失败的六次 |
| `weights.log`、`wheels.log` | 权重和 PyTorch wheel 的下载记录 |
| `record.log`、`session.json`、`chunks.jsonl`、`timing.tsv` | 录制任务的输出和元数据，帧本身在 `data/recordings/g1_lake/` |
| `summarize.py` | 从原始文件算出上面派生的显存和 chunk 数字 |

## 复现

```bash
scp bridge/baseline.sh penelopeia-pod:~/
bash bridge/pod_job.sh start baseline 'time bash ~/baseline.sh'
python3 data/metrics/2026-12-07_G1/summarize.py data/metrics/2026-12-07_G1
```
