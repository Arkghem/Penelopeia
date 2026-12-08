# G1b：2026-12-08 连续 5 分钟显存与 `empty_cache()` 对照实测

硬件与环境同 G1：UCloud compshare pod，单张 RTX 5090（`nvidia-smi` 报告 32607 MiB，`torch.cuda.mem_get_info` 可用总量 32150 MiB，驱动 610.57.04），引擎 `kaarelkaarelson/lingbot-world-v2-realtime`（提交 `89e8b7f`），预设 `fast`，832×464，场景 `lake`，每轮 `frame_num = 361`（22 个 chunk，约 21–22 秒一轮），脚本按键同 G1。

用 `bridge/probe_vram.py`（提交 `b1c50cd`）仅经 `pipe.chunk_gate` 钩子采集，不改引擎源码；同步跑 `nvidia-smi -lms 200`（`vram_200ms.csv`）。总时长 497.2 秒，跑完 18 轮、403 个 chunk、6368 帧，**0 次 OOM、0 丢弃 chunk**。

## 结论摘要

1. **连续 5 分钟无 OOM、无显存泄漏**：阶段 1（引擎原样跑 299.0 秒，涵盖 14 轮重开）全程未崩；活张量 `memory_allocated()` 稳态恒定在 `8,673–10,547 MiB`，单 chunk 计算峰值 `max_memory_allocated()` 恒定在 **`14,933–14,984 MiB`**，18 轮之间浮动不超过 1 MiB。
2. **两档交替与 32 GB 尖峰已查明是 PyTorch CUDA 缓存分配器碎片，而非活张量**：`lingbot_world.py` 每次重开进入 `generate()` 都会新建一个 `vae_stream = torch.cuda.Stream()`；旧流上释放的显存块留在 `memory_reserved()` 缓存池里，新一轮在新流上分配时向驱动额外申请约 9–10 GB 新段，把 `reserved` 推到 `28,482–29,266 MiB`。下一轮重开时继续申请，瞬间撞到 `31,278–31,420 MiB`（`nvidia-smi` 实测峰值 **`32,004 MiB`，占整卡 98.2%**），触发 PyTorch 内部的防 OOM 自动清缓存，把 `reserved` 一次性打回 `17,940–18,800 MiB`，由此形成严格以 2 轮为周期的锯齿振荡。撞墙清缓存也拖慢了该轮首 chunk 的耗时（中位数 1.55 秒，6 次冲到 2.78–3.26 秒）。
3. **每轮首 chunk 调一次 `torch.cuda.empty_cache()` 彻底消除高档与尖峰**：阶段 2（同一预热进程内继续跑 90.1 秒，4 轮重开 `r=15..18`）在 `chunk_gate(0)` 调一次 `torch.cuda.empty_cache()`，单次耗时仅 **`25.4–31.6 ms`**，立刻把 `reserved` 从 `19,428 MiB` 降到 `9,728 MiB`，随后整轮稳定在 **`19,428 MiB`**（`nvidia-smi` 全程峰值 **`20,154 MiB`**，占整卡 **61.8%**，比原样直降 **11,850 MiB**，留出超过 12 GB 余量，30 GB 以上采样数为 **0**）。桥接（A5）接入时只需在 `chunk_gate(0)` 调一次 `torch.cuda.empty_cache()`。

## 分阶段汇总

| 阶段 | 时长 / 轮次 | 活张量 `alloc` (MiB) | 单 chunk 活张量峰值 `peak_alloc` (MiB) | PyTorch 保留池 `reserved` (MiB) | `peak_reserved` (MiB) | `nvidia-smi` 峰值 (MiB) | ≥ 30000 MiB 采样数 | `empty_cache` 耗时 | 稳态 chunk 中位数 / p95 (s) | 首 chunk 中位数 / 最大 (s) | 出处 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `warmup` | 80.7 s（r=0 前 7 chunk） | 8671–10506 | 15014 | 16840–23340 | 31116 | 31840 | 7 / 404 | — | — | — | `summary.json`、`vram_200ms.csv` |
| `baseline`（原样） | 299.0 s（r=0..14，304 chunk） | 8673–10547 | 14983 | 17940–29266 | 31420 | **32004** | 2 / 1499 | — | 0.966 / 0.968 | 1.550 / 3.262 | `vram_chunks.csv`、`vram_200ms.csv`、`timing.tsv` |
| `empty_cache`（r=15..18） | 90.1 s（4 轮，92 chunk） | 8673–10547 | 14984 | 18012–19428 | **19428** | **20154** | **0 / 346** | 25.4–31.6 ms（4 次） | 0.967 / 0.970¹ | 1.397 / 1.696 | 同上 |

¹ `empty_cache` 阶段 `r=16 c=12`（全局 chunk 364，非 `empty_cache` 调用点）出现 1 次单 chunk 抖动 3.834 秒，其余 67 个稳态 chunk 均在 0.97 秒左右（p95 = 0.970 秒）。

## 逐轮对照（节选相邻四轮与 `empty_cache` 四轮，单位 MiB）

| 轮次 | 阶段 | `alloc` 范围 | `peak_alloc` | `reserved` 范围 | `peak_reserved` | `nvidia-smi` 峰值 | `empty_cache` |
|---|---|---|---|---|---|---|---|
| r=1 | `baseline` | 8673–10545 | 14981 | 19584–29266 | 29266 | 29992 | — |
| r=2 | `baseline` | 8673–10543 | 14983 | 18234–29266 | **31420** | 29992 | — |
| r=3 | `baseline` | 8673–10545 | 14981 | 18800–28482 | 28482 | 29208 | — |
| r=4 | `baseline` | 8673–10547 | 14983 | 17940–28482 | **31278** | **32004** | — |
| r=13 | `baseline` | 8673–10545 | 14982 | 19356–29038 | 29038 | 29764 | — |
| r=14 | `baseline` | 8673–10543 | 14983 | 18234–29038 | **31334** | 29764 | — |
| r=15 | `empty_cache` | 8673–10547 | 14982 | 18012–19428 | **19428** | **20154** | 25.4 ms |
| r=16 | `empty_cache` | 8673–10547 | 14984 | 18012–19428 | **19428** | **20154** | 25.7 ms |
| r=17 | `empty_cache` | 8673–10547 | 14984 | 18012–19428 | **19428** | **20154** | 31.6 ms |
| r=18 | `empty_cache` | 8673–10512 | 14984 | 18012–19428 | **19428** | **20154** | 25.7 ms |

注：`r=2, 6, 8, 12, 14` 的 `peak_reserved` 均达 31.3–31.4 GiB，因为防 OOM 清缓存脉冲短于 200 ms，`nvidia-smi` 采样只抓到 `r=4`（32004 MiB）和 `r=10`（31428 MiB），而 `torch.cuda.max_memory_reserved()` 精确抓到了每一次偶数轮尖峰。

## 文件

- `vram_chunks.csv`：403 个 chunk 的逐 chunk `allocated / reserved / peak / card_used / empty_cache_ms`。
- `vram_200ms.csv`：2494 行 `nvidia-smi` 200 ms 采样。
- `timing.tsv`：`LiveSource` 写出的 402 行 chunk 计时。
- `summary.json`、`vram5m.log`：脚本汇总与原始标准输出日志。
