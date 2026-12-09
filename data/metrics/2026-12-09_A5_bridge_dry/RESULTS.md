# 桥接 v0 在 Mac 上的接线检查：2026-12-09

目的是在花 pod 时间之前确认桥接 v0（`bridge/bridge.py`）和渲染器之间是通的。帧来自引擎自带的 CPU 假模型 `DryPipe`：每个 chunk 睡 1 秒，然后把 16 帧随机噪声一次交给主机。**这里的数只说明接线是通的，不是性能数字**：噪声帧的 JPEG 比真帧大四倍多，帧的到达节奏和真模型不同。

代码是提交 `d0f66e2` 时的版本。渲染器是 Release 构建，离屏 60 Hz，缓冲目标 750 毫秒。

## 跑了什么

| 目录 | 内容 |
|---|---|
| `bridge.log`、`bridge_out/` | 一次桥接进程，`--dry --keys script --seconds 60`。`bridge_out/` 是它自己写的 `bridge_chunks.jsonl`、`summary.json`、`timing.tsv` |
| `renderer_script.out`、`script/` | 桥接预热完成以后，渲染器离屏跑 8 秒（`--headless --duration-s 8`），脚本按键。`script/` 是渲染器的三份 CSV |
| `net_test.json` | 渲染器退出后给桥接发 SIGUSR1 切到客户端按键，再跑 C++ 的 `penelopeia_net_test`，按住 W 和 Shift 发 2.5 秒 |
| `validate/` | 另起一次桥接，渲染器开 `--validate` 离屏跑 6 秒 |

## 结果

| 检查 | 结果 | 出处 |
|---|---|---|
| 渲染器连上桥接，解帧 | 收到 106 帧，解出 106 帧，失败 0，退出码 0 | `renderer_script.out` |
| 引擎的 chunk 记录到了渲染器 | 7 行，其中两行是 13 帧的（每轮的第一个 chunk） | `script/engine_chunks.csv` |
| 五段延迟都有数，中位数 | 生成 1112、编码与排队 9.0、网络 0.45、缓冲 415、显示 0.02 毫秒 | `script/client_session.csv` |
| RTT 最小 | 0.15 毫秒（40 次） | 同上 |
| 桥接的 ACK 和按键对得上 | 脚本点按的五个 chunk，forward 是 0.20、0.20、0.20、0.13、0.37；切到客户端后是 1.00 | `bridge_out/bridge_chunks.jsonl` 的 `ack.forward`、`bridge.log` 的 `ACK` 行 |
| 客户端按键经 C++ 测试客户端到达引擎 | 29 帧、2 条 STATS、2 条 ACK、13 个 PONG，RTT 最小 0.18 毫秒 | `net_test.json` |
| 发送队列和引擎队列的丢弃 | 都是 0 | `bridge_out/summary.json`、`script/client_session.csv` |
| 开验证层 | stderr 没有任何输出，退出码 0 | `validate/renderer.err` |
| SIGTERM 收尾 | 桥接退出码 0，`error=None` | `bridge.log` 末行 |

## 读数

1. **欠载是假模型的节奏造成的。** 6 秒里欠载 5 次，每个 chunk 一次：假模型把 16 帧一次给出，然后静默 1.1 秒（`s_per_chunk_median` 1.107 秒），750 毫秒的缓冲是 12 帧，盖不住。真模型的第一个 4 帧在 chunk 中段就到，A4 的回放里 750 毫秒是 0 欠载。真模型下的数在 G2 取。
2. **噪声帧每帧 226.8 KB**（`kb_p50`），真帧在质量 75 下是 49.6 KB（`data/metrics/2026-12-09_jpeg_quality/`）。Mac 上编一帧噪声的中位数是 3.09 毫秒，真帧是 1.5 到 2.6 毫秒。
3. **“编码与排队”一段（9.0 毫秒）比纯编码（3.1 毫秒）大**，因为一组 4 帧共用同一个 `t_ready`，后三帧要排队等前一帧编完。G2 上这两者的差就是 pod 上编码排队的时间。
