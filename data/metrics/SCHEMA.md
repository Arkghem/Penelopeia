# 实测指标的格式

`data/metrics/` 里存的是实测数据，要进 git。报告里的每个性能数字都要能在这里找到出处，推算值要在报告里标明“估计”。

一次会话一个目录，名字是 `日期_会话名`，例如 `data/metrics/2026-12-07_G1/`。目录里放下面三份 CSV，外加当时的原始输出（命令、日志、`nvidia-smi` 的记录）。

## 1. `client_frames.csv`：客户端逐帧

渲染器每上屏一帧记一行。时间戳除特别说明外都是 Mac 的单调时钟纳秒数。

| 列 | 说明 |
|---|---|
| `frame_id` | `chunk × stride + idx` |
| `chunk`、`idx` | 来自 FRAME |
| `t_recv_ns` | Mac 收到这条 FRAME 的时刻 |
| `t_decoded_ns` | 解码完成 |
| `t_enqueue_ns` | 进入抖动缓冲 |
| `t_dequeue_ns` | 被渲染线程取走 |
| `t_submit_ns` | 提交这一帧的绘制 |
| `buffer_depth_enqueue`、`buffer_depth_dequeue` | 这两个时刻缓冲里的帧数 |
| `repeated` | 1 表示这是欠载后重复显示的上一帧 |
| `warped` | 1 表示这一帧做了重投影 |
| `interpolated` | 1 表示这是插值出来的中间帧 |
| `t_gen_start_srv_ns`、`t_ready_srv_ns`、`t_send_srv_ns` | 云端时间戳，原始值，未换算 |
| `clock_offset_ns` | 当时采用的时钟偏移，云端时钟减 Mac 时钟 |

## 2. `client_session.csv`：会话总结

一次会话一行。

| 列 | 说明 |
|---|---|
| `session`、`date` | 会话名和日期 |
| `source` | `engine` 或 `mock` |
| `duration_s` | 预热之后的播放时长 |
| `presented_frames`、`fps_mean` | |
| `frame_ms_p50`、`frame_ms_p95`、`frame_ms_p99` | 渲染循环的帧间隔分位数 |
| `playback_fps_p50` | 神经层的实际上屏帧率 |
| `underruns`、`repeats` | 欠载次数和重复帧数 |
| `dropped_chunks_srv` | 云端报告的累计丢弃数 |
| `dropped_frames_client` | 客户端因为过时而主动丢弃的帧数 |
| `buffer_depth_target`、`buffer_depth_mean` | |
| `key_to_neural_ms_p50`、`key_to_neural_ms_p95` | 按键到反映它的神经帧上屏 |
| `key_to_warp_ms_p50`、`key_to_warp_ms_p95` | 按键到第一个重投影帧上屏 |
| `rtt_ms_p50`、`rtt_ms_min`、`clock_offset_ns` | 网络往返和采用的时钟偏移 |
| `gen_ms_p50`、`encode_ms_p50`、`net_ms_p50`、`buffer_ms_p50`、`display_ms_p50` | 五段延迟的中位数 |
| `client_machine`、`client_build` | Mac 的型号和渲染器的版本 |

## 3. `engine_chunks.csv`：引擎逐 chunk

每个 chunk 一行。数据来自 STATS 消息或引擎的 `timing.tsv`。

| 列 | 说明 |
|---|---|
| `session`、`chunk` | |
| `frames` | 实际帧数 |
| `t_gen_start_ns`、`t_dit_end_ns`、`t_decode_end_ns` | 云端单调时钟 |
| `s_per_chunk` | 和上一个 chunk 的开始时刻之差 |
| `dit_s`、`decode_s` | 由上面三个时间戳相减得到 |
| `dropped_chunks`、`queue_chunks` | |
| `vram_used_mb`、`vram_total_mb` | |
| `preset`、`sink_size`、`local_attn_size`、`resolution` | 当时的引擎配置，消融实验靠这几列区分 |

## 4. 命名和约定

- 时间单位：纳秒的列以 `_ns` 结尾，毫秒的列以 `_ms` 结尾，秒的列以 `_s` 结尾。
- 来自云端的时间戳带 `_srv`，来自 Mac 的不带。
- 缺失值留空，不写 0。
- 分位数用最近秩法。
