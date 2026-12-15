# 云端与 Mac 之间的协议（草案 v0）

> 状态：草案，G3（12 月 15 日）之前都可以改。线上的版本号是 1。12 月 15 日（B1）CONTROL 的第 26 字节从保留的 0 改成 `buffer_target`，长度和布局不变，版本号不变。
> 权威实现是 `protocol/wire.py`，文档和它不一致时以代码为准，然后修文档。

## 1. 传输

- **一条 TCP 连接，全双工。** 帧从云端流向 Mac，控制信息反向。两个方向互不阻塞。
- **小端。** 云端是 x86_64，Mac 是 arm64，都是小端。
- **每条消息带 4 字节的长度前缀**（`u32`，不含自身）。单条消息上限 8 MiB，一张 832×464 的原始帧是 1.16 MB。
- **默认端口 9000。** 云端通过 SSH 隧道映射到 Mac 本地，见附录 B。
- **连接后的第一条消息是 HELLO**，由云端发出。

## 2. 通用约定

| 类型 | 字节 | 说明 |
|---|---|---|
| `u8` `u16` `u32` | 1 2 4 | 无符号整数 |
| `i64` | 8 | 有符号整数 |
| `f32` | 4 | IEEE 754 单精度 |
| 字符串 | 变长 | 先给 `u16` 的字节长度，再给 UTF-8 字节 |

- **没有对齐填充**，字段紧密排列，偏移量以下文为准。
- **时间戳**一律是发送方单调时钟的纳秒数（`i64`，Python 里是 `time.monotonic_ns()`）。两台机器的时钟偏移用 PING 和 PONG 估计，见第 5 节。
- **缺省值**：`u8` 用 `0xFF`，`u16` 用 `0xFFFF`，`u32` 用 `0xFFFFFFFF` 表示“没有”。
- 每条消息的 payload 以 4 字节的通用头开始：`version u8`、`type u8`、`reserved u16`。

## 3. 消息

### HELLO（`0x01`，云端到 Mac，连接后第一条）

固定 34 字节，随后是场景名、提示词，再后面（flags 的 bit 0 是 1 时）是内参。

| 偏移 | 字段 | 类型 | 说明 |
|---|---|---|---|
| 0 | `protocol_version` | `u16` | 目前是 1 |
| 2 | `width` | `u16` | 832 |
| 4 | `height` | `u16` | 464 |
| 6 | `fps` | `f32` | 名义帧率，16 |
| 10 | `frames_per_chunk` | `u16` | 每个 chunk 的帧数，16 |
| 12 | `codec` | `u8` | 0 是原始 RGB，1 是 JPEG |
| 13 | `flags` | `u8` | bit 0：末尾带着内参（12 月 14 日起桥接都带）；其余保留 |
| 14 | `t_send` | `i64` | 发送时的单调时钟 |
| 22 | `unix_ms` | `i64` | 发送时的 Unix 毫秒，用来和日志对齐 |
| 30 | `scene_len` | `u16` | |
| 32 | `prompt_len` | `u16` | |
| 34 | `scene` | 字符串 | |
| | `prompt` | 字符串 | |
| | `intrinsics` | `4 × f32` | `fx, fy, cx, cy`，按 `width × height` 的像素；只在 flags 的 bit 0 是 1 时有 |

**内参**（12 月 14 日加）。引擎的六个示例场景用的不是同一个相机：湖（`lake`）和长城（`wall`）在 832×464 上是 fx 415.530、fy 401.836（水平视场 90°），城堡（`castle`）、小巷（`alley`）、龙（`dragon`）是 fx 502.912、fy 486.338，巨石阵（`stonehenge`）是 fx 476.909、fy 461.192；`cx` 都是 415.778、`cy` 都是 231.785。桥接照引擎自己的换算给：场景的 `intrinsics.npy` 第一行（引擎只用第一行），原图 832×480，缩放到流的尺寸（`get_Ks_transformed`；桥接把这条公式抄在 `bridge.py` 的 `scene_intrinsics` 里，`bridge/check_intrinsics.py` 在引擎的 venv 里对六个场景核过，float32 逐位相同）。渲染器的重投影用这一组，`--intrinsics` 给了才盖掉它； flags 的 bit 0 是 0（12 月 14 日以前的桥接）时渲染器退回湖的那一组。假桥接带的也是湖的那一组。

### FRAME（`0x02`，云端到 Mac，每帧一条）

固定 42 字节，随后是图像数据。每帧自包含，丢一帧不影响其他帧。

| 偏移 | 字段 | 类型 | 说明 |
|---|---|---|---|
| 0 | `chunk` | `u32` | chunk 编号，跨多次生成连续递增 |
| 4 | `idx` | `u16` | 帧在 chunk 内的序号，从 0 开始 |
| 6 | `stride` | `u16` | 名义上的每 chunk 帧数，16。全局帧号等于 `chunk × stride + idx` |
| 8 | `width` | `u16` | |
| 10 | `height` | `u16` | |
| 12 | `codec` | `u8` | 0 是原始 RGB（每像素 3 字节，先行后列，左上角在前），1 是 JPEG |
| 13 | `flags` | `u8` | bit 0：chunk 的首帧 |
| 14 | `t_gen_start` | `i64` | 这个 chunk 开始生成的时刻，同一 chunk 的帧相同 |
| 22 | `t_ready` | `i64` | 这一帧到达主机内存的时刻 |
| 30 | `t_send` | `i64` | 这条消息发出的时刻 |
| 38 | `payload_len` | `u32` | |
| 42 | 数据 | | |

**注意 chunk 的长度不固定。** 一轮生成的第一个 chunk 是 13 帧（第一个隐帧只解出 1 帧），之后每个 chunk 是 16 帧。判断 chunk 边界用 `idx == 0` 或 `chunk` 变化，不要假设固定 16 帧。

### STATS（`0x03`，云端到 Mac，每个 chunk 结束时一条）

固定 60 字节。

| 偏移 | 字段 | 类型 | 说明 |
|---|---|---|---|
| 0 | `chunk` | `u32` | |
| 4 | `t_gen_start` | `i64` | |
| 12 | `t_dit_end` | `i64` | 去噪结束的时刻 |
| 20 | `t_decode_end` | `i64` | 最后一组帧解码完成的时刻 |
| 28 | `t_send` | `i64` | |
| 36 | `s_per_chunk` | `f32` | 本 chunk 与上一个 chunk 的开始时刻之差，第一个 chunk 是 NaN |
| 40 | `frames` | `u32` | 这个 chunk 实际发出的帧数 |
| 44 | `dropped_chunks` | `u32` | 累计丢弃的 chunk 数。桥接报的是引擎丢弃的（引擎按 4 帧一组计，折成 chunk）加上自己发送队列里丢的 |
| 48 | `queue_chunks` | `u32` | 队列里等待的整 chunk 数。假桥接是 0；桥接报的是自己发送队列里的 |
| 52 | `vram_used_mb` | `u32` | 整卡已用显存 |
| 56 | `vram_total_mb` | `u32` | |

### ACK（`0x04`，云端到 Mac，每个 chunk 开始时一条）

引擎在每个 chunk 开始时采样一次输入，采样后能说出“这次采样消费了哪个按键，这个按键落在 chunk 的第几帧”。这条消息把它原样转给 Mac，是精确测量按键到像素延迟的依据。固定 53 字节；这个 chunk 用了客户端 CONTROL 里的位姿时，后面再跟一段回显。

| 偏移 | 字段 | 类型 | 说明 |
|---|---|---|---|
| 0 | `chunk` | `u32` | |
| 4 | `onset_seq` | `u32` | 本 chunk 消费的按键对应的 `seq`，没有就是缺省值 |
| 8 | `flags` | `u8` | bit 0：消费了一次重开；bit 1：一轮生成的第一个 chunk |
| 9 | `onset_slot` | `u8` | 按键落在第几个隐帧槽 |
| 10 | `onset_slot_vis` | `u8` | 保留 |
| 11 | `onset_idx` | `u8` | 按键影响的 chunk 内第一帧的序号 |
| 12 | `onset_idx_vis` | `u8` | 保留 |
| 13 | `t_sample` | `i64` | 采样的时刻 |
| 21 | `slot_ms` | `f32` | 每个槽的时长，约 250 |
| 25 | `forward` `strafe` `vertical` `pitch` `yaw` `roll` | 6 个 `f32` | 实际施加的相机控制量，各在 −1 到 1 之间 |
| 49 | `time_scale` | `f32` | |
| 53 | `applied_t_client` | `i64` | 回显。这个 chunk 用的位姿所在那条 CONTROL 的 `t_client`，客户端时钟 |
| 61 | `n_poses` | `u8` | 4 |
| 62 | `poses` | 每个位姿 16 个 `f32` | 引擎实际用的相对位姿，4×4，先行后列，排法同 CONTROL |

后三项只有这个 chunk 用了客户端的位姿时才有。客户端只发按键时（渲染器不开 `--poses`）ACK 就是 53 字节，解出来 `applied_t_client` 是空、`poses` 是空列表。有没有回显按长度判断：固定部分后面还有字节就是。以后再给 ACK 加别的字段，加在回显后面。

**用法**：Mac 记下每次按下按键的 `seq` 和时刻。收到 ACK 且 `onset_seq` 等于它时，就知道这个按键体现在 `chunk` 的第 `onset_idx` 帧上。那一帧上屏的时刻减去按键的时刻，就是按键到神经帧的延迟。

带位姿时（12 月 16 日，B5 的做法）用的是回显：按序号找到按键那条 CONTROL 的 `t_client`，第一条 `applied_t_client` 不早于它的 ACK 就是第一个采到它的 chunk。引擎记边沿只看按键，鼠标不算；位姿模式下画面是按 CONTROL 里的位姿出的，转向也要能回推，所以按回显找。渲染器把自己发过的每一条 CONTROL（`client_controls.csv`）和收到的每一条 ACK（`client_acks.csv`）都记下来，规则在 `data/metrics/SCHEMA.md` 第 6 节。

**位姿的回显**：客户端发位姿时，每条 CONTROL 里的 4 个位姿是相机轨迹在一段窗口上的四等分（见 CONTROL）。引擎在 chunk 开头取的是最新一条 CONTROL，客户端事先不知道会是哪一条，所以 ACK 回显它的 `t_client`：客户端下一个窗口从这里开始，玩家的每一段运动恰好被引擎用一次，两边不会渐渐错开。回显的位姿是引擎实际拿来生成的，也就是“这个 chunk 的每一帧是按哪个相机位姿生成的”；一轮生成的第一个 chunk 里 4 个都是单位矩阵。重投影要拿它和玩家此刻的相机比。

### LOG（`0x05`，双向）

`level u8`、`len u16`，随后是 UTF-8 文本。只给人看。`level` 没有约定，桥接用 0 表示普通信息、1 表示提醒。

### CONTROL（`0x10`，Mac 到云端，每个显示帧一条或按键变化时一条）

固定 28 字节，带位姿时每个位姿再加 64 字节。

| 偏移 | 字段 | 类型 | 说明 |
|---|---|---|---|
| 0 | `seq` | `u32` | 按键边沿计数。从没有任何按键到有按键按下时加 1。渲染器是每个显示帧加 1，见下面的注 |
| 4 | `t_client` | `i64` | 发送时的单调时钟 |
| 12 | `keys` | `u16` | 按键位掩码，见下表 |
| 14 | `buffer_depth` | `u16` | 客户端抖动缓冲里当前排队的帧数，云端用它做背压 |
| 16 | `dx` | `f32` | 自上一条 CONTROL 以来的鼠标横向位移，像素 |
| 20 | `dy` | `f32` | 纵向位移 |
| 24 | `flags` | `u8` | bit 0 重开，bit 1 退出，bit 2 带位姿，bit 3 暂停 |
| 25 | `n_poses` | `u8` | 位姿个数，通常 4 |
| 26 | `buffer_target` | `u16` | 客户端抖动缓冲的目标深度（帧数）。12 月 15 日（B1）以前是保留的 0；老版本的客户端发 0 |
| 28 | 位姿 | 每个16 个 `f32` | 4×4 矩阵，先行后列 |

**背压（B1，12 月 15 日）。** 桥接在每个 chunk 开始以前看最近一条 CONTROL，规则只有一份（`protocol/backpressure.py`，真桥接和假桥接共用）：

- 带 `flags` 的 bit 3（暂停）：等，直到旗子落下。
- `buffer_depth` 比 `buffer_target` 加余量（默认 4 帧）还深：等，直到落回来。`buffer_target` 是 0（老版本的客户端）时只管暂停、不管深度。
- 最近 2 秒没有收到 CONTROL（没有客户端连着，或者客户端停了）：不挡，照 v0 一样往前生成。
- 在途的那一个 chunk 挡不住：它的帧照常发出，所以暂停里客户端的缓冲会多 4 到 8 帧。客户端的节拍器暂停时停表，解除后从停下的那一帧接着放，缓冲里已有的帧不算积压。

按键位掩码。键名是浏览器和引擎共用的 `KeyboardEvent.code` 名称：

| bit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 键 | W | A | S | D | Q | E | 上 | 下 | 左 | 右 | Shift |

两个 Shift 共用 bit 10。译回键名时这一位给出 `ShiftLeft` 和 `ShiftRight` 两个名字，消费方取它们的或（`wire.bits_to_keys`）。

**`seq` 的两种给法。** 按约定是按键边沿计数。渲染器每个显示帧加 1，没有改成边沿计数，也不用改（12 月 16 日，B5 定）：引擎的采样器在每条 CONTROL 到达时看按键有没有从无到有，记下的是**那一条 CONTROL 的 `seq`**，所以序号越细越准，渲染器只要把自己发过的每一条 CONTROL 都记下来，按序号就能查到按键是在哪一拍被读到的。两种给法桥接和引擎都只是原样记进 ACK 的 `onset_seq`。

**位姿的约定**（和引擎的 `pipe.pose_provider` 一致）：
- 相对位姿，相对上一个隐帧，不是绝对的外参。
- OpenCV 约定，z 向前，y 向下。
- 一轮生成的第一个 chunk 里，第一个位姿必须是单位矩阵。
- 平移量的模长：步行约 0.5，全速约 1.0。旋转每个槽最多 11.25 度，也就是每秒 45 度。

**位姿从哪来**：渲染器开着 `--poses` 时才发。云端在 chunk 开头取最新一条带位姿的 CONTROL；个数不是 4 就不用它，这个 chunk 按按键处理，打一行日志。

- 每条 CONTROL 里的 4 个位姿是客户端相机从“上一次被消费的窗口的末尾”（最近一条 ACK 的 `applied_t_client`）到发这条消息时的轨迹，按时间四等分，每一段首尾两点之间的相对位姿。不是把此刻的速度保持 4 个隐帧，那样一次短促的转向会被放大成一整秒。
- 带重开标志（bit 0）的那条 CONTROL 带 4 个单位矩阵，客户端同时也把自己的相机归零。
- 重开以后一轮生成的第一个 chunk，云端把 4 个位姿都换成单位矩阵（引擎只强制第一个），ACK 带 bit 1。客户端看到这个标志也把相机归零。两边从同一个位置重新开始。

### PING 和 PONG（`0x20` 和 `0x21`，双向）

- PING：`t_send i64`、`id u32`，共 12 字节。
- PONG：`t_echo i64`（原样带回的 `t_send`）、`t_recv i64`（收到 PING 时的本地时钟）、`id u32`，共 20 字节。

## 4. 节奏

| 消息 | 频率 |
|---|---|
| FRAME | 每秒 16 条，每 4 条一组到达 |
| STATS、ACK | 每个 chunk 各一条，约每秒一次 |
| CONTROL | 每个显示帧一条，60 Hz |
| PING | 每秒 5 次，由 Mac 发起 |

**暂停（B1，12 月 15 日）停的是两边。** 客户端按空格：CONTROL 带上 bit 3，节拍器停表；桥接让引擎在下一个 chunk 以前停下，最多在途的那一个 chunk 还会到。解除以后引擎接着出帧，客户端从停下的那一帧接着放，缓冲里已有的帧（最多“目标加 4 加一个 chunk”）不算积压。客户端停着但没有 CONTROL 持续到达（2 秒）时桥接不挡：它分不出客户端是停了还是没了。

## 5. 时钟与延迟拆解

两台机器的单调时钟起点不同。Mac 定时发 PING，云端回 PONG，Mac 对每个样本计算：

- 往返时间 `rtt = t_now − t_send`
- 偏移 `offset = t_recv − (t_send + rtt / 2)`，含义是“云端时钟减 Mac 时钟”

取往返时间最小的那个样本的偏移。把云端的时间戳减去 `offset`（或把 Mac 的时间戳加上 `offset`），就落在同一条时间轴上。延迟按五段拆开：

| 段 | 算法 |
|---|---|
| 生成 | `t_ready − t_gen_start` |
| 编码与排队 | `t_send − t_ready` |
| 网络 | `t_recv − (t_send − offset)`，其中 `t_recv` 是 Mac 收到这条消息的时刻 |
| 缓冲 | `t_dequeue − t_recv`，即帧在抖动缓冲里等待的时间 |
| 显示 | `t_present − t_dequeue` |

## 6. 兼容性规则

- 收到不认识的消息类型就跳过，不报错。
- 已知消息里多出来的尾部字节忽略，新字段只能加在末尾。
- 版本号不认识时断开连接，由 HELLO 之前的通用头判断。

## 附录 A：录制数据的格式

一次录制是一个目录，默认放在 `data/recordings/<名字>/`。它不进 git。

```
<名字>/
  session.json     一次会话一个文件
  chunks.jsonl     每个 chunk 一行
  timing.tsv       引擎自己的计时日志，原样保存
  frames/
    chunk_000000_f00.jpg
    chunk_000000_f01.jpg
    ...
```

`session.json`：

```json
{
  "protocol_version": 1,
  "width": 832, "height": 464, "fps": 16, "frames_per_chunk": 16,
  "codec": "jpeg",
  "scene": "lake", "prompt": "...",
  "source": "engine",
  "gpu": "NVIDIA GeForce RTX 5090",
  "preset": "fast", "local_attn_size": 18, "sink_size": 6,
  "warm_chunks": 6
}
```

`chunks.jsonl` 的每一行：

| 字段 | 说明 |
|---|---|
| `chunk` | chunk 编号 |
| `rollout` | 第几轮生成 |
| `frames` | 实际帧数 |
| `warm` | 是否在预热期内。预热期的 chunk 含编译停顿，回放时默认跳过 |
| `t_gen_start_ns`、`t_dit_end_ns`、`t_decode_end_ns` | 云端单调时钟 |
| `t_ready_ns` | 数组，每帧到达主机内存的时刻 |
| `t_write_ns` | 数组，每帧写盘完成的时刻 |
| `s_per_chunk` | 和 STATS 里的含义相同 |
| `dropped_chunks` | 累计丢弃数 |
| `vram_used_mb`、`vram_alloc_peak_mb`、`vram_total_mb` | 显存 |

深度适配器（D1）的训练集用 `bridge/record_chunks.py` 的三个开关多存几样。不开开关时目录和上面完全一样。

```
<名字>/
  poses.jsonl           --save-poses：每个 chunk 一行
  intrinsics.npy        --save-poses：场景的内参，[N, 4]，每行 fx fy cx cy（832x480 上的像素）
  latents/
    chunk_000000.npy    --save-latents：float16 [16, 4, 58, 104]
  anchor/
    rollout_0000.npy    --save-latents：float16 [20, 4, 58, 104]
    y_rollout_0000.npy  --save-latents：float16 [20, 这轮的隐帧数, 58, 104]
  start.png             --save-start：每轮生成起始的那一帧
```

`poses.jsonl` 的每一行是 `{"chunk": 编号, "rollout": 轮数, "poses": [[16 个数] × 4]}`：这个 chunk 交给模型的 4 个相对位姿，按行展开，排法同 CONTROL。一轮生成的第一个 chunk 是 4 个单位矩阵。

`latents/chunk_NNNNNN.npy` 是这个 chunk 的 x0：最后一步去噪的 `x0 = x_t − σ·v`，就是引擎拿去解码、又用 t=0 写进 KV 缓存的那一份。值是 bf16 的，float16 能精确表示。每个隐帧对应 4 帧；第一个 chunk 是 13 帧，之后每个 16 帧，隐帧都是 4 个。

`anchor/rollout_NNNN.npy` 是这一轮第一个 chunk 的 y：4 个通道的 msk 加起始图的 VAE 潜码。

`anchor/y_rollout_NNNN.npy` 是这一轮每个 chunk 的 y，按隐帧顺序排成一列，第 c 个 chunk 取第 4c 到 4c+3 个隐帧。**第一个 chunk 以后的 y 不是零**（12 月 12 日在真模型上量过）：管线把 msk 和“起始图后面跟全黑帧”的 VAE 编码拼在一起、按 chunk 切开，msk 在后面全是零，但黑帧的隐码和起始图的隐码一样大，头几个 chunk 之间还略有差别。训练要用引擎当时看到的这一份；12 月 12 日以前录的没有这个文件，不能拿来训练。

`session.json` 里多出 `route`（脚本路线：`w` 是引擎的脚本按键，另有 `forward`、`turn`、`sweep`、`lookback`、`none`）和 `latents`（隐码的格式）；存了起始图时多出 `start_image`；`chunks.jsonl` 不变。收尾时 `session.json` 多一个 `missing_extras`：关掉时位姿或隐码还没到的 chunk 数，不是 0 就说明数据对不上，脚本以 1 退出。

假桥接用 `--replay <目录>` 回放。`--replay-timing recorded` 复现录制时的节奏，`uniform` 按固定帧率回放。

## 附录 B：云端怎么接进来

pod 不需要对公网开端口。在 Mac 上把 pod 的 9000 端口映射到本地：

```bash
ssh -N -L 9000:127.0.0.1:9000 -p <pod 的 ssh 端口> root@<pod 的地址>
```

渲染器和假桥接都连 `127.0.0.1:9000`，切换云端和假桥接不需要改代码。SSH 隧道的加密开销可以忽略，16 fps 的 JPEG 大约每秒 1 MB。
