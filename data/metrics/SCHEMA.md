# 实测指标的格式

`data/metrics/` 里存的是实测数据，要进 git。报告里的每个性能数字都要能在这里找到出处，推算值要在报告里标明“估计”。

一次会话一个目录，名字是 `日期_会话名`，例如 `data/metrics/2026-12-07_G1/`。目录里放下面这几份 CSV（第 1 到 3 节的三份 A4 起就有，第 6、7 节的两份 B5 起有），外加当时的原始输出（命令、日志、`nvidia-smi` 的记录）。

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
| `warped` | 1 表示这一拍做了重投影。B4 起是真的：帧的位姿已知、没开 `--no-warp`、差角不小于 0.01 度 |
| `interpolated` | 1 表示这是插值出来的中间帧 |
| `t_gen_start_srv_ns`、`t_ready_srv_ns`、`t_send_srv_ns` | 云端时间戳，原始值，未换算 |
| `clock_offset_ns` | 当时采用的时钟偏移，云端时钟减 Mac 时钟 |
| `cam_yaw_deg`、`cam_pitch_deg` | 玩家此刻的相机朝向，客户端相机算的。yaw 绕世界的竖直轴，正值向右；pitch 正值向下。B2 起有 |
| `cam_x`、`cam_y`、`cam_z` | 玩家此刻的相机位置，在当前这一轮生成的基准里（一轮开始时是原点，y 向下）。单位是引擎的平移单位：全速走一个隐帧是 1，也就是每秒 4 |
| `frame_yaw_deg`、`frame_pitch_deg`、`frame_x`、`frame_y`、`frame_z` | 记在上屏的这一帧上的相机朝向和位置，在它所属那一轮的基准里，重投影按它算。它来自 ACK 回显的位姿：C15（12 月 14 日）起一个隐帧的 4 张视频帧各记一个，第 j 张在从上一个隐帧的位姿走到这一个的 (j+1)/4 处（`--no-pose-lerp` 时 4 张都用隐帧自己的位姿，C15 以前的文件也是这样）。渲染器不开 `--poses` 时云端不回显，留空 |
| `pose_delta_deg` | 上屏的这一帧的位姿到玩家此刻相机的转角，两者先放到同一套基准里再比。它就是重投影要盖住的角度。帧的位姿未知时留空 |
| `gpu_upload_ms`、`gpu_composite_ms`、`gpu_frame_ms` | 这一拍 GPU 的时间，来自命令缓冲里的时间戳（`renderer/src/render/GpuTimer.h`）。上传：神经帧从上传缓冲搬进纹理，只在这一拍换了神经帧时有。合成：重投影之后（这一拍不重投影就是上传之后）到这一拍结束，包括 HUD。帧：命令缓冲的第一个标记到最后一个标记，也就是 GPU 花在这一拍命令上的时间，不含等垂直同步和呈现，和 CPU 侧的帧间隔（约 16.7 毫秒）不是一回事。A9 起有 |
| `warp_applied_deg` | 这一拍重投影实际转了多少度。没重投影的拍上是 0 |
| `warp_clamped` | 1 表示要转的比上限（`--warp-max-deg`）多，只转了上限。没重投影的拍上是 0 |
| `gpu_warp_ms` | 重投影通道在 GPU 上的时间，只在重投影的拍上有；运行时不支持时间戳查询时留空。B4 起有 |
| `latent_yaw_deg`、`latent_pitch_deg` | 上屏的这一帧所属隐帧自己的朝向（ACK 回显的那一个，不插值）。帧的位姿未知时留空。C15 起有 |
| `frame_t` | 这一帧在它的隐帧里走到哪：第 j 张是 (j+1)/4，也就是 0.25、0.5、0.75、1；`--no-pose-lerp` 时都是 1。帧的位姿未知时留空。C15 起有 |

B2（12 月 9 日）多出 `cam_*` 到 `pose_delta_deg` 这 11 列。旧文件没有这几列，读的时候按列名取。相机每拍都算，所以 `cam_*` 总有；`frame_*` 和 `pose_delta_deg` 要渲染器开 `--poses`。一轮生成的第一个 chunk 的 ACK 比画面回到首帧早一秒多，这期间上屏的还是上一轮的帧，`pose_delta_deg` 已经把相机换算回那一轮的基准。

A9（12 月 9 日）再多出 3 列 `gpu_*`。只有 MoltenVK 支持时间戳查询，KosmicKrisp 上留空；结果比提交晚两拍才取到，会话的最后两拍之外都有。标记自己有代价，首尾两个让 GPU 每拍多花十几到四十微秒（测不准），比它还小的段不作数，见 `data/metrics/2026-12-09_A9_gpu_timestamps/RESULTS.md`。

B4（12 月 10 日）`warped` 从写死的 0 变成真的，末尾再多 3 列。重投影的拍上 `warp_applied_deg` 等于 `pose_delta_deg`，被钳制时等于上限；逐行的数见 `data/metrics/2026-12-10_B4_reproject/`。

C15（12 月 14 日）`frame_*` 从“隐帧自己的位姿”变成“记在这一张视频帧上的位姿”（一个隐帧的 4 张从上一个隐帧的朝向走到这一个，各记 (j+1)/4 处），末尾再多 `latent_*` 和 `frame_t` 三列。读 C15 以前的文件时，它的 `frame_*` 就是这里的 `latent_*`，`frame_t` 当作 1。数见 `data/metrics/2026-12-14_C15_frame_pose/RESULTS.md`。

C17（12 月 14 日）末尾再多 22 列，是飞行（`--fly`）的读数；不开 `--fly` 的会话里这 22 列留空。每行的列数从这时起恒等于表头（帧的位姿未知时 `latent_*`、`frame_t` 写成三个空字段，以前是整行少三个字段）。

| 列 | 说明 |
|---|---|
| `flight_t` | 从上一次起飞起的物理时间，秒。它是确定的（1 毫秒一步），**相机的速度和转向按它算**：`t_submit_ns` 是等完 fence 以后取的、位姿是这一拍开头的，机器被占着时两者错开，拿它算速度会失真。重新起飞时归零 |
| `drone_x_m`、`drone_y_m`、`drone_z_m` | 机体重心在飞行的世界系里的位置，米：x 前、y 左、z 上，原点是起飞时的追尾相机。起飞时机体在 (距离, 0, −高度)，默认 (2.2, 0, −0.6) |
| `drone_heading_deg` | 机头的航向，世界系里从 +x 起算、左转为正 |
| `drone_roll_deg`、`drone_pitch_deg`、`drone_tilt_deg` | 横滚（右压为正）、俯仰（机头下压为正）、合起来的倾角 |
| `drone_speed_mps`、`drone_vspeed_mps` | 水平的地速；竖直速度，向上为正 |
| `drone_alt_m`、`drone_on_ground` | 离地的高度（起飞时 1 米，地面在悬停高度下方 1 米）；是不是停在地面上 |
| `drone_throttle`、`drone_hover_throttle` | 上一步四个电机平均的推力比例；此刻悬停要的（跟着电池电压变） |
| `drone_volts`、`drone_battery` | 端电压（伏）；剩下的电量，0 到 1 |
| `wind_x_mps`、`wind_y_mps` | 世界系里此刻的风，米每秒。`--no-wind` 时是 0 |
| `cam_speed_u` | 追尾相机的速度，u 每秒，上限 4 |
| `cam_lag_m` | 追尾相机离它的目标点多远，米 |
| `cam_speed_clamps`、`cam_turn_clamps` | 上一次起飞以来相机的速度、转向被钳住的物理步数（重新起飞时归零）。转向是偏航和俯仰合起来超了 45°/秒 |
| `gpu_scene_ms` | 场景通道在 GPU 上的时间（背景和无人机画进 RGBA16F 的场景图，C18）：重投影以后（没重投影就是上传以后）到场景通道的末尾。只在有场景通道的拍上有（开着无人机 `--drone`，或者 `--post`，C20 起）；运行时不支持时间戳查询时留空。2026-12-14 起有（C18） |
| `light_env_lum` | 从画面解算的环境光（C19，`light/ImageLight`）：各向同性的那一项的亮度（已经除过 π）。开着无人机、没有 `--no-image-light` 时每拍都有（头一两拍解算还没完的留空），否则留空。记的是这一拍着色用的那一份（最近一次解算完的、时间上平滑过的），不是这一拍上屏的那一张的原始解算。2026-12-15 起有 |
| `light_env1_lum` | 环境光一阶项的大小：沿三个轴的斜率各自取了绝对值以后的亮度的和。斜率本身是 3×3 的（列是基准里的轴，行是颜色通道），不进 CSV。竖直的那一项来自地平线上下两半各自的平均辐亮度，左右、前后来自一阶的矩 |
| `light_sun_x`、`light_sun_y`、`light_sun_z` | 着色用的方向光在那一轮基准里的方向（已归一；x 右、y 下、z 前，和相机的坐标一样）：`--sun` 给的，没有就是默认的，不跟画面走；强度是 0 时三个都是 0 |
| `light_sun_lum` | 方向光的强度（辐照度；着色器里对它除 π，环境光不除，所以同一个数它只添环境光的三分之一），从画面来：至少是 π × 环境光的亮度 × 1.5 × 0.8，画面里有集中的亮斑（`light_conc` 到 0.35 以上）更强；`--sun` 给了强度就是给的 |
| `light_conc` | 最新一张神经帧里亮斑的集中度：一个点是 1，铺到约 18 度的均方半径是 0；没有亮斑是 0。只影响方向光的强度和颜色，不影响方向 |
| `light_ms` | 最近一次解算用了多少毫秒（工作线程上，`steady_clock`）。2026-12-15 起有这八列 |
| `gpu_bloom_ms` | 泛光在 GPU 上的时间（C20）：模糊通道的末尾（这一拍没有模糊通道就是场景通道的末尾）到最后一个升采样通道的末尾，7 个通道合在一起；合成（场景加泛光、色调映射、叠层）算在 `gpu_composite_ms` 里。只在开着后处理（`--drone` 默认开，`--no-post` 关，或者 `--post`）而且量到时间的拍上有，其余留空。2026-12-15 起有（C20 的前半） |
| `gpu_motion_ms` | 动态模糊的通道在 GPU 上的时间（C20 的后半）：场景通道的末尾到模糊通道的末尾，一个通道。只在开着动态模糊（后处理开着、没有 `--no-motion-blur`、`--shutter-deg` 不是 0）而且量到时间的拍上有；什么都没动的拍也走这个通道（整拍原样拷贝），所以也有数。2026-12-15 起有，是最后一列 |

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
| `key_to_neural_ms_p50`、`key_to_neural_ms_p95` | 按键到反映它的神经帧上屏（B5，2026-12-16 起有数，以前留空）。事件、回推的规则见第 6 节：从事件那条 CONTROL 的 `t_client` 到第一个采到它的 chunk 里第一帧上屏的 `t_submit`，预热以后的事件，最近秩法。一个事件都没有时留空 |
| `key_to_warp_ms_p50`、`key_to_warp_ms_p95` | 按键到第一个重投影帧上屏（B5，同上）。只对鼠标动了的事件（转向；重投影只做旋转）：从事件那条 CONTROL 的 `t_client` 到它以后 0.25 秒里第一个 `warped` 的拍的 `t_submit`，没有就不算。没有这样的事件时留空。两个数都从渲染器读到按键的那一拍算起，物理按下到被读到最多再晚一拍，显示器的延迟不在数里 |
| `rtt_ms_p50`、`rtt_ms_min`、`clock_offset_ns` | 网络往返和采用的时钟偏移 |
| `gen_ms_p50`、`encode_ms_p50`、`net_ms_p50`、`buffer_ms_p50`、`display_ms_p50` | 五段延迟的中位数 |
| `gpu_upload_ms_p50`、`gpu_composite_ms_p50`、`gpu_frame_ms_p50`、`gpu_frame_ms_p95`、`gpu_frame_ms_p99` | GPU 时间的分位数，只统计预热之后提交、而且取到了结果的拍。上传的中位数只在换了神经帧的那些拍上算 |
| `warped_frames` | 预热之后重投影的拍数。B4 起有 |
| `gpu_warp_ms_p50` | 重投影通道在 GPU 上的时间的中位数，只在重投影的拍上算。一拍都没重投影、或者运行时不支持时间戳查询时留空。B4 起有 |
| `client_machine`、`client_build` | 客户端机器和渲染器的版本。Mac 上是机型加 CPU，比如 `Mac17,3 (Apple M5)`；Linux 上是发行版加 CPU，比如 `Ubuntu 22.04.5 LTS (AMD Ryzen 9 7950X)` |
| `warp_max_deg` | 重投影一拍最多转的度数，起步时的值（`--warp-max-deg`，C16 起默认 10）。有窗口时按 `[` `]` 现场调的不记。2026-12-14 起有 |
| `intrinsics_from`、`fx`、`fy`、`cx`、`cy` | 重投影用的针孔内参，按流的像素（帧不是 832x464 时已经按引擎的规则缩放）。来源三选一：`来自 HELLO（场景自己的）`（桥接按引擎的规则从场景的 `intrinsics.npy` 换算，六个场景不一样，12 月 14 日起桥接都带）、`来自 --intrinsics`、`取自引擎的 lake 场景（桥接的 HELLO 没带）`（老版本的桥接）。2026-12-14 起有 |
| `fly` | 会话是不是在飞（`--fly`）。0 时后面 13 列留空。2026-12-14 起有（C17） |
| `flight_mode` | `angle` 或 `manual`，起步时的模式（窗口里按 M 切换的不记） |
| `meters_per_u`、`wind` | 场景的尺度（`--meters-per-u`）；有没有风（1 或 0） |
| `flight_top_speed_mps` | 按包线定的极速（空速，米每秒）：相机上限 4 u/s 的九成换算成米，扣掉风的最大模长 |
| `flight_max_speed_mps`、`flight_path_m` | 有画面的拍上机体的最大水平速度；走过的路（重新起飞的那一跳不算） |
| `flight_alt_min_m`、`flight_alt_max_m`、`flight_min_battery` | 离地高度的最小、最大值；电量的最低值 |
| `flight_max_cam_speed_u`、`flight_max_cam_lag_m` | 追尾相机的最大速度（u 每秒）和离目标点的最大距离 |
| `flight_speed_clamps`、`flight_turn_clamps` | 逐拍的钳制计数里的最大值，也就是最后一次起飞以来相机的速度、转向被钳住的物理步数 |
| `drone_model` | 无人机的模型文件名（`--drone` 给的路径的最后一段），不画时为空。2026-12-14 起有（C18） |
| `gpu_scene_ms_p50` | 场景通道在 GPU 上的时间的中位数，只在有场景通道的拍上算（开着无人机，或者 `--post`）。没有场景通道、或者运行时不支持时间戳查询时留空。2026-12-14 起有（C18） |
| `light_source` | 无人机的光照从哪来（C19）：`image`（从上屏的神经帧里解算）、`image+sun`（环境光解算，太阳是 `--sun` 手动给的）、`fixed`（`--no-image-light`，C18 的占位光）；不画无人机时为空。2026-12-15 起有 |
| `light_ms_p50` | 解算时间的中位数，只在预热以后、用解算的光的拍上算；其余留空。2026-12-15 起有 |
| `post` | 后处理开没开（C20）：1 是场景图上做泛光和色调映射（`--drone` 默认开，或者 `--post`；`--no-tonemap` 时只留泛光），0 是走 C18 的路。2026-12-15 起有 |
| `gpu_bloom_ms_p50` | 泛光在 GPU 上的时间的中位数，只在预热以后、开着后处理而且量到时间的拍上算；其余留空。2026-12-15 起有 |
| `motion_blur` | 动态模糊开没开（C20 的后半）：1 是场景通道之后按位移把场景图模糊到一张模糊图上（后处理开着、没有 `--no-motion-blur`、`--shutter-deg` 不是 0），0 是不做（泛光和合成直接读场景图）。2026-12-15 起有 |
| `gpu_motion_ms_p50` | 动态模糊的通道在 GPU 上的时间的中位数，只在预热以后、开着动态模糊而且量到时间的拍上算；其余留空。2026-12-15 起有 |
| `dissolve` | 溶解噪声（C21）的强度，0 到 1：无人机的片元按像素和上屏的神经帧做哈希丢弃，轮廓附近和细的部分留下来的少，机体内部实心（`--dissolve`，开着 `--drone` 时默认 0.5，0 是关）。不画无人机时是 0。2026-12-15 起有 |
| `stale_frames_dropped` | 重开以后丢掉的上一轮的剩帧数（B3b）：渲染器连上（或按 R）发出的 RESET 换来带 FIRST 的 ACK 时，chunk 号比它小的帧不看——解码线程里不再解码的加缓冲里清掉的。`--no-stale-drop` 关掉时是 0。2026-12-16 起有（当天晚些加了最后一列，见下行） |
| `specular_env` | 镜面环境光（C22）开着没有：开着无人机、从画面解算的光开着、没有 `--no-specular-env` 时是 1，否则 0。2026-12-16 起有，是最后一列 |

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

## 4. `beats.csv`：逐拍留图的索引

渲染器的 `--dump-beats 起:止:目录` 写在留图的目录里，每留一拍一行，按拍号排（`renderer/src/render/BeatDump.h`）。同目录的 `beat_NNNNNN.png` 是那一拍上屏的画面（含 HUD，如果开着），8 位 RGBA，窗口多大就多大。

| 列 | 说明 |
|---|---|
| `beat` | 拍号：从上屏第一个神经帧的那一拍数起，那一拍是 0。`client_frames.csv` 的第 N 行就是第 N 拍 |
| `t_submit_ns` | 这一拍的时刻，和 `client_frames.csv` 的 `t_submit_ns` 是同一个数，拿它把两份对上 |
| `chunk`、`idx` | 画面上是哪个神经帧 |
| `upload` | 1 表示这一拍换了神经帧 |
| `pose_delta_deg` | 上屏的这一帧的位姿到玩家此刻相机的转角，同 `client_frames.csv`；位姿未知时留空 |
| `warp_applied_deg` | 这一拍重投影转了多少度；没重投影是 0 |
| `file` | 图的文件名 |

留图的拍不量 GPU 的时间，`client_frames.csv` 里那几拍的 `gpu_*` 留空。G3 起用（`docs/sessions/G3-位姿与稳定.md` 第 6 步），分析的脚本是 `data/metrics/2026-12-13_G3/analyze_turn.py`。

## 5. 命名和约定

- 时间单位：纳秒的列以 `_ns` 结尾，毫秒的列以 `_ms` 结尾，秒的列以 `_s` 结尾。
- 来自云端的时间戳带 `_srv`，来自 Mac 的不带。
- 缺失值留空，不写 0。
- 分位数用最近秩法。

## 6. `client_controls.csv`：发出去的每一条 CONTROL（B5）

渲染器每个显示帧发一条 CONTROL，这里每条一行，按发送的顺序（`renderer/src/metrics/Metrics.h` 的 `ControlRow`）。2026-12-16 起有。退出时的那一条 BYE 不记。

| 列 | 说明 |
|---|---|
| `seq` | CONTROL 的序号。渲染器每个显示帧加 1（协议约定的是按键边沿计数，这里没有改，见 `PROTOCOL.md` 的 CONTROL） |
| `t_client_ns` | 这条 CONTROL 的 `t_client`：渲染器这一拍开头的钟，也就是它读到按键的时刻 |
| `keys`、`dx`、`dy` | 线上的按键位掩码和鼠标位移。飞行（`--fly`）时三个都是 0：键鼠是飞机的摇杆，不发给云端 |
| `buffer_depth`、`buffer_target`、`flags` | 线上的缓冲深度、目标深度和旗子（`PROTOCOL.md` 的 CONTROL） |
| `n_poses` | 带了几个位姿：`--poses` 时是 4，否则 0 |
| `applied_start_ns` | 这条 CONTROL 的窗口从哪儿起：上一个被引擎采用的 CONTROL 的 `t_client`（ACK 回显的）；还没有被采用过时留空，窗口从相机历史的最开头算 |
| `window_turn_deg` | 窗口的 4 个相对位姿各自的角度（度）的和 |
| `window_move_u` | 4 个相对位姿各自的平移的长度的和，u |
| `held_keys` | 玩家这一拍按着的键，位掩码同 `keys`。飞行时这里照记，`keys` 是 0 |
| `mouse_dx`、`mouse_dy` | 玩家这一拍的鼠标位移，像素。飞行时这里是原始的位移，`dx`、`dy` 是 0 |
| `stick_roll`、`stick_pitch`、`stick_yaw`、`stick_throttle` | 飞行时这一拍的四根杆（`flight::Sticks`）；步行时留空 |

**事件**（`key_to_*` 四列和 `analyze.py` 都按这个算）：输入从无到有的那一条 CONTROL：`held_keys` 不是 0，或者 `mouse_dx`、`mouse_dy` 不是 0；它前面至少 0.25 秒没有输入。步行时它就是按下按键或者开始动鼠标的那一拍；飞行时是开始推杆的那一拍（机体要过几拍才动，这段算在延迟里）。运行末了的事件它的帧还没上屏运行就结束了，不算。**12 月 16 日看过假桥接的数据以后改的**：起先是“相机从静止开始动的哪一条 CONTROL”，可是闭环的窗口从上一个被引擎采用的 CONTROL 起算，引擎确认以前每一条 CONTROL 都把同一段运动再发一遍，一次点按以后窗口要动一秒上下，相邻两次输入不到一秒就并成了一个事件（14 秒里本该 9 个只剩下 3 个）。

**回推**：第一个反映这个事件的 chunk 是第一条满足下面条件的 ACK（按收到的顺序）：带回显的（`applied_t_client_ns` 非空）看 `applied_t_client_ns ≥ t_client_ns`，也就是引擎采的是这条 CONTROL 或者它以后的一条；没有回显的（只发按键的老路）看 `onset_seq ≥ seq`。那一帧是 `client_frames.csv` 里按时间第一条 `t_submit_ns ≥ t_client_ns`、`t_gen_start_srv_ns > 那条 ACK 的 t_sample_srv_ns − 250 毫秒`（上一轮剩下的帧和上一个 chunk 的帧都在这以前生成；引擎先记生成的起点、隔几毫秒才采样，所以留 0.25 秒的余量）、`(chunk, idx) ≥ (那个 chunk, onset_idx；没有就是 0)` 的行；中间重开了一轮（出现了 chunk 号更小的帧）或者等了 10 秒还没有，这个事件不算。引擎的采样器只对按键记边沿，`onset_idx` 说的也是按键；位姿模式下画面是按位姿出的，所以另给“chunk 的第 0 帧”到第 `onset_idx` 帧之间的差留了数（`analyze.py` 的 `events.csv`）。

## 7. `client_acks.csv`：收到的每一条 ACK（B5）

每个 chunk 一条，按收到的顺序（`Metrics.h` 的 `AckRow`）。2026-12-16 起有。

| 列 | 说明 |
|---|---|
| `chunk` | |
| `rollout` | 这个 chunk 属于第几轮（从 0 数），渲染器按带 FIRST 旗子的 ACK 数出来的，和 `camera.rollout()` 同一个 |
| `onset_seq` | 这个 chunk 消费的按键所在那条 CONTROL 的序号；引擎没给时留空 |
| `onset_slot`、`onset_idx` | 按键落在第几个隐帧槽、它影响的 chunk 内第一帧；引擎没给时留空 |
| `flags` | bit 0：消费了一次重开；bit 1：一轮的第一个 chunk |
| `t_sample_srv_ns` | 引擎采样的时刻，云端的钟 |
| `slot_ms`、`forward`、`strafe`、`vertical`、`pitch`、`yaw`、`roll`、`time_scale` | 照 ACK |
| `applied_t_client_ns` | 回显：这个 chunk 用的位姿所在那条 CONTROL 的 `t_client`，Mac 的钟；只发按键的老路上留空 |
| `t_recv_ns` | 渲染器处理这条 ACK 的那一拍的钟（ACK 到达以后一拍以内） |
