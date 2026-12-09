# B2 客户端相机和位姿链路：Mac 上的离屏检查，2026-12-09

目的是在不花 pod 时间的前提下确认位姿链路是通的：渲染器算出相机轨迹，CONTROL 带上 4 个相对位姿，桥接把它交给引擎，ACK 回显引擎实际用的位姿，渲染器记下每一帧生成时的相机位姿。真模型的验证排在 G3（12 月 15 日）。

**这里的数只说明链路是通的，不是性能数字。** 假桥接和 CPU 假模型的节奏都和真模型不同。脚本只点按 W，所以只有平移、没有转向：`pose_delta_deg` 在这些运行里都是 0。转向那条路由单元测试覆盖（`penelopeia_camera_test`，ctest `camera`）。

代码是提交 `072b60b` 加上 B2-4 的改动，也就是本目录所在的那次提交（CSV 里的 `client_build` 记的是 `072b60b-dirty`）。渲染器是 Release 构建，离屏 60 Hz，缓冲目标 750 毫秒，`--script-keys`。

## 跑了什么

| 目录 | 内容 |
|---|---|
| `mock_poses/` | 假桥接（JPEG，质量 75）。渲染器 `--poses --script-keys --duration-s 12`。`last.png` 是最后一帧，HUD 里有“相机”一节 |
| `mock_restart/` | 同上，30 秒。假桥接开 `--rollout-frames 361`，照引擎的节奏每约 22 秒重开一轮 |
| `mock_plain/` | 不开 `--poses`，12 秒。对照：G2 用的就是这条路 |
| `bridge_dry/` | 真桥接 `bridge.py --dry --keys client`，帧来自引擎的 CPU 假模型（每轮 3 个 chunk）。渲染器 `--poses --script-keys --duration-s 10`。`bridge_out/` 是桥接自己写的 `bridge_chunks.jsonl`、`summary.json`、`timing.tsv` |
| `validate/` | 开 Vulkan 验证层，`--poses --script-keys`，5 秒。`exit_code.txt` 是退出码 |
| `g2_rehearsal/` | G2 清单里 Mac 这边的步骤，重排一遍。桥接 `--dry --keys script`：渲染器离屏 8 秒（`script/`），发 SIGUSR1 切到客户端按键后跑 `penelopeia_net_test`（`net_test.json`），再开验证层跑 6 秒（`validate/`）。`bridge_out/` 是桥接自己的记录 |
| `tests.log` | 最终代码上的测试输出：ctest、相机的单元测试、和引擎规划器的对拍、Python 的 48 条 |

每个目录里的 `renderer.out`、`renderer.err` 是渲染器的标准输出和标准错误；`bridge.log` 是对端日志。

## 结果

| 检查 | 结果 | 出处 |
|---|---|---|
| 相机随点按前进 | 停住时 `cam_z` 是 0.799、1.595、2.395、3.196，每次点按前进 0.80。算出来的也是 0.80：步行每秒 2 个单位，点按 0.4 秒 | `mock_poses/client_frames.csv` |
| 帧的位姿跟上相机，不丢运动 | 这四个值帧的位姿都到达了，差小于 0.00001。帧没有跑到相机前面：`cam_z − frame_z` 最小 0.0005 | 同上 |
| 落后的量 | `cam_z − frame_z` 最大 0.801，正好是一次点按 | 同上 |
| 位姿未知的帧 | 只有 chunk 0 的 12 帧：它在渲染器连上、发出重开之前就开始生成了 | 同上 |
| 引擎自己重开一轮时重新对齐 | 23.16 秒相机归零（`cam_z` 从 7.98 到 0）。新一轮的首帧在 23.90 秒上屏，那时 `frame_z` 是 0。相隔 0.73 秒，这期间上屏的是上一轮的帧（`frame_z` 7.198） | `mock_restart/client_frames.csv` |
| 新一轮的第一个 chunk | 上屏 13 帧，和引擎的排法一样 | 同上 |
| 不开 `--poses` | 帧的位姿 6 列全空，`cam_*` 照常有；播放欠载 0 | `mock_plain/client_frames.csv`、`client_session.csv` |
| 真桥接把位姿交给引擎 | 10 个 chunk 里 8 个用了客户端的位姿（`ack.poses` 为真）。没用上的是 chunk 1（预热，没有发帧）和 chunk 2（在渲染器发出重开之前就开始生成了） | `bridge_dry/bridge_out/bridge_chunks.jsonl` |
| 一轮的第一个 chunk | chunk 3、6、9 是 13 帧，各是一轮的第一个 | 同上 |
| ACK 的六个轴来自位姿 | 用了位姿的 chunk，`ack.forward` 是 0.2 和 0.042，是那一段窗口里点按的平均 | 同上 |
| 桥接收尾 | `error` 是空，引擎丢弃 0，桥接丢弃 0，`s_per_chunk` 中位数 1.066 秒 | `bridge_dry/bridge_out/summary.json` |
| 渲染器 | 每次都打出完整的汇总，标准错误是空的。开验证层的一次退出码 0，标准错误 0 字节 | 各目录的 `renderer.out`、`renderer.err`，`validate/exit_code.txt` |
| G2 的 Mac 侧步骤不受影响 | 不开 `--poses` 对 CPU 假模型跑 8 秒：收到 106 帧，解出 106，失败 0。切到客户端按键后 `penelopeia_net_test` 按住 W 和 Shift，ACK 的 forward 是 +1.00。桥接 `error` 是空，丢弃 0 | `g2_rehearsal/script/renderer.out`、`g2_rehearsal/bridge.log`、`g2_rehearsal/bridge_out/summary.json` |
| 测试 | ctest 7 个全过；相机的单元测试 656 项；和引擎规划器的对拍 705 组输入，最大差 5.00e-10；Python 48 条全过 | `tests.log` |

## 读数

1. **窗口加回显的往返没有丢运动。** 每条 CONTROL 的 4 个位姿是从“上一个被消费的窗口末尾”到此刻的四等分，ACK 回显被消费的那条 CONTROL 的 `t_client`，下一个窗口从那里接上。相机每次停住，帧的位姿都停在同一个值上，差小于 0.00001（CSV 的数有 6 位有效数字）。
2. **`pose_delta_deg` 是 0，是因为这些运行里没有转向。** 它量的是上屏的这一帧的位姿到玩家相机的转角，平移不算。脚本只点按 W。真模型下转向时的分布要到 G3 才有。
3. **归零的时刻比画面回到首帧早。** 一轮的第一个 chunk 的 ACK 在它开始生成时就到了，画面要再过 0.73 秒才回到首帧（这次运行里缓冲不满，所以比 0.5 秒生成加 0.75 秒缓冲短）。这期间上屏的帧属于上一轮，比较时相机要先换回上一轮的基准（`ClientCamera::poseInBase`）。这些运行里只有平移，换不换算看不出来；换算本身由单元测试检查。
4. **CPU 假模型每轮 3 个 chunk**，所以每 3 秒重新对齐一次，一次点按的运动常常被重开截断。真模型一轮是 361 帧、23 个 chunk。
5. **对假模型欠载 8 次**，和 A5 的结论一样，是假模型把 16 帧一次给出的节奏造成的。
