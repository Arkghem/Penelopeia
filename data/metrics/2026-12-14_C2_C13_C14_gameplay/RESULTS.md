# 底座修复与玩法完整化验证（C2、C13、C14、B3、闭环位姿与边缘淡出），2026-12-14

本目录记录 2026 年 12 月 14 日完成五项核心改动后的假桥接回放验证（帧源：`data/recordings/g1_lake`，录制节奏回放；客户端：Apple M5、macOS 26.6，构建号 `20173f1-dirty`，`-dirty` 仅来自 `protocol/PROTOCOL.md` 首行未动空白）。本机 GPU 耗时不作性能比较（按 `AGENTS.md` 规则，性能数留到 12 月 18 日 RTX 5090 目标机 G4 实测）。

正文与表中的实测数由同目录 `check_numbers.py` 对着 `win_run/`、`lost_run/`、`machine_state.txt` 与 `images/` 核对，最后一行应为 `MISSING: 0`。

## 机器状态

照 `machine_state.txt`：`35%; discharging; 0:56 remaining`，负载 `5.14 4.77 4.16`。

## 改动与自动化测试汇总

- **位姿闭环 + `blendPoses` 四元数 `slerp`**（`d255d87`）：`camera` 单测 1,199 项（含俯仰 45° 超限连转收敛与带 20° 滚转无 4 Hz 跳变）、`camera_cpp` 对引擎规划器 6 项全过。
- **重投影画外边缘梦雾淡出 + C14 右键 2× 望远镜**（`a6d3b1e`）：`warp` GPU 逐像素测试 45 项（内部 0 差，最右越界列均亮由硬拉伸 185.91 压至雾化 57.53，2× 缩放像素误差 ≤2）、`foreground` GPU 测试 26 项（2× 望远镜下信标与缩放背景逐像素对齐），MoltenVK（带验证层）与 KosmicKrisp 双运行时全过。
- **B3 节拍器自适应播放速率**（`b843569`、`c71d361`）：`pacer` 单测 443 项（含 0.982 s/chunk 成簇 60 s 零欠载零丢帧与 4 帧浅缓冲蓄水恢复）。
- **C13 贴地走 + 玩法状态 + 3D 落点归航柱**（`01815e3`）：`game` 单测 12,913 项（含望远镜 ±22° 内 32 u 显形、信号趋势箭头与定位脉冲年龄）。
- **C2 自定义 GLSL 后处理 + HUD 叠层打磨**（`c71d361`、`20173f1`）：`post` GPU 逐像素测试 12 项（定位扫描波、低时间呼吸暗角、望远镜圆形目镜与四层叠加，MoltenVK 验证层与 KosmicKrisp 上全图最大灰阶差 1，差 >1 的通道 0）。
- **全量套件**：`ctest` 15/15 全过；`python3 -m unittest discover -s mock` 72/72 全过。

## 假桥接回放端到端实测（1664×928 离屏）

| 运行 | 选项 | 结局 | 定位 | 用时 | 步距 | `fps_mean` | 欠载 | 客户端丢帧 | 平均缓冲深度 | `max\|cam_y\|` |
|---|---|---|---|---|---|---|---|---|---|---|
| `win_run` | `--game --seed 1 --autoplay --instruments-only --validate` | 赢 | 3/3 | 44.585 秒 | 146.26 u | 60.00 | 0 | 20 | 12.32 | 0.0000 u |
| `lost_run` | `--game --seed 1 --autoplay --time-limit 8 --instruments-only` | 输（超时） | 1/3 | 8.001 秒 | 24.33 u | 60.02 | 0 | 0 | 10.50 | 0.0000 u |

- `win_run` 在 Vulkan 验证层下输出 0 条 VUID / Validation 错误；20 帧客户端丢弃来自 `g1_lake` 录制中 rollout 1 首三块（0.66 / 0.77 / 0.84 s，峰值 24.4 fps）触发的过载保护，全程 0 欠载。
- 两遍 `cam_y` 始终精确为 `0.0000 u`（C13 贴地走）。

## 1:1 视觉核验截图（`images/`）

- `images/warp_clamp_10deg.jpg` vs `images/warp_fade_10deg.jpg`：右转 10.0° 峰值拍（无 HUD），硬拉伸条纹被平滑深色梦雾边缘取代，有效画面内部零变化。
- `images/scope_2x.jpg`：2× 望远镜开镜，圆形光学目镜暗角、青色准星刻度、`望远镜 2.0x` 标签与远距显形的琥珀信标。
- `images/gameplay_fix_pulse.jpg`：定位信标甲瞬间，青绿色径向扫描波扩散，信标转绿，轨迹图记录路径与甲。
- `images/gameplay_low_time.jpg`：倒计时剩 3 秒时的暗红呼吸暗角，中心视野清晰。
- `images/gameplay_lost.jpg`：超时居中红卡，右上轨迹图按原编号同时亮出已定位的绿点甲和未定位的琥珀空心圆乙、丙，与仪器面板零重叠。
- `images/gameplay_won.jpg`：交图成功居中绿卡，3D 青白落点归航光柱立于视野正中，轨迹图绘出完整着色路径与三座已定位信标。
