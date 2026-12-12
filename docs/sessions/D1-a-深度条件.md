# D1-a：深度条件适配器的数据、定标和试超参（4 卡 pod）

日期：12 月 12 日（周六），04:46 起（pod 的时钟，UTC），试超参到 08:04，之后的 G2、阶段 A、G4、回访的录制到 13:00 前后。机器是日租的 4 卡 pod（4 张 RTX 5090，驱动 610.57.04，Python 3.12.16，PyTorch 2.8.0+cu128）。对应 `docs/深度条件训练方案.md` 的工作流第 2 到 5 步：G1 的冒烟、录数据、打标签、G0 的定标、试超参、G2、阶段 A、G4。

**这份清单是事后补的。** 计划里写的是“要进报告的测量先写清单再跑”；这次是在日租的 pod 上边调边量的（本人定了这台放手用、不用在乎时间），每一步的命令和结果当时记在 pod 的 `~/g1/<任务>.{cmd,start,done,log}` 里，这里照那些文件抄回来。数在各处的 `RESULTS.md` 里：G1 在 `data/metrics/2026-12-12_D1_g1_smoke/`，G0 在 `data/metrics/2026-12-12_D1_g0/`，试超参和 G2 在 `data/metrics/2026-12-12_D1_pilot/`，G4 在 `data/metrics/2026-12-12_D1_g4/`。

## 目标

1. 训练回路对真模型成立：录下来的 x0 就是引擎解码的，训练回路的前向就是引擎的前向，适配器零条件就是原模型（G1）。
2. 一个数据集：6 个场景、4 种路线、约 220 段 rollout，带 x0、位姿、每段的 y 和起始图。
3. 深度伪标签和它的单位：每段 rollout 一个米每 u，和这段的画面跟不跟位姿对得上的一个数（G0）。
4. 四组超参各训 1200 步，按留出片段上的跟随度（G2）挑一组。

## 前置

Mac 上（不碰 GPU）做过的，都在提交里：适配器模块和测试、定标的两条路（深度图对拍、光流）和测试、伪标签、数据集读取器、训练回路（CPU 上的小模型、gloo 的多进程）、评测脚本。`python3 -m unittest discover -s train` 89 条，`python3 -m unittest discover -s mock` 58 条。

pod 是全新的实例，引擎按 G1 清单第 3 步装（权重从魔搭取）；两个深度估计器用 `train/pseudo_depth.py` 的 `fetch` 从魔搭取到 `~/models/`。引擎的 venv 里补装了 OpenCV 和 scipy（定标用）。

## 步骤（照实际跑的）

任务的启动都是 `POD=root@<这台 pod> POD_PORT=<端口> bash bridge/pod_job.sh start <名字> '<命令>'`；`pod_job.sh` 把每个任务的命令、开始时间、退出码记在 pod 的 `~/g1/`。

### 1. G1 的冒烟（04:46 到 05:27，每次一张卡）

```bash
python bridge/record_chunks.py --out ~/d1/smoke/lake_forward --scene lake --route forward --seconds 30 --save-poses --save-latents --save-start
CUDA_VISIBLE_DEVICES=1 python train/check_x0.py --recording ~/d1/smoke/lake_forward --rollout 0 --out ~/d1/smoke/x0_check.json
CUDA_VISIBLE_DEVICES=1 python train/check_cache.py --chunks 12 --out ~/d1/smoke/cache_check.json
CUDA_VISIBLE_DEVICES=2 python train/train_adapter.py --data "~/d1/smoke/*" --depth random --out ~/d1/runs/smoke1 --steps 60 --log-every 10 --eval-every 30 --eval-samples 8 --save-every 0 --holdout-every 2 --cache-rollouts 2
CUDA_VISIBLE_DEVICES=3 python train/train_adapter.py --data "~/d1/smoke/*" --depth random --out ~/d1/runs/smoke2 --steps 40 --log-every 10 --eval-every 0 --save-every 0 --holdout-every 2 --cache-rollouts 2 --no-checkpoint
torchrun --nproc_per_node=4 --master_port=29511 train/train_adapter.py --data "~/d1/smoke/*" --depth random --out ~/d1/runs/smoke4 --steps 40 --log-every 10 --eval-every 20 --eval-samples 4 --save-every 0 --holdout-every 2 --cache-rollouts 2 --no-checkpoint
```

结果：G1 的前两件过了，速度和显存量了；单段过拟合没有做；四进程的那一次因为冒烟的录制只有 1 段训练 rollout，另外 3 个进程分不到数据，没有跑通（不是机制的问题，但真模型上的四进程到这份清单写完时还没有冒过）。见 `data/metrics/2026-12-12_D1_g1_smoke/RESULTS.md`。

### 2. 录数据集（05:30 到 05:57，四张卡各一个）

```bash
bash train/record_dataset.sh                         # 任务 d1record；重跑会跳过已经录好的
python train/rec_info.py --recording '~/d1/recordings/*'   # 每个录制有几段 rollout、多少 chunk
```

20 个录制、220 段 rollout、4736 个 chunk，没有丢 chunk、没有报错。清单在 `train/record_dataset.sh` 的 `RUNS` 里：湖、长城、小巷、城堡、龙各 3 到 5 个，巨石阵 2 个（整个场景留作“没见过的”）。

### 3. 打标签（06:09 起，四张卡）

```bash
bash train/label_dataset.sh                          # 任务 d1depth：两个估计器给每个录制各打一套
```

两套标签：`depth/`（相对深度）和 `depth_metric/`（公制户外，米）。两个估计器输出的尺寸不是 8 的倍数，先重采样到帧的尺寸再按 8×8 取平均（`train/pseudo_depth.py`，有一条测试）。

### 4. 定标（06:55 到 07:15，两张卡）

```bash
bash train/calibrate_dataset.sh                      # 任务 d1g0：20 个录制，四分之一分辨率，两套标签各一张卡
bash train/calibrate_turns.sh                        # 任务 d1g0b：扫视和原地转的 8 个录制在八分之一分辨率下重做
```

结果在 `data/metrics/2026-12-12_D1_g0/RESULTS.md`。汇总和自检在 Mac 上：

```bash
python train/g0_summary.py "data/metrics/2026-12-12_D1_g0/gauges/"*/ --out data/metrics/2026-12-12_D1_g0/summary.json --table data/metrics/2026-12-12_D1_g0/table.md
python train/g0_selfcheck.py --out data/metrics/2026-12-12_D1_g0/synthetic.json
```

湖的单查（CPU，读盘上的标签和帧）：

```bash
python train/g0_approach.py --recording '~/d1/recordings/lake_forward_s101' --rollout 1 --tag _metric --out ~/d1/approach/lake_forward_s101_r1_metric.json --mask-image ~/d1/approach/lake_r1_mask.png
python train/g0_patches.py --recording ~/d1/recordings/lake_forward_s101 --rollout 1 --pairs 0,8,16,24,32,40 --out ~/d1/approach/patches_lake_forward_s101.json
```

### 5. 试超参（07:18 起，四张卡各一组）

```bash
bash train/pilot.sh                                  # 任务 d1pilot；ONLY=4 只跑第 4 组
```

四组是学习率 1e-3、3e-4、3e-3、1e-3 乘上下文丢弃概率 0.6、0.6、0.6、0.9，各 1200 步，数据是长城的 33 段（`--depth gauge --depth-tag _metric --gate-score 0.6 --holdout-every 6`）。第一遍在第 401 步四个进程都爆了显存（见“现场决定”），07:28:31 重来，07:55:46 训完，四个都是退出码 0。

**结果**（`data/metrics/2026-12-12_D1_pilot/RESULTS.md`）：第 4 组最好，G2 过线。留出的长城上“墙”的跟随是 +0.422（没有滚动上下文）和 +0.521（上下文满），其余三组 +0.216 到 +0.422；没见过的巨石阵上四组都是 +0.50 到 +0.58；不破坏 0.95 到 1.00。起作用的是上下文丢弃的概率。控制强度 α 乘 2 起坏画面，按 1 用。

**G2 重做了三遍。** 脚本自带的 G2（07:55 到 08:04，任务 `d1pilot`）四个都崩了：汇总时上下文一栏混着整数和字符串，排序报错。修了以后重跑（`d1g2c`、`d1g2s`），才发现跟随度的定义错了：减掉的是“原模型对它自己标签的 ρ”，和前一项不是同一个目标，任何适配器最多 +0.15。改成对同一个目标（`rho_zero_on`），八份全部重做：

```bash
bash bridge/pod_job.sh start d1g2c 'cd ~/Penelopeia && bash train/g2_pilot.sh'                                     # 留出的长城，四组
bash bridge/pod_job.sh start d1g2s 'cd ~/Penelopeia && ONLY="4:1" SCENE=stonehenge GPUS=3 bash train/g2_pilot.sh'      # 巨石阵，第 4 组
bash bridge/pod_job.sh start d1alpha 'cd ~/Penelopeia && ONLY="4:2 4:4 1:2" GPUS=3 bash train/g2_pilot.sh'              # 控制强度
bash bridge/pod_job.sh start d1g2d 'cd ~/Penelopeia && ONLY="2:1 3:1" GPUS=3 bash train/g2_pilot.sh'                    # 留出的长城，第 2、3 组
bash bridge/pod_job.sh start d1g2e 'cd ~/Penelopeia && ONLY="1:1 2:1 3:1" SCENE=stonehenge GPUS=3 bash train/g2_pilot.sh'   # 巨石阵，第 1 到 3 组
```

从 08:33 到 09:30，都在 GPU 3 上（另外三张卡从 08:43 起在跑阶段 A）。每次任务的命令、起止时间、退出码和日志在 `2026-12-12_D1_pilot/jobs/`。

### 6. 四进程的数据并行冒烟（08:42，四张卡各 20 步）

```bash
bash bridge/pod_job.sh start d1ddp 'cd ~/Penelopeia && bash train/ddp_smoke.sh'
```

过了（`~/g1/d1ddp.log`）：四个进程的损失逐行相同（第 10 步 0.0712812，第 20 步 0.0672686），每个 0.52 到 0.55 样本每秒，四个进程采到的样本两两没有交集。这是 G1 里因为冒烟的数据不够没跑通的那一件。

### 7. 阶段 A（08:43 起，GPU 0 到 2）

```bash
bash bridge/pod_job.sh start d1stageA 'cd ~/Penelopeia && LR=1e-3 DROP=0.9 bash train/stage_a.sh'
```

三张卡数据并行，9600 步（28,800 个样本），每 800 步存一个适配器（`~/d1/runs/stageA/adapter_00xxxx.npz`），每进程 0.65 到 0.70 样本每秒、26.0 GB，约 3.5 小时。第四张卡留给 G2 和桥接。存档出来一个就在它上面做一次 G2（学习曲线）：

```bash
bash bridge/pod_job.sh start d1curve 'cd ~/Penelopeia && bash train/g2_stage_a.sh'
```

### 8. G4：适配器上了实时链路（09:30，GPU 3）

```bash
bash bridge/pod_job.sh start d1g4 'cd ~/Penelopeia && bash train/g4_bridge.sh'
```

桥接在真模型上（`fast` 档，整个 DiT 被编译）不带和带适配器各跑 150 秒，同一个场景、同一种子。带适配器时条件是一份录制的标签（`--depth-script`）。数在 `data/metrics/2026-12-12_D1_g4/`。

**两遍。** 第一遍（任务 `d1g4`，09:30 到 09:38）：每 chunk 的周期 0.9653 对 0.9698 秒，可是 DiT 那一段 0.4217 对 0.4532 秒，慢 7.5%，每个 rollout 都均匀地慢。查出来是钩子把条件留在主机上，适配器每次前向里拷一次上卡。改掉以后第二遍（任务 `d1g4b`，`OUT=$HOME/d1/g4b`，09:43 到 09:51）：0.9662 对 0.9680 秒，DiT 那一段 0.4221 对 0.4236 秒。门槛定在周期上（不超过 1.05 秒），过。

### 9. 回访的录制（09:52 起，GPU 3）

```bash
bash bridge/pod_job.sh start d1record3 'cd ~/Penelopeia && DEVICES=3 bash train/record_dataset.sh'        # 五个新的：巨石阵 回头 s123、走回去 s124、倒退回来 s126；长城 走回去 s125、倒退回来 s127
bash bridge/pod_job.sh start d1depth3 'cd ~/Penelopeia && DEVICES=3 bash train/label_dataset.sh'          # 标签
bash bridge/pod_job.sh start d1g0c 'cd ~/Penelopeia && METRIC_GPU=3 RELATIVE_GPU=3 PATTERN="*_s12[2-7]" bash train/calibrate_dataset.sh'   # 定标，只做新录的
```

第一遍（09:38）三个录制都是退出码 127：`record_dataset.sh` 里没有激活 venv，第一回录整个数据集时是在任务的命令行里激活的。补上以后重来（09:52 到 10:18）。

“走回去”也不行：相机离地 25 米，只看得见 47 u 以外的地面，转过来以后看的是起点后面的地，第一遍从来没见过。图能盖满的是“走过去、倒着退回来、朝向不变”（`return` 路线），所以又加了两个录制。可是它不是回访：朝向不变地退，画面一直在注意力的窗口里，第一次跑 G3（10:32）头几行里原模型自己回访的 ρ 就是 0.88 到 0.94。于是第三条路线：

```bash
bash bridge/pod_job.sh start d1record4 'cd ~/Penelopeia && DEVICES=3 bash train/record_dataset.sh'        # 巨石阵 看开再回头看 s128、长城 看开再回头看 s129（lookaway：走 8 秒、看开 90 度、停 3 秒、看回来）
bash bridge/pod_job.sh start d1depth4 'cd ~/Penelopeia && DEVICES=3 bash train/label_dataset.sh'
bash bridge/pod_job.sh start d1g0d 'cd ~/Penelopeia && METRIC_GPU=3 RELATIVE_GPU=3 PATTERN="*_s12[89]" bash train/calibrate_dataset.sh'
```

七个回访录制的定标（公制那套，任务 `d1g0c`、`d1g0d`；残差 0.6 以下进训练和评测）：

| 录制 | 过 0.6 的段 | 残差 | 米每 u（最小到最大，中位） |
|---|---|---|---|
| 巨石阵 看开再回头看 s128 | 11 / 11 | 0.18 到 0.37 | 0.54 到 0.82，0.73 |
| 巨石阵 站着回头 s123 | 11 / 11 | 0.30 到 0.38 | 0.55 到 0.83，0.72 |
| 巨石阵 倒着退回来 s126 | 11 / 11 | 0.24 到 0.53 | 0.47 到 1.39，0.96 |
| 巨石阵 走回去 s124 | 11 / 11 | 0.37 到 0.56 | 0.51 到 0.66，0.61 |
| 长城 看开再回头看 s129 | 11 / 11 | 0.19 到 0.40 | 0.46 到 1.24，0.88 |
| 长城 走回去 s125 | 10 / 11 | 0.29 到 0.70 | 0.21 到 0.96，0.82 |
| 长城 倒着退回来 s127 | 8 / 11 | 0.32 到 0.66 | 0.55 到 1.11，0.87 |

对照：巨石阵前进 0.58 上下、长城前进 0.92 上下。同一条路线在段与段之间尺度散得越开，说明这段画面越不像一个刚性世界；“看开再回头看”的两份都还紧凑（巨石阵 0.54 到 0.82），长城的三条都散（0.21 到 1.24）。每段 rollout 用自己的 a，所以散开不直接坏事，但地图上的点是按各自的 a 换算的。

看开再回头看这条路线在 CPU 上空跑过建图这一半（`g3_revisit.py` 的 `revisit_chunks`）：第 1 段以后第一遍在第 37 个隐帧结束（走完 8 秒），回访从第 70 个隐帧读起（看回来以后），图盖到回访画面的 6032 个格子里的 6032 个。第 0 段的路线是错位的（录制脚本的路线时钟和引擎这一轮的起点对不上），读不到回访，评测里会被拒掉。

## 要记的数和它们在哪

| 数 | 在哪 |
|---|---|
| x0 再解码和录下的帧的 PSNR；训练回路和引擎的相对差；零条件的差 | `2026-12-12_D1_g1_smoke/x0_check.json`、`cache_check.json` |
| 每个录制的 chunk 数、帧数、稳态时长、首帧、显存峰值 | `2026-12-12_D1_g0/record_summary.txt`、`rec_info.txt` |
| 每段 rollout 的米每 u、残差、对照、相机高度、转速比 | `2026-12-12_D1_g0/gauges/`，汇总在 `summary.json` |
| 尺子在合成画面上的误差和范围 | `2026-12-12_D1_g0/synthetic.json` |
| 单进程的速度和显存 | `2026-12-12_D1_g1_smoke/runs/`、`2026-12-12_D1_pilot/` |
| 四组超参的训练曲线、留出 loss、G2 的跟随度和不破坏 | `2026-12-12_D1_pilot/` |
| 适配器在实时链路上的每 chunk 秒数、DiT 一段的秒数、显存 | `2026-12-12_D1_g4/` |

## 现场决定

- **定标从深度图对拍换成光流。** 前一条路在真数据上读不出尺度（平缓的坡上落点投到哪里都算对）。`train/depth_units.py` 留作记录。
- **门槛 0.15 不再照它判，训练的门槛用 0.6。** 0.15 是为前一条路定的占位值，在光流这把尺子上低于它的底噪。0.6 把自洽的三组（长城前进、长城回头、巨石阵前进）和其余的分开，是为了取训练数据，不是一个定准了的物理量。
- **训练只用长城。** 巨石阵整个留作没见过的场景，试超参里量它，看适配器跟不跟着没训过的场景。
- **试超参第一遍全崩，修了两处重来。** 四个进程都在第 400 步的留出评测之后爆显存：评测用的留出 rollout 一直留在显存里，和训练缓存挤在一起，再叠加碎片。评测完放开它们并 `empty_cache`，启动时开 PyTorch 的可扩展段。第一遍的日志留在 `2026-12-12_D1_pilot/pilot_run1_oom.log`。

## 没做的

- 单段过拟合（G1 的第三件）。
- 让朝向自由的定标（看视频在前进时有没有自己带偏航）；小巷、城堡、龙的前进路线残差高是标签的还是画面的；扫视和原地转路线的另一把尺子。
