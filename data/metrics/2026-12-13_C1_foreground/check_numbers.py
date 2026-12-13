#!/usr/bin/env python3
"""把 RESULTS.md 里的数对着同目录的原始输出逐个核对。最后一行应是 MISSING: 0。

用法：python3 check_numbers.py
核这些：三遍 GPU 测试的输出逐字相同、各项的数在输出里；ctest 和 Python 测试；第二批（最终构建）十一遍的
退出码、离屏、标记行和表里的数；第三批（最终构建，机器空着）的七遍和后四遍；第四批（最新的构建，机器空着，
smoke_latest/）的十一遍和表里的数；截图上信标的位置（第二批和第四批）；第一批留下的会话 CSV；跑错了的六遍（窗口模式）。
"""
import csv
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
missing = []


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def need(what, ok):
    if not ok:
        missing.append(what)


def fmt(values):
    return "、".join(f"{v:.2f}" for v in values)


def main():
    results = read("RESULTS.md")

    # 1. 三遍 GPU 测试：去掉最后一行的退出码以后逐字相同，都是 19 项全过
    outs = []
    for name in ("moltenvk.txt", "kosmickrisp.txt", "moltenvk_validate.txt"):
        lines = read(name).splitlines()
        need(f"{name}：退出码 0", lines[-1].endswith("exit 0"))
        need(f"{name}：19 项全过", "[PASS] foreground: 19 checks" in lines)
        need(f"{name}：没有验证层的信息", not re.search(r"VUID|Validation", "\n".join(lines)))
        outs.append("\n".join(lines[:-1]))
    need("三遍 GPU 测试的输出逐字相同", outs[0] == outs[1] == outs[2])

    # 2. 各项的数：这些片段要原样出现在输出里；文档里的写法差几个字（顿号、“是”），按顺序整句匹配
    test = read("moltenvk.txt")
    fragments = [
        "不是背景色的像素 0 / 1544192",
        "信标盖住 17182 个像素，凸包是 17183 个，两边不一样的 1 个",
        "得到 (202, 0, 0)，要 202，要 0，要 0",
        "重叠处 (242, 0, 0)，远的露出来的那一条 (0, 0, 242)",
        "得到 (148, 9, 9)，要 148，要 9，要 9",
        "凸包 B 12274 个像素，前景 12274 个，前景对凸包 B 差 0",
        "露出凸包两像素以外的绿 24 个",
        "画到凸包外两像素以外的 0 个",
        "凸包里没画到的 0 个",
        "凸包 A 13684 个像素）里没画到的 13684 个",
        "黑边里的非黑像素 0 个，绘制矩形最上面一行的红像素 608 / 1200",
    ]
    for frag in fragments:
        need(f"GPU 测试的输出里有「{frag}」", frag in test)
    ordered = (
        r"不是背景色的像素 0 / 1544192",
        r"信标盖住 17182 个像素，凸包是? 17183 个，(两边不一样的|差) 1 个",
        r"得到 \(202, 0, 0\)，要 202、0、0",
        r"重叠处 \(242, 0, 0\)，远的露出来的那一条 \(0, 0, 242\)",
        r"得到 \(148, 9, 9\)，要 148、9、9",
        r"凸包 B 12274 个像素，前景 12274 个，差 0 个；露出凸包两像素以外的绿 24 个；"
        r"画到凸包外两像素以外的 0 个；凸包里没画到的 0 个。对照：按相机 A 的凸包有 13684 个像素，13684 个都没画到",
        r"黑边里的非黑像素 0 个；绘制矩形最上面一行的红像素 608 / 1200",
    )
    for pattern in ordered:
        need(f"RESULTS.md 里有「{pattern}」", re.search(pattern, results) is not None)

    # 3. ctest 和 Python 测试
    ctest = read("ctest.txt")
    need("ctest 10 个全过", "100% tests passed out of 10" in ctest)
    need("ctest 的第 10 个是 foreground", re.search(r"Test #10: foreground\s+\.+\s+Passed", ctest) is not None)
    need("Python 测试 62 条全过", "Ran 62 tests" in ctest and "python tests exit 0" in ctest)

    # 4. 第二批（最终构建）：退出码、离屏、标记行、表里的数
    def parse(text):
        beat = re.search(r"渲染：(\d+) 拍，([\d.]+) 秒，平均 ([\d.]+) 帧/秒；间隔 p50 [\d.]+ 毫秒，p95 ([\d.]+)", text)
        turn = re.search(r"转角 p50 [\d.]+ 度，p95 [\d.]+，最大 ([\d.]+)（(\d+) 个神经帧）", text)
        warp = re.search(r"^重投影：(\d+) 拍", text, re.M)
        return beat[3], float(beat[4]), turn[1], turn[2], warp[1]

    second = {  # 文件：(帧源, 信标, 验证层那一格)
        "mock_smoke.txt": ("测试卡", "3 个", "开（MoltenVK），0 条"),
        "mock_plain_validate.txt": ("测试卡", "不带", "开（MoltenVK），0 条"),
        "mock_plain_validate_kk.txt": ("测试卡", "不带", "开（KosmicKrisp），0 条"),
        "smoke/beacons_1.txt": ("测试卡", "3 个", "关"),
        "smoke/beacons_2.txt": ("测试卡", "3 个", "关"),
        "smoke/beacons_3.txt": ("测试卡", "3 个", "关"),
        "smoke/plain_1.txt": ("测试卡", "不带", "关"),
        "smoke/plain_2.txt": ("测试卡", "不带", "关"),
        "smoke/plain_3.txt": ("测试卡", "不带", "关"),
        "replay_lake.txt": ("`g1_lake` 回放，8 秒", "3 个", "开，0 条"),
        "replay_lake_turn.txt": ("同上，只跑 3.3 秒", "3 个", "关"),
    }
    moltenvk, p95s = [], []
    for name, (source, count, validation) in second.items():
        text = read(name)
        fps, p95, turn, frames, warp = parse(text)
        need(f"{name}：退出码 0", "renderer exit 0" in text)
        need(f"{name}：离屏", "离屏：" in text and "交换链：" not in text)
        need(f"{name}：末尾有节拍的标记行", f"节拍 {fps} 帧/秒：不是 60.0" in text)
        if validation.startswith("开"):
            need(f"{name}：验证层 0 条", not re.search(r"VUID|Validation", text))
        if "KosmicKrisp" in validation:
            need(f"{name}：跑在 KosmicKrisp 上", "这个运行时不支持时间戳查询" in text)
        else:
            moltenvk.append(float(fps))
        p95s.append(p95)
        unit = " 度" if name == "mock_smoke.txt" else ""
        head = f"10.00{unit}（" if name == "mock_smoke.txt" else f"{turn}（"
        cells = "个神经帧）" if name == "mock_smoke.txt" else "个）"      # 文档里第一行写全，后面缩写
        row = f"| `{name}` | {source} | {count} | {validation} | {head}{frames} {cells} | {warp} | {fps} |" \
            if name in ("mock_smoke.txt", "mock_plain_validate.txt", "mock_plain_validate_kk.txt") else ""
        if row:
            need(f"RESULTS.md 的表里有「{row}」", row in results)
    for prefix, count in (("beacons", "3 个"), ("plain", "不带")):
        runs = [parse(read(f"smoke/{prefix}_{i}.txt")) for i in (1, 2, 3)]
        row = (f"| `smoke/{prefix}_1` 到 `3` | 测试卡 | {count} | 关 | {runs[0][2]}（{'、'.join(r[3] for r in runs)} 个） | "
               f"{'、'.join(r[4] for r in runs)} | {'、'.join(r[0] for r in runs)} |")
        need(f"RESULTS.md 的表里有「{row}」", row in results)
        moltenvk += [float(r[0]) for r in runs]
    r = parse(read("replay_lake.txt"))
    need("RESULTS.md 的表里有 replay_lake 那一行",
         f"| `replay_lake.txt` | `g1_lake` 回放，8 秒 | 3 个 | 开，0 条 | {r[2]}（{r[3]} 个） | {r[4]} | {r[0]} |" in results)
    r = parse(read("replay_lake_turn.txt"))
    need("RESULTS.md 的表里有 replay_lake_turn 那一行",
         f"| `replay_lake_turn.txt` | 同上，只跑 3.3 秒 | 3 个 | 关 | {r[2]}（{r[3]} 个） | {r[4]} | {r[0]} |" in results)
    moltenvk.append(float(r[0]))
    lo, hi = min(moltenvk), max(moltenvk)
    need(f"RESULTS.md 里有 MoltenVK 上的帧率范围 {lo:.1f} 到 {hi:.1f}", f"节拍 {lo:.1f} 到 {hi:.1f} 帧/秒" in results)
    need("RESULTS.md 里有 KosmicKrisp 那一遍的帧率", f"KosmicKrisp 那一遍 {parse(read('mock_plain_validate_kk.txt'))[0]}" in results)
    need("间隔的 p95 都在 115 毫秒上下", all(114.0 <= p <= 117.0 for p in p95s))

    # 4b. 第三批（最终构建，机器空下来以后，smoke_idle/）：前七遍能读（没有标记行、60.0 帧/秒），后四遍有标记行
    def parseIdle(text):
        beat = re.search(r"渲染：(\d+) 拍，[\d.]+ 秒，平均 ([\d.]+) 帧/秒", text)
        under = re.search(r"欠载 (\d+)，欠载重复 (\d+)", text)
        turn = re.search(r"最大 ([\d.]+)（(\d+) 个神经帧）", text)
        warp = re.search(r"^重投影：(\d+) 拍", text, re.M)
        return beat[1], beat[2], under[1], under[2], turn[1], turn[2], warp[1]

    idle = "smoke_idle/"
    for prefix, count, unit, cells in (("beacons", "3 个", " 度", "个神经帧"), ("plain", "不带", "", "个")):
        runs = [read(f"{idle}smoke/{prefix}_{i}.txt") for i in (1, 2, 3)]
        parsed = [parseIdle(t) for t in runs]
        need(f"第三批 {prefix} 三遍：退出码 0、离屏、没有标记行", all("renderer exit 0" in t and "离屏：" in t and "不是 60.0" not in t for t in runs))
        need(f"第三批 {prefix} 三遍：都是 480 拍、60.0 帧/秒、欠载 1", all(p[0] == "480" and p[1] == "60.0" and p[2] == "1" for p in parsed))
        row = (f"| `{idle}smoke/{prefix}_1` 到 `3` | 测试卡 | {count} | 关 | 480，60.0 帧/秒 | "
               f"{'、'.join(p[2] for p in parsed)} | {parsed[0][4]}{unit}（{'、'.join(p[5] for p in parsed)} {cells}） | "
               f"{'、'.join(p[6] for p in parsed)} |")
        need(f"RESULTS.md 的表里有「{row}」", row in results)
    m = parseIdle(read(f"{idle}mock_smoke.txt"))
    need("第三批 mock_smoke：没有标记行、480 拍、60.0、验证层 0 条",
         "不是 60.0" not in read(f"{idle}mock_smoke.txt") and m[0] == "480" and m[1] == "60.0"
         and not re.search(r"VUID|Validation", read(f"{idle}mock_smoke.txt")))
    need("RESULTS.md 的表里有第三批 mock_smoke 那一行",
         f"| `{idle}mock_smoke.txt` | 测试卡 | 3 个 | 开（MoltenVK），0 条 | 480，60.0 | {m[2]} | {m[4]}（{m[5]} 个） | {m[6]} |" in results)
    late = ("mock_plain_validate.txt", "mock_plain_validate_kk.txt", "replay_lake.txt", "replay_lake_turn.txt")
    late_rates = []
    for name in late:
        text = read(f"{idle}{name}")
        need(f"第三批 {name}：有标记行", "不是 60.0" in text)
        if name.startswith("mock_plain"):
            need(f"第三批 {name}：验证层 0 条", not re.search(r"VUID|Validation", text))
        late_rates.append(float(parseIdle(text)[1]))
    lo, hi = min(late_rates), max(late_rates)
    need(f"RESULTS.md 里有第三批后四遍的帧率范围 {lo:.1f} 到 {hi:.1f}", f"节拍 {lo:.1f} 到 {hi:.1f}" in results)
    probe = read("idle_rerun.log")
    need("idle_rerun.log 里的两个 p95 写在 RESULTS.md 里", "20.08374989964068" in probe and "18.309999955818057" in probe
         and "19:10:39 是 20.08、19:11:07 是 18.31" in results)

    # 4c. 第四批（最新的构建，机器空着，smoke_latest/）：十一遍都离屏、退出码 0、没有标记行、60.0 帧/秒；
    # 表里的数、四份会话 CSV 里的构建号和 fps_mean、验证层、截图上信标的位置
    def parseLatest(text):
        beat = re.search(r"渲染：(\d+) 拍，[\d.]+ 秒，平均 ([\d.]+) 帧/秒", text)
        under = re.search(r"欠载 (\d+)，欠载重复 (\d+)", text)
        shown = re.search(r"上屏 (\d+) 神经帧", text)
        turn = re.search(r"最大 ([\d.]+)（(\d+) 个神经帧）", text)
        return beat[1], beat[2], under[1], under[2], shown[1], turn[1], turn[2]      # 拍、帧率、欠载、重复、上屏的神经帧、转角、转角的神经帧

    latest = "smoke_latest/"
    latest_names = [f"{latest}smoke/{p}_{i}.txt" for p in ("beacons", "plain") for i in (1, 2, 3)] + \
        [f"{latest}{n}" for n in ("mock_smoke.txt", "mock_plain_validate.txt", "mock_plain_validate_kk.txt",
                                  "replay_lake.txt", "replay_lake_turn.txt")]
    texts = {n: read(n) for n in latest_names}
    runs = {n: parseLatest(t) for n, t in texts.items()}
    need("第四批有十一遍", len(latest_names) == 11)
    need("第四批十一遍：退出码 0、离屏、没有标记行",
         all("renderer exit 0" in t and "离屏：" in t and "不是 60.0" not in t for t in texts.values()))
    need("第四批十一遍：都是 60.0 帧/秒", all(r[1] == "60.0" for r in runs.values()))
    need("RESULTS.md 里写了第四批是 11 遍", "**11 遍都是离屏、退出码 0、没有标记行，都是 60.0 帧/秒。**" in results)
    def session_of(name):
        # 会话 CSV 的目录按 run_smoke.sh 里 run 的名字：输出叫 mock_plain_validate*.txt 的两遍，目录没有 mock_ 前缀
        run = os.path.basename(name)[:-4]
        run = {"mock_plain_validate": "plain_validate", "mock_plain_validate_kk": "plain_validate_kk"}.get(run, run)
        with open(os.path.join(HERE, latest, run, "client_session.csv"), encoding="utf-8") as f:
            return list(csv.DictReader(f))[0]

    latest_fps = []
    for prefix, count in (("beacons", "3 个"), ("plain", "不带")):
        r = [runs[f"{latest}smoke/{prefix}_{i}.txt"] for i in (1, 2, 3)]
        need(f"第四批 {prefix} 三遍：480 拍、欠载 1、重复 16、转角 10.00",
             all(x[0] == "480" and x[2] == "1" and x[3] == "16" and x[5] == "10.00" for x in r))
        sessions = [session_of(f"{prefix}_{i}.txt") for i in (1, 2, 3)]
        latest_fps += [float(s["fps_mean"]) for s in sessions]
        need(f"第四批 {prefix} 三遍：会话 CSV 里的构建号是 4c077a7-dirty", all(s["client_build"] == "4c077a7-dirty" for s in sessions))
        row = (f"| `{latest}smoke/{prefix}_1` 到 `3` | 测试卡 | {count} | 关 | 480，60.0 帧/秒 | 1、1、1（各 16） | "
               f"{'、'.join(x[4] for x in r)} | 10.00（{'、'.join(x[6] for x in r)} 个） | "
               f"{'、'.join(s['fps_mean'] for s in sessions)} |")
        need(f"RESULTS.md 的表里有「{row}」", row in results)
    singles = (  # 文件：(帧源, 信标, 验证层, 表里“拍、帧率”后面还写不写“帧/秒”)
        ("mock_smoke.txt", "测试卡", "3 个", "开（MoltenVK），0 条"),
        ("mock_plain_validate.txt", "测试卡", "不带", "开（MoltenVK），0 条"),
        ("mock_plain_validate_kk.txt", "测试卡", "不带", "开（KosmicKrisp），0 条"),
        ("replay_lake.txt", "`g1_lake` 回放，8 秒", "3 个", "开，0 条"),
        ("replay_lake_turn.txt", "同上，只跑 3.3 秒", "3 个", "关"),
    )
    for name, source, count, validation in singles:
        path = f"{latest}{name}"
        beats, _, under, repeats, shown, turn, frames = runs[path]
        if validation.startswith("开"):
            need(f"第四批 {name}：验证层 0 条", not re.search(r"VUID|Validation", texts[path]))
        if "KosmicKrisp" in validation:
            need(f"第四批 {name}：跑在 KosmicKrisp 上", "这个运行时不支持时间戳查询，GPU 的时间量不了" in texts[path])
        session = session_of(name)
        latest_fps.append(float(session["fps_mean"]))
        need(f"第四批 {name}：会话 CSV 里的构建号是 4c077a7-dirty", session["client_build"] == "4c077a7-dirty")
        row = (f"| `{latest}{name}` | {source} | {count} | {validation} | {beats}，{runs[path][1]} | {under}、{repeats} | "
               f"{shown} | {turn}（{frames} 个） | {session['fps_mean']} |")
        need(f"RESULTS.md 的表里有「{row}」", row in results)
    need(f"RESULTS.md 里有第四批 fps_mean 的范围 {min(latest_fps):.2f} 到 {max(latest_fps):.2f}",
         f"十一遍的 `fps_mean` 在 {min(latest_fps):.2f} 到 {max(latest_fps):.2f} 之间" in results)
    need("RESULTS.md 里写了第四批的构建号 4c077a7-dirty", "`4c077a7-dirty`" in results)
    need("第四批回放的两遍欠载 0", all(runs[f"{latest}{n}"][2] == "0" for n in ("replay_lake.txt", "replay_lake_turn.txt")))
    need("第四批 8 秒的运行是 480 拍，3.3 秒的是 198 拍",
         all(runs[n][0] == "480" for n in latest_names if not n.endswith("replay_lake_turn.txt"))
         and runs[f"{latest}replay_lake_turn.txt"][0] == "198")
    shot = re.search(r"神经帧 (\d+)，c\d+ f\d+，重投影 ([\d.]+) 度", texts[f"{latest}replay_lake_turn.txt"])
    need("第四批 3.3 秒那一张截图停在神经帧 42，重投影 10.000000 度", shot is not None and shot[1] == "42" and shot[2] == "10.000000")
    need("这一张的帧号和角度写在 RESULTS.md 里", "神经帧 42，重投影 10.000000 度" in results)
    positions_latest = read(f"{latest}beacon_positions.txt")
    need("第四批截图上信标的位置：x 上最大的差 0.6 像素，对得上", "x 上最大的差 0.6 像素：对得上" in positions_latest)
    need("第四批的位置量了两张、四簇", len(re.findall(r"x 差 [\d.]+ 像素", positions_latest)) == 4)
    need("第四批的截图三张都在", all(os.path.isfile(os.path.join(HERE, latest, "images", n))
                                 for n in ("mock_smoke.png", "replay_lake.png", "replay_lake_turn.png")))

    # 5. 截图上信标的位置：beacon_positions.py 的输出对 RESULTS.md
    positions = read("beacon_positions.txt")
    turn = read("replay_lake_turn.txt")
    shot = re.search(r"神经帧 (\d+)，c\d+ f\d+，重投影 ([\d.]+) 度", turn)
    need("转向中间那张截图的帧号和角度在 RESULTS.md 里",
         shot is not None and f"停在神经帧 {shot[1]}" in results and f"重投影了 {shot[2]} 度" in results)
    found = re.findall(r"图里 x \d+ 到 \d+，中心 ([\d.]+).*?手算 x ([\d.]+).*?x 差 ([\d.]+) 像素", positions)
    need("beacon_positions.txt 里有四个信标", len(found) == 4)
    for centre, hand, _ in found:
        need(f"RESULTS.md 里有图上的 x = {centre} 和手算的 {hand}",
             f"x = {found[0][0]} 和 {found[1][0]}" in results and f"x = {found[2][0]} 和 {found[3][0]}" in results
             and f"手算 {found[0][1]} 和 {found[1][1]}" in results and f"手算 {found[2][1]} 和 {found[3][1]}" in results)
    worst = re.search(r"x 上最大的差 ([\d.]+) 像素：对得上", positions)
    need("最大的差在 1.5 像素以内，也写在 RESULTS.md 里",
         worst is not None and f"x 上最大的差 {worst[1]} 像素" in results)
    steady = re.search(r"转角 p50 [\d.]+ 度，p95 [\d.]+，最大 ([\d.]+)", read("replay_lake.txt"))
    need("稳态那张的偏航写在 RESULTS.md 里", f"玩家偏航 {steady[1]} 度" in results)

    # 6. 第一批：只有会话 CSV 留下
    first = {}
    for path in sorted(glob.glob(os.path.join(HERE, "prev_build", "*", "client_session.csv"))):
        with open(path, encoding="utf-8") as f:
            first[os.path.basename(os.path.dirname(path))] = list(csv.DictReader(f))[0]
    need("第一批有九个会话 CSV", sorted(first) == ["beacons_1", "beacons_2", "beacons_3", "mock_smoke", "plain_1", "plain_2",
                                                  "plain_3", "replay_lake", "replay_lake_turn"])
    fps = {k: float(v["fps_mean"]) for k, v in first.items()}
    under = {k: v["underruns"] for k, v in first.items()}
    beats = {k: v["presented_frames"] for k, v in first.items()}
    table = (
        f"| `mock_smoke` | 测试卡，带验证层 | 3 个 | {fps['mock_smoke']:.2f} | {under['mock_smoke']} |",
        f"| `beacons_1`、`2`、`3` | 测试卡 | 3 个 | {fmt([fps[f'beacons_{i}'] for i in (1, 2, 3)])} | "
        f"{under['beacons_1']}、{under['beacons_2']}、{under['beacons_3']} |",
        f"| `plain_1`、`2`、`3` | 测试卡 | 不带 | {fmt([fps[f'plain_{i}'] for i in (1, 2, 3)])} | "
        f"{under['plain_1']}、{under['plain_2']}、{under['plain_3']} |",
        f"| `replay_lake` | `g1_lake` 回放，按录制的节奏，带验证层 | 3 个 | {fps['replay_lake']:.2f} | {under['replay_lake']} |",
        f"| `replay_lake_turn` | 同上，只跑 3.3 秒 | 3 个 | {fps['replay_lake_turn']:.2f}（{beats['replay_lake_turn']} 拍） | "
        f"{under['replay_lake_turn']} |",
    )
    for row in table:
        need(f"RESULTS.md 的表里有「{row}」", row in results)
    need("第一批都是 60.0 帧/秒上下（59.9 到 60.1）", all(59.9 <= v <= 60.1 for v in fps.values()))
    need("8 秒的运行在会话 CSV 里是 360 拍", all(beats[k] == "360" for k in first if k != "replay_lake_turn"))
    need("测试卡的七遍欠载都是 1", all(under[k] == "1" for k in first if k != "replay_lake"))

    # 7. 跑错了的六遍：窗口模式，帧率 41.9 到 59.2，转角 0，退出码都是 0
    windowed = []
    for p in ("beacons", "plain"):
        for i in (1, 2, 3):
            text = read(f"smoke_windowed/{p}_{i}.txt")
            need(f"smoke_windowed/{p}_{i}：退出码 0", text.rstrip().endswith("exit 0"))
            need(f"smoke_windowed/{p}_{i}：开的是窗口", "交换链：" in text and "离屏：" not in text)
            windowed.append((re.search(r"平均 ([\d.]+) 帧/秒", text)[1], re.search(r"最大 ([\d.]+)（", text)[1]))
    need("窗口模式的六遍转角都是 0.00", all(t == "0.00" for _, t in windowed))
    rates = sorted(float(f) for f, _ in windowed)
    need("RESULTS.md 里有窗口模式的帧率范围", f"帧率是 {rates[0]:.1f} 到 {rates[-1]:.1f}" in results)

    for what in missing:
        print("MISSING:", what)
    print(f"checked, missing {len(missing)}")
    print("MISSING:", len(missing))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
