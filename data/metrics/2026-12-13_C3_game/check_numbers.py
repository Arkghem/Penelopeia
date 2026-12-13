#!/usr/bin/env python3
"""把 RESULTS.md 里的数对着同目录的原始输出逐个核对。最后一行应是 MISSING: 0。

用法：python3 check_numbers.py            核对
      python3 check_numbers.py --table    从原始输出生成结果表和正文里引用的句子，写 RESULTS.md 时照它抄

核这些：每一遍脚本运行的退出码、帧源、结局、局数、种子、定位了几个、计时、走过的路、帧率、欠载和欠载重复的段；
种子 1 那一局里三次定位的时刻和那一刻离信标的距离；上屏的帧到玩家相机的转角；两个运行时上的验证层；全量测试；
节拍器诊断（pacer_depth.txt）里引用的句子；全量测试的两遍（tests.txt 里 camera_cpp 是跳过的，tests_4c077a7.txt 里是真的）；截图都在；构建号对得上（每个 client_session.csv 里的 client_build 和
renderer_build.txt 相同）。
"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# 名字，帧源，这一遍做什么
RUNS = [
    ("win_lake", "`g1_lake` 回放", "脚本的通关"),
    ("lost_lake", "`g1_lake` 回放", "脚本玩，限时调到 12 秒"),
    ("still_lake", "`g1_lake` 回放", "不用脚本，站着不动，限时调到 6 秒"),
    ("near_lake", "`g1_lake` 回放", "脚本玩，3.6 秒就退：走近第一个信标"),
    ("fixed_lake", "`g1_lake` 回放", "脚本玩，6.9 秒就退：第一个信标定位以后"),
    ("validate_lake", "`g1_lake` 回放", "脚本玩 20 秒，带验证层（MoltenVK）"),
    ("reset_card", "测试卡", "脚本玩，第 8 秒替按 R"),
    ("restart_card", "测试卡", "脚本玩，假桥接每 361 帧重开一轮"),
    ("validate_kk", "`g1_lake` 回放", "脚本玩 20 秒，带验证层（KosmicKrisp）"),
]
IMAGES = ["near_lake.jpg", "fixed_lake.jpg", "win_lake.jpg", "lost_lake.jpg", "still_lake.jpg"]
missing = []


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def need(what, ok):
    if not ok:
        missing.append(what)


def one(pattern, text, what):
    m = re.search(pattern, text, re.M)
    if not m:
        raise SystemExit(f"{what}：在原始输出里找不到 {pattern!r}")
    return m


def facts(name):
    out = read(f"{name}.txt")
    f = {"name": name, "lines": out.splitlines()}
    m = one(r"^游戏：最后的一局(.+?)（种子 (\d+)，(\d+) 个信标里定位了 (\d) 个），计时 ([\d.]+) 秒，走了 ([\d.]+) u，"
            r"轨迹 (\d+) 个点；这次运行一共开了 (\d+) 局$", out, name)
    (f["outcome"], f["seed"], f["beacons"], f["fixed"], f["elapsed"], f["walked"], f["trail"],
     f["rounds"]) = m.groups()
    f["outcome"] = f["outcome"].replace("赢，提交成功", "赢").replace("输，时间到了", "输（时间到了）")
    f["seeds"] = re.findall(r"^游戏：第 \d+ 局开始，种子 (\d+)", out, re.M)
    f["exit"] = f["lines"][-1].endswith("renderer exit 0") or any(l.endswith("renderer exit 0") for l in f["lines"])
    f["busy"] = [l for l in f["lines"] if l.startswith("节拍 ")]
    m = one(r"^相机：上屏的帧到玩家相机的转角 p50 ([\d.]+) 度，p95 ([\d.]+)，最大 ([\d.]+)（(\d+) 个神经帧）$", out, name)
    f["delta"] = m.groups()
    f["validation"] = len(re.findall(r"VUID|Validation", out))
    with open(os.path.join(HERE, name, "client_session.csv"), newline="") as h:
        f["session"] = list(csv.DictReader(h))[0]
    with open(os.path.join(HERE, name, "game_session.csv"), newline="") as h:
        f["game"] = list(csv.DictReader(h))
    # 每一局：开局的行，和定位的那几行
    f["games"] = []
    prev_fixed = 0
    for r in f["game"]:
        if float(r["elapsed_s"]) == 0.0:
            f["games"].append({"start": r, "fixes": []})
            prev_fixed = 0
        if int(r["fixed"]) != prev_fixed:
            f["games"][-1]["fixes"].append(r)
            prev_fixed = int(r["fixed"])
    segs = read(f"{name}/underruns.txt").splitlines()[1:]
    f["underrun_segments"] = [tuple(float(x) for x in s.split()) for s in segs if s.strip()]
    return f


def f1(x):
    return f"{float(x):.1f}"


def row(f):
    """结果表的一行。--table 照它打印，核对时要求它原样出现在 RESULTS.md 里。"""
    _, source, what = [r for r in RUNS if r[0] == f["name"]][0]
    seed = f["seed"] if len(f["seeds"]) <= 1 else "每局不同"
    return (f"| `{f['name']}` | {source} | {what} | {f['outcome']} | {f['rounds']} | {seed} | "
            f"{f['fixed']}/{f['beacons']} | {f['elapsed']} 秒 | {f['walked']} u | {f['session']['fps_mean']} | "
            f"{f['session']['underruns']} |")


def sentences(all_facts):
    """正文里引用的句子，都是从原始输出生成的。"""
    out = []
    win = all_facts["win_lake"]
    g = win["games"][0]
    times = "、".join(f1(r["elapsed_s"]) for r in g["fixes"])
    dists = "、".join(f1(r[f"b{i}_distance"]) for i, r in enumerate(g["fixes"]))
    out.append(f"甲、乙、丙依次在 {times} 秒定位，定位的那一刻离信标 {dists} u")
    p50, p95, mx, n = win["delta"]
    out.append(f"上屏的帧到玩家相机的转角 p50 {p50} 度，p95 {p95}，最大 {mx} 度（{n} 个神经帧）")
    m = re.search(r"^重投影：(\d+) 拍，钳到上限 (\d+) 拍；", read("win_lake.txt"), re.M)
    out.append(f"重投影了 {m.group(1)} 拍，其中钳到上限（一拍 15 度）的 {m.group(2)} 拍")
    for f in all_facts.values():
        if f["underrun_segments"]:
            segs = "、".join(f"{a:.2f} 到 {b:.2f} 秒 {int(n)} 拍" for a, b, n in f["underrun_segments"])
            out.append(f"`{f['name']}`：{len(f['underrun_segments'])} 次，{segs}")
    m = re.search(r"^游戏：第 1 局开始，种子 1，信标在地图上（东，北） (.+)$", read("win_lake.txt"), re.M)
    pts = re.findall(r"\(([-\d.]+), ([-\d.]+)\)", m.group(1))
    out.append("甲 ({}, {})、乙 ({}, {})、丙 ({}, {})".format(*[x for pt in pts for x in pt]))
    fps = [float(f["session"]["fps_mean"]) for f in all_facts.values()]
    out.append(f"九遍的 `fps_mean` 在 {min(fps):.2f} 到 {max(fps):.2f} 之间")
    lake = [f for n, f in all_facts.items() if dict((x, y) for x, y, _ in RUNS)[n].startswith("`g1_lake`")]
    if all(f["session"]["underruns"] == "0" for f in lake):
        out.append(f"回放上的 {len(lake)} 遍欠载都是 0")
    out.append(f"预热以后只有 {float(all_facts['near_lake']['session']['duration_s']):.1f} 秒可量")
    return out


def pacer_sentences():
    """节拍器诊断（pacer_depth.txt）里引用的句子。"""
    text = read("pacer_depth.txt")
    m = re.search(r"每一局开始的时刻[^：]*：([\d.、]+)", text)
    starts = [float(x) for x in m.group(1).split("、")]
    m = re.search(r"欠载重复的段（起秒 止秒 拍数）：(.+)", text)
    segs = [tuple(float(x) for x in s.split()) for s in m.group(1).split("、")]
    per = {}
    for item in re.search(r"^秒:缓冲最小/最大/重复拍\n(.+)$", text, re.M).group(1).split():
        k, v = item.split(":")
        per[int(k)] = [int(x) for x in v.split("/")]
    import math
    stable = range(math.ceil(segs[0][1]), math.floor(starts[1]) - 1 + 1)        # 第一次欠载以后到重开以前
    low = range(math.floor(starts[1]) + 1, math.floor(segs[1][0]) + 1)          # 重开以后到第二次欠载以前
    out = [
        f"第二、三局在第 {starts[1]:.2f} 秒和第 {starts[2]:.2f} 秒开始（引擎每 361 帧重开一轮）",
        f"第一次在 {segs[0][0]:.2f} 到 {segs[0][1]:.2f} 秒（{int(segs[0][2])} 拍），第二次在 {segs[1][0]:.2f} 到 "
        f"{segs[1][1]:.2f} 秒（{int(segs[1][2])} 拍）",
        f"第一次欠载以后到重开以前（第 {stable.start} 到 {stable.stop - 1} 秒），缓冲最低 {min(per[k][0] for k in stable)} 帧、"
        f"最高 {max(per[k][1] for k in stable)} 帧",
        f"重开以后到第二次欠载以前（第 {low.start} 到 {low.stop - 1} 秒），缓冲最高只到 "
        f"{max(per[k][1] for k in low)} 帧、最低 {min(per[k][0] for k in low)} 帧",
    ]
    # 帧组怎么到的：取整 chunk 里居中的一个
    arrivals = re.findall(r"^(\d+):([\d./]+) ([\d.]+)$", text, re.M)
    c, offs, nxt = arrivals[len(arrivals) // 2]
    o = offs.split("/")
    out.append(f"第 {c} 个 chunk 的四组在 0、{o[1]}、{o[2]}、{o[3]} 毫秒到达，下一个 chunk 的第一组在 {nxt} 毫秒才到")
    return out


def main():
    all_facts = {}
    for name, _, _ in RUNS:
        all_facts[name] = facts(name)
    if "--table" in sys.argv:
        print("| 运行 | 帧源 | 做什么 | 结局 | 局数 | 种子 | 定位 | 计时 | 走了 | `fps_mean` | 欠载 |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for name, _, _ in RUNS:
            print(row(all_facts[name]))
        print()
        for s in sentences(all_facts):
            print(s)
        for s in pacer_sentences():
            print(s)
        print()
        for name, _, _ in RUNS:
            f = all_facts[name]
            print(name, "exit", f["exit"], "busy", f["busy"], "seeds", f["seeds"], "validation", f["validation"],
                  "repeats", f["session"]["repeats"], "warped", f["session"].get("warped_frames"),
                  "build", f["session"]["client_build"], "duration", f["session"]["duration_s"])
        return

    results = read("RESULTS.md")
    # 1. 结果表的每一行原样在文档里
    for name, _, _ in RUNS:
        need(f"结果表：{name} 这一行", row(all_facts[name]) in results)
    # 2. 每一遍：退出码 0，没有被标成机器不空
    for name, _, _ in RUNS:
        f = all_facts[name]
        need(f"{name}：退出码 0", f["exit"])
        need(f"{name}：没有被标成机器不空", not f["busy"])
    # 3. 正文里的句子
    for s in sentences(all_facts):
        need(f"正文：{s[:30]}…", s in results)
    # 3b. 节拍器诊断里引用的句子
    for s in pacer_sentences():
        need(f"正文（节拍器）：{s[:30]}…", s in results)
    need("pacer_depth.txt 里的欠载的段和 restart_card 的机制说明都在",
         "run_pacer_diag.sh" in results and "pacer_depth.py" in results)
    # 4. 几条结构上的事实
    win = all_facts["win_lake"]
    need("赢的那一遍只开了一局，三个都定位了", win["rounds"] == "1" and win["fixed"] == "3")
    need("输的两遍的局数是 1", all_facts["lost_lake"]["rounds"] == "1" and all_facts["still_lake"]["rounds"] == "1")
    need("站着不动的那一遍一个也没定位、没走路",
         all_facts["still_lake"]["fixed"] == "0" and float(all_facts["still_lake"]["walked"]) == 0.0)
    need("替按 R 的那一遍开了两局、种子不同",
         all_facts["reset_card"]["rounds"] == "2" and len(set(all_facts["reset_card"]["seeds"])) == 2)
    need("引擎重开的那一遍开了三局、种子都不同",
         all_facts["restart_card"]["rounds"] == "3" and len(set(all_facts["restart_card"]["seeds"])) == 3)
    # 输在限时之后一点：elapsed 大于限时、不到限时加 0.4
    for name, limit in (("lost_lake", 12.0), ("still_lake", 6.0)):
        e = float(all_facts[name]["game"][-1]["elapsed_s"])        # 汇总行只有一位小数，这里用记录里的三位
        need(f"{name}：计时停在限时之后一点（{e}）", limit < e < limit + 0.4)
    # 5. 验证层
    for name in ("validate_lake", "validate_kk"):
        need(f"{name}：验证层 0 条", all_facts[name]["validation"] == 0)
    need("validate_kk 确实跑在 KosmicKrisp 上（它量不了 GPU 的时间）",
         "GPU 重投影的时间这个运行时量不了" in read("validate_kk.txt"))
    # 6. 全量测试
    tests = read("tests.txt")
    need("ctest 12 个全过", "100% tests passed out of 12" in tests)
    m = re.search(r"game_play\s*\.+\s*Passed\s+([\d.]+) sec", tests)
    need("ctest 里有 game_play", m is not None)
    if m:
        need(f"game_play 用时 {m.group(1)} 秒写进了文档", f"`game_play` {m.group(1)} 秒" in results)
    total = re.search(r"Total Test time \(real\) =\s+([\d.]+) sec", tests)
    need("ctest 的总用时在输出里", total is not None)
    if total:
        need(f"ctest 总用时 {total.group(1)} 秒写进了文档", f"一共 {total.group(1)} 秒" in results)
    m = re.search(r"Ran (\d+) tests in ([\d.]+)s\s+OK", tests)
    need("Python 62 条全过", m is not None and m.group(1) == "62")
    if m:
        need(f"Python {m.group(1)} 条、{m.group(2)} 秒写进了文档", f"{m.group(1)} 条全过，{m.group(2)} 秒" in results)
    m = re.search(r"\[PASS\] game: (\d+) checks", tests)
    need("游戏状态的单元测试全过", m is not None)
    if m:
        need(f"单元测试 {m.group(1)} 项写进了文档", f"{m.group(1)} 项" in results)
    # 6b. tests.txt 里的 camera_cpp 是跳过的；修了 CMake 以后的那一遍（tests_4c077a7.txt）它是真跑的
    m = re.search(r"camera_cpp\s+\.+\s+Passed\s+([\d.]+) sec", tests)
    need("tests.txt 里有 camera_cpp 的用时", m is not None)
    if m:
        need(f"tests.txt：camera_cpp 只用了 {m.group(1)} 秒，是跳过的", float(m.group(1)) < 0.2)
        need(f"跳过的 camera_cpp 用了 {m.group(1)} 秒写进了文档", f"这一遍是 {m.group(1)} 秒" in results)
    fixed = read("tests_4c077a7.txt")
    need("4c077a7：开头写的是这个提交", "提交：4c077a7" in fixed)
    need("4c077a7：ctest 12 个全过", "100% tests passed out of 12" in fixed)
    m = re.search(r"camera_cpp\s+\.+\s+Passed\s+([\d.]+) sec", fixed)
    need("4c077a7：camera_cpp 的用时在输出里", m is not None)
    if m:
        need(f"4c077a7：camera_cpp 用了 {m.group(1)} 秒，不是跳过的那种", float(m.group(1)) >= 0.2)
        need(f"4c077a7：camera_cpp {m.group(1)} 秒写进了文档", f"`camera_cpp` 是 {m.group(1)} 秒" in results)
    m = re.search(r"game_play\s+\.+\s+Passed\s+([\d.]+) sec", fixed)
    need("4c077a7：game_play 的用时在输出里", m is not None)
    if m:
        need(f"4c077a7：game_play {m.group(1)} 秒写进了文档", f"`game_play` {m.group(1)} 秒" in results)
    total = re.search(r"Total Test time \(real\) =\s+([\d.]+) sec", fixed)
    need("4c077a7：ctest 的总用时在输出里", total is not None)
    if total:
        need(f"4c077a7：ctest 总用时 {total.group(1)} 秒写进了文档", f"一共 {total.group(1)} 秒" in results)
    m = re.search(r"Ran (\d+) tests in ([\d.]+)s\s+OK", fixed)
    need("4c077a7：Python 62 条全过", m is not None and m.group(1) == "62")
    if m:
        need(f"4c077a7：Python {m.group(1)} 条、{m.group(2)} 秒写进了文档", f"{m.group(1)} 条全过，{m.group(2)} 秒" in results)
    verbose = read("camera_cpp_verbose.txt")
    need("camera_cpp_verbose.txt：6 条、OK、打了对拍的两行",
         "Ran 6 tests" in verbose and "705 组轴" in verbose and "363 个在帧相机前方的像素" in verbose)
    need("705 组轴那一句写进了文档", "705 组轴，最大差 5.00e-10" in results)

    # 7. 截图都在，文档里都提到了
    for image in IMAGES:
        path = os.path.join(HERE, "images", image)
        need(f"images/{image} 在", os.path.isfile(path) and os.path.getsize(path) > 50_000)
        need(f"文档里提到了 {image}", f"images/{image}" in results)
    # 8. 机器状态和构建号
    state = read("machine_state.txt")
    m = re.search(r"空循环 (\d+) 拍：p50 ([\d.]+) 毫秒，p95 ([\d.]+)，最大 ([\d.]+)", state)
    need("machine_state.txt 里有空循环的量", m is not None)
    if m:
        need(f"空循环的 p95 {m.group(3)} 毫秒写进了文档", f"p95 {m.group(3)} 毫秒" in results)
    build = re.search(r"渲染器二进制里的 client_build：\n(\S+)", read("renderer_build.txt")).group(1)
    need(f"构建号 {build} 写进了文档", f"`{build}`" in results)
    for name, _, _ in RUNS:
        need(f"{name}：client_build 是 {build}", all_facts[name]["session"]["client_build"] == build)

    for what in missing:
        print("MISSING:", what)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
