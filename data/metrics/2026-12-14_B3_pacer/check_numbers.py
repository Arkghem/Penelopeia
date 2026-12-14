#!/usr/bin/env python3
"""核对 2026-12-14_B3_pacer/RESULTS.md 里的数：对着两遍回放的 client_session.csv、pacer_test.txt、
diag_1213/pacer_depth.txt、diag_1214/pacer_depth.txt、machine_state.txt 和 images/。最后一行应是 MISSING: 0。"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = ("warp_clamp_10deg.jpg", "warp_fade_10deg.jpg")

missing = []


def need(what, ok):
    if not ok:
        missing.append(what)


def session(run):
    with open(os.path.join(HERE, run, "client_session.csv"), newline="") as f:
        return list(csv.DictReader(f))[0]


def main():
    text = open(os.path.join(HERE, "RESULTS.md"), encoding="utf-8").read()
    state = open(os.path.join(HERE, "machine_state.txt"), encoding="utf-8").read()
    need("machine_state 含电量与负载", "%;" in state and "load averages" in state)
    need("机器状态照抄进正文", "35%; discharging; 0:56 remaining" in text and "5.14 4.77 4.16" in text)

    # 两遍回放：正文表格里的每一个数
    for run in ("replay_44s", "replay_8s"):
        s = session(run)
        need(f"{run} 构建号在正文", f"`{s['client_build']}`" in text)
        need(f"{run} 目标深度是 12", s["buffer_depth_target"] == "12")
        cells = [s["duration_s"], s["presented_frames"], s["fps_mean"], s["underruns"], s["repeats"],
                 s["dropped_frames_client"], s["buffer_depth_mean"], s["warped_frames"]]
        need(f"{run} 表格的一行逐格在正文", f"| `{run}` | " + " | ".join(cells) + " |" in text)
        need(f"{run} 没有欠载", int(s["underruns"]) == 0)
        with open(os.path.join(HERE, run, "client_frames.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        # client_frames.csv 记从第一个上屏的神经帧起，预热（2 秒）里也有行；presented_frames 数的是预热结束以后的。
        # 所以取末尾 presented_frames 行：它们从预热的末尾起到主循环的末尾止，跨度比 duration_s 略短
        k = len(rows) - int(s["presented_frames"])
        t = [int(r["t_submit_ns"]) for r in rows]
        span, before = (t[-1] - t[k]) / 1e9, (t[k - 1] - t[0]) / 1e9
        need(f"{run} 预热以后的拍数对得上 client_frames.csv",
             0 < k <= 120 and before < 2.0 and span <= float(s["duration_s"]) <= span + 0.05)
        need(f"{run} 的 fps_mean 是拍数除以时长",
             abs(int(s["presented_frames"]) / float(s["duration_s"]) - float(s["fps_mean"])) < 0.005)
        need(f"{run} 玩法的 CSV 没有带过来", not os.path.exists(os.path.join(HERE, run, "game_session.csv")))

    # 单元测试的项数
    test = open(os.path.join(HERE, "pacer_test.txt"), encoding="utf-8").read()
    m = re.search(r"\[PASS\] pacer_test: (\d+) checks", test)
    need("pacer_test.txt 是通过的", m is not None)
    if m:
        need("单元测试的项数在正文", f"单元测试 {m.group(1)} 项全过" in text)

    # 12 月 13 日的诊断
    diag = open(os.path.join(HERE, "diag_1213", "pacer_depth.txt"), encoding="utf-8").read()
    for token in ("3905910", "fps_mean 60.00", "欠载 2，欠载重复 32 拍", "24:0/9/0", "43.76 44.01 16"):
        need(f"诊断里有「{token}」", token in diag)
        need(f"正文提到「{token}」", token in text)

    for name in IMAGES:
        p = os.path.join(HERE, "images", name)
        need(f"images/{name} 存在且是 JPEG",
             os.path.exists(p) and open(p, "rb").read(3) == b"\xff\xd8\xff")
        need(f"RESULTS.md 提及 {name}", name in text)

    # 12 月 14 日的诊断（机器在睡眠循环里跑的）
    diag14 = open(os.path.join(HERE, "diag_1214", "pacer_depth.txt"), encoding="utf-8").read()
    for token in ("1cb0646-dirty", "fps_mean 57.56", "欠载 1，欠载重复 48 拍", "26.03 26.81 48"):
        need(f"12 月 14 日的诊断里有「{token}」", token in diag14)
        need(f"正文提到「{token}」", token in text)
    depth = re.search(r"^秒:缓冲最小/最大/重复拍\n(.*)$", diag14, re.M)
    if depth:
        cells = {}
        for item in depth.group(1).split():       # 每一项是“秒:最低/最高/重复拍”
            sec, rest = item.split(":")
            low, high, _ = rest.split("/")
            cells[int(sec)] = (int(low), int(high))
        after = [cells[s] for s in range(27, 49) if s in cells]       # 第一次重开以后的稳态
        need("重开以后（秒 27 到 48）最低 3 到 5、最高 13 到 14",
             len(after) == 22 and min(a for a, _ in after) == 3 and max(a for a, _ in after) == 5
             and min(b for _, b in after) == 13 and max(b for _, b in after) == 14)
    else:
        need("12 月 14 日的诊断里有按秒的深度", False)

    for m in missing:
        print("MISSING:", m)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
