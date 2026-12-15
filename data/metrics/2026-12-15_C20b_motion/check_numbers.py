#!/usr/bin/env python3
"""核对 2026-12-15_C20b_motion/RESULTS.md 里的数。

    python3 check_numbers.py              核一遍，最后一行应是 MISSING: 0
    python3 check_numbers.py --selftest   自检：把正文里的数、原始记录里的数逐个改坏，每一次核对都要报出来

核这些：构建号（build.txt、两份测试记录的抬头、每一份会话的 CSV）；逐像素的测试（两个运行时的项数、验证层的条数、
带数的行逐字在正文，时间戳那一行每次跑的数都不一样，只核它有三项）；老路的测试和端到端的结论行；悬停的数
（images/hover.txt 的四行逐字在正文）；节拍的表（summary.md 的每一行逐字在正文，表里的数从 ab/、big/ 的
client_session.csv 重算）；留图的三段（card_turn.txt 等每一行的拖影对 fx·tan(偏航率/120 度)，各段的范围从 txt 重算，
和 summary.md 的那几行、正文里的数一致）；截图和留图的会话与日志；图在；机器状态里的数在正文；正文里点名的提交都在
git 里。只用标准库。留图的 PNG 不进 git，PNG 到 txt 那一步核不了。"""
import csv
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
BUILD = "c3b6a71"
RUNS = ("noblur_1", "blur_1", "noblur_2", "blur_2", "noblur_3", "blur_3")
BIG = ("noblur_1664", "blur_1664")
DUMPS = {"card_turn": (900, 930), "card_cruise": (540, 552), "lake_turn": (900, 930)}
SHOTS = {"hover_45": ("180", "留图：第 45 到 45 拍，写了 2 张"),
         "turn_936": ("180", "留图：第 936 到 936 拍，写了 2 张"),
         "turn360_936": ("360", "留图：第 936 到 936 拍，写了 2 张"),
         "turn_hud_250": ("180", "截图已保存")}
IMAGES = ("hover_45.jpg", "hover_45_crop.jpg", "lake_beat_915.jpg", "turn_936.jpg", "turn_936_off.jpg", "turn_centre.jpg",
          "turn_drone.jpg", "turn_edge.jpg", "turn_hud_250.jpg")
FX_BIG = 2.0 * 415.529785          # 1664x928 上的 fx（832x464 上是 415.529785，放大两倍）
PIXELS = 1664 * 928
KEYS = ("fps_mean", "frame_ms_p50", "frame_ms_p95", "underruns", "gpu_upload_ms_p50", "gpu_scene_ms_p50", "gpu_motion_ms_p50",
        "gpu_bloom_ms_p50", "gpu_composite_ms_p50", "gpu_frame_ms_p50")
COLUMNS = ("gpu_upload_ms_p50", "gpu_scene_ms_p50", "gpu_motion_ms_p50", "gpu_bloom_ms_p50", "gpu_composite_ms_p50",
           "gpu_frame_ms_p50")


def read(root, name):
    with open(os.path.join(root, name), encoding="utf-8") as f:
        return f.read()


def session(root, *parts):
    with open(os.path.join(root, *parts, "client_session.csv"), newline="") as f:
        return list(csv.DictReader(f))[0]


def table_row(name, s):
    """和 analyze.py 的 row() 同一个拼法：summary.md 的表里这一行应该长什么样。"""
    note = "帧率不到 59.98 或者有欠载" if (float(s["fps_mean"]) < 59.98 or s["underruns"] != "0") else ""
    cells = [name, s["fps_mean"], f"{s['frame_ms_p50']} / {s['frame_ms_p95']}", s["underruns"]] + \
        [s[k] if s[k] else "—" for k in COLUMNS] + [note]
    return "| " + " | ".join(str(c) for c in cells) + " |"


def lo_hi(values, digits=0):
    values = [v for v in values if v == v]
    if not values:
        return "量不出"
    if min(values) == max(values):
        return f"{values[0]:.{digits}f}"
    return f"{min(values):.{digits}f} 到 {max(values):.{digits}f}"


def parse_dump(root, name):
    """留图的 txt：每一行是 拍号 [偏航率] 拖影 | 变了的像素 差16以上 平均的差 最大 | 暗条的边(关,开) | 列数。"""
    rows = []
    with open(os.path.join(root, name + ".txt"), encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.split("|")
            left = parts[0].split()
            rate = float(left[1]) if len(left) == 3 else None
            streak = float(left[2]) if len(left) == 3 else float("nan")
            effect = [float(v) for v in parts[1].split()]
            widths = [float(v) for v in parts[2].split()]
            rows.append((int(left[0]), rate, streak, effect, widths, int(parts[3].strip())))
    return rows


def yaw_rates(root, name, rows):
    """每一拍的偏航率（度每秒，带符号），照 analyze.py 的算法从 client_frames.csv 算：相邻两拍的 cam_yaw_deg 乘 60，拍号按
    beats.csv 的 t_submit_ns 对到 CSV 的行。和 txt 里写了两位小数的那一列核对。"""
    with open(os.path.join(root, "dump", name, "client_frames.csv"), newline="") as f:
        frames = list(csv.DictReader(f))
    with open(os.path.join(root, "dump", name, "beats.csv"), newline="") as f:
        beats = list(csv.DictReader(f))
    by_time = {r["t_submit_ns"]: i for i, r in enumerate(frames)}
    index = {int(b["beat"]): by_time[b["t_submit_ns"]] for b in beats if b["t_submit_ns"] in by_time}
    return [((float(frames[index[r[0]]]["cam_yaw_deg"]) - float(frames[index[r[0]] - 1]["cam_yaw_deg"])) * 60.0
             if r[0] in index and index[r[0]] >= 1 else float("nan")) for r in rows]


def dump_bullets(rows, with_yaw, band, rates=None):
    """analyze.py 给这一段写的几行要点，从 txt 的行重新拼出来（偏航率给全精度的就用它）。"""
    lines = []
    if with_yaw:
        rates = [abs(r[1]) for r in rows[1:]] if rates is None else [abs(r) for r in rates[1:] if r == r]
        lines.append(f"- {len(rows)} 拍各有开和关两张。玩家的偏航率 {lo_hi(rates, 1)} 度每秒；按 180 度的快门，解析的拖影"
                     f"（画面中心的列上）{lo_hi([r[2] for r in rows[1:]], 2)} 个像素（fx·tan(偏航率 / 120 度)）。")
    else:
        lines.append(f"- {len(rows)} 拍各有开和关两张。")
    changed = [r[3][0] for r in rows]
    if max(changed) == 0:
        lines.append("- 开和关的两张每一拍都逐字节相同。")
    else:
        lines.append(f"- 开和关的两张比：变了的像素 {lo_hi(changed)} 个（整幅 1664×928，1544192 个，占 "
                     f"{100.0 * min(changed) / PIXELS:.1f}% 到 {100.0 * max(changed) / PIXELS:.1f}%），差 16 个灰阶以上的 "
                     f"{lo_hi([r[3][1] for r in rows])} 个，平均的差 {lo_hi([r[3][2] for r in rows], 3)} 个灰阶，最大的 "
                     f"{lo_hi([r[3][3] for r in rows])}。")
    if band:
        lines.append(f"- 左边暗条的边从 10% 升到 90% 的宽（按列平均的亮度）：关 {lo_hi([r[4][0] for r in rows])} 列，"
                     f"开 {lo_hi([r[4][1] for r in rows])} 列；按列平均的亮度变了 0.5 个灰阶以上的列数 "
                     f"{lo_hi([r[5] for r in rows])}。")
    return lines


def run(root, text, with_images=True):
    missing = []

    def need(what, ok):
        if not ok:
            missing.append(what)

    # ---- 构建号 ----
    need(f"build.txt 是 {BUILD}", read(root, "build.txt").strip().endswith(BUILD))
    need(f"构建号 {BUILD} 在正文", BUILD in text)
    for name in ("motion_test.txt", "old_path.txt"):
        first = read(root, name).splitlines()
        need(f"{name} 的抬头是 {BUILD}（跑的时候文档没提交，可以带 -dirty）",
             any(line.startswith(f"# 构建：{BUILD}") for line in first[:4]))

    # ---- 逐像素的测试 ----
    test = read(root, "motion_test.txt")
    mv, _, kk = test.partition("# KosmicKrisp")
    need("motion_test.txt 有两个运行时的两段", bool(mv.strip()) and bool(kk.strip()))
    need("MoltenVK 27 项", "[PASS] motion: 27 checks" in mv and "`[PASS] motion: 27 checks`" in text)
    need("KosmicKrisp 25 项", "[PASS] motion: 25 checks" in kk and "`[PASS] motion: 25 checks`" in text)
    need("两段的验证层都是 0 条", mv.count("验证层的消息：0 条") == 1 and kk.count("验证层的消息：0 条") == 1)
    need("只有 MoltenVK 量了时间戳", "GPU 时间戳：支持" in mv and "不支持" in kk)
    heads = ("CPU：", "背景：", "拖影：", "差超过 1 的像素", "无人机：")
    measured = [line for line in mv.splitlines() if line.startswith(heads)]
    need("MoltenVK 那一段有 5 行确定性的数", len(measured) == 5)
    for line in measured:
        need(f"MoltenVK 那一段的「{line[:26]}」逐字在正文", line in text)
        need(f"KosmicKrisp 那一段也有同一行「{line[:26]}」", line in kk.splitlines())
    stamps = [line for line in mv.splitlines() if line.startswith("时间戳：")]
    need("MoltenVK 的时间戳那一行有场景、模糊、合成三个数",
         len(stamps) == 1 and len(re.findall(r"[\d.]+ 毫秒", stamps[0])) == 3)
    need("正文写了 8 个采样点、上限 40 像素", "取 8 个点平均" in text and "40 像素" in text)
    m = re.search(r"拖影：从亮线往右 ([\d.]+) 个像素（CPU ([\d.]+)），位移全长 ([\d.]+)", mv)
    if m is not None:
        smear, cpu, full = map(float, m.groups())
        need("亮线的拖影对 CPU 不到 0.05 个像素、在位移全长到再加 2.5 个像素之间",
             abs(smear - cpu) < 0.05 and full <= smear <= full + 2.5)
        need(f"正文写了亮线的拖影 {smear}", f"`{smear}` 个像素" in text)
    else:
        need("motion_test.txt 里有亮线拖影的那一行", False)
    m = re.search(r"拖影从方块左边伸出 (\d+) 个像素（CPU (\d+)），解析 ([\d.]+)", mv)
    if m is not None:
        smear, cpu, analytic = int(m.group(1)), int(m.group(2)), float(m.group(3))
        need("立方体的拖影对 CPU 一样、对解析的不到 3 个像素", smear == cpu and abs(smear - analytic) < 3.0)
        need(f"正文写了立方体的拖影 {smear} 和解析的 {analytic}", f"`{smear}` 个像素" in text and f"`{analytic}`" in text)
    else:
        need("motion_test.txt 里有立方体拖影的那一行", False)

    # ---- 老路和端到端 ----
    old = read(root, "old_path.txt")
    for token in ("[PASS] warp: 42 checks", "383 项检查，0 项失败", "[PASS] drone: 71 checks", "[PASS] post: 53 checks",
                  "[PASS] camera: 1237 checks", "[PASS] flight: 104 checks", "[PASS] lighting: 82 checks",
                  "[PASS] warp: 37 checks", "[PASS] drone: 69 checks", "[PASS] post: 48 checks"):
        need(f"old_path.txt 里有「{token}」", token in old)
    need("old_path.txt 里的验证层都是 0 条",
         all(line.endswith("验证层的消息 0 条") for line in old.splitlines() if line.startswith("penelopeia_")))
    for token in ("warp 42", "gpu_timer 383", "drone 71", "post 53", "warp 37", "drone 69", "post 48", "camera 1237",
                  "flight 104", "lighting 82"):
        need(f"正文提到老路的「{token}」", token in text)
    for name in ("e2e_moltenvk.txt", "e2e_kosmickrisp.txt"):
        e2e = read(root, name)
        need(f"{name} 是 13 条全过", "Ran 13 tests" in e2e and e2e.rstrip().endswith("OK") and "FAILED" not in e2e)
        need(f"正文提及 {name}", name in text)
    need("正文写了端到端 13 条", "`Ran 13 tests`" in text)
    for token in ("test_motion_columns", "test_dump_ab", "test_flight_fixed_step"):
        need(f"正文提到端到端的 {token}", token in text)
    source = open(os.path.join(ROOT, "mock", "test_flight_play.py"), encoding="utf-8").read()
    for token in ("def test_motion_columns", "def test_dump_ab", "def test_flight_fixed_step"):
        need(f"test_flight_play.py 里有 {token}", token in source)
    tests = 0
    for name in sorted(os.listdir(os.path.join(ROOT, "mock"))):
        if name.startswith("test_") and name.endswith(".py"):
            with open(os.path.join(ROOT, "mock", name), encoding="utf-8") as f:
                tests += len(re.findall(r"^\s+(?:async\s+)?def test_\w+\(", f.read(), flags=re.M))
    need(f"mock/ 里按 def test_ 数是 83 条（正文写了「Python 共 83 条」），数到 {tests}",
         tests == 83 and "Python 共 83 条" in text)
    ctest = "/opt/homebrew/bin/ctest"
    build_dir = os.path.join(ROOT, "renderer", "build")
    if os.path.exists(ctest) and os.path.isdir(build_dir):
        listing = subprocess.run([ctest, "--test-dir", build_dir, "-N"], capture_output=True, text=True).stdout
        total = re.search(r"Total Tests: (\d+)", listing)
        need("ctest 里是 17 个（正文写了「ctest 17 个」）", total is not None and total.group(1) == "17" and "ctest 17 个" in text)

    # ---- 悬停 ----
    hover = read(root, os.path.join("images", "hover.txt")).splitlines()
    need("hover.txt 有 7 行", len(hover) == 7)
    for i in range(4):
        need(f"hover.txt 的第 {i + 1} 行逐字在正文", hover[i] in text)
    need("第 45 拍开和关逐字节相同", "第 45 拍，开和关的两张：两张逐字节相同" in hover[1])
    m = re.search(r"第 936 拍，开和关的两张：变了的像素 (\d+) 个（整幅 \d+ 个，占 ([\d.]+)%），最大的差 (\d+) 个灰阶", hover[3])
    if m is not None:
        need(f"正文写了第 936 拍变了的像素 {m.group(1)}、占 {m.group(2)}%、最大的差 {m.group(3)}",
             f"变了的像素 {m.group(1)} 个" in text and f"占 {m.group(2)}%" in text and f"最大的差 {m.group(3)} 个灰阶" in text)
        need("第 936 拍变了的像素和整幅对得上", abs(int(m.group(1)) / PIXELS * 100.0 - float(m.group(2))) < 0.01)
    else:
        need("hover.txt 第 4 行是第 936 拍的数", False)
    for token in ("物理时钟 15.599 秒", "机头俯仰 13.978 度", "神经帧 15:8"):
        need(f"正文提到第 936 拍的「{token}」", token in text and token in hover[2])

    # ---- 节拍和 1664x928 ----
    summary = read(root, "summary.md")
    table = {}
    for folder, names in (("ab", RUNS), ("big", BIG)):
        for name in names:
            s = session(root, folder, name)
            table[name] = s
            row = table_row(name, s)
            need(f"summary.md 里 {folder}/{name} 的那一行和 CSV 重算的一样", row in summary.splitlines())
            need(f"{folder}/{name} 的那一行逐字在正文", row in text)
            need(f"{folder}/{name} 的构建是 {BUILD}", s["client_build"] == BUILD)
            need(f"{folder}/{name} 帧率不低于 59.98、没有欠载", float(s["fps_mean"]) >= 59.98 and s["underruns"] == "0")
            need(f"{folder}/{name} 是 14 秒（预热之后 12 秒 720 拍）", s["presented_frames"] == "720" and abs(float(s["duration_s"]) - 12.0) < 0.05)
            need(f"{folder}/{name} 的备注是空的", row.endswith("|  |"))
            blur = name.startswith("blur")
            need(f"{folder}/{name} 的后处理开着、动态模糊和名字对得上", s["post"] == "1" and s["motion_blur"] == ("1" if blur else "0"))
            need(f"{folder}/{name} 的 gpu_motion_ms_p50 和名字对得上", (s["gpu_motion_ms_p50"] != "") == blur)
    fps = [float(table[n]["fps_mean"]) for n in RUNS]
    need(f"正文写了六遍的帧率 {min(fps):.2f} 到 {max(fps):.2f}", f"{min(fps):.2f} 到 {max(fps):.2f}" in text)
    motion = [float(table[n]["gpu_motion_ms_p50"]) for n in RUNS if n.startswith("blur")]
    need(f"正文写了模糊通道 {lo_hi(motion, 3)} 毫秒", f"{lo_hi(motion, 3)} 毫秒" in text)
    off_frame = [float(table[n]["gpu_frame_ms_p50"]) for n in RUNS if n.startswith("noblur")]
    on_frame = [float(table[n]["gpu_frame_ms_p50"]) for n in RUNS if n.startswith("blur")]
    need("正文写了整拍的 GPU 时间关和开的范围",
         f"关是 {lo_hi(off_frame, 3)} 毫秒、开是 {lo_hi(on_frame, 3)} 毫秒" in text)
    on = table["blur_1664"]
    need("正文写了 1664x928 上模糊通道、整拍、帧率",
         f"模糊通道 p50 {on['gpu_motion_ms_p50']} 毫秒" in text and f"整拍 p50 {on['gpu_frame_ms_p50']} 毫秒" in text
         and f"帧率 {on['fps_mean']}、欠载 {on['underruns']}" in text)
    need(f"正文写了关着的一遍整拍 p50 {table['noblur_1664']['gpu_frame_ms_p50']} 毫秒",
         f"整拍 p50 {table['noblur_1664']['gpu_frame_ms_p50']} 毫秒" in text)
    need("1664x928 上模糊通道不到 2 毫秒（判据 4）", float(on["gpu_motion_ms_p50"]) < 2.0)

    # ---- 留图的三段 ----
    for name, (first, last) in DUMPS.items():
        rows = parse_dump(root, name)
        s = session(root, "dump", name)
        out = read(root, os.path.join("dump", name, "stdout.txt"))
        need(f"dump/{name} 的构建是 {BUILD}、动态模糊开着", s["client_build"] == BUILD and s["motion_blur"] == "1")
        need(f"dump/{name} 的日志里有「动态模糊：开，快门 180 度」", "动态模糊：开，快门 180 度" in out)
        count = (last - first + 1) * 2
        need(f"dump/{name} 的日志里留图的张数是 {count}", f"第 {first} 到 {last} 拍，写了 {count} 张" in out)
        with open(os.path.join(root, "dump", name, "beats.csv"), newline="") as f:
            beats = list(csv.DictReader(f))
        need(f"dump/{name} 的 beats.csv 每拍两行",
             len(beats) == count and sum(1 for b in beats if b["file"].endswith("_off.png")) == count // 2
             and {int(b["beat"]) for b in beats} == set(range(first, last + 1)))
        with_yaw = name != "card_cruise"
        band = with_yaw
        need(f"dump/{name} 的 txt 是第 {first} 到 {last} 拍", [r[0] for r in rows] == list(range(first, last + 1)))
        rates = yaw_rates(root, name, rows) if with_yaw else None
        if with_yaw:
            need(f"dump/{name} 的 txt 里每一行的偏航率对 client_frames.csv",
                 all(abs(r[1] - v) < 0.006 for r, v in zip(rows[1:], rates[1:]) if v == v))
        for line in dump_bullets(rows, with_yaw, band, rates):
            need(f"summary.md 里 {name} 的这一行和 txt 重算的一样：{line[:30]}", line in summary.splitlines())
        changed = [r[3][0] for r in rows]
        if with_yaw:
            streaks = [r[2] for r in rows[1:]]
            need(f"dump/{name} 每一行的拖影对 fx·tan(偏航率 / 120 度)",
                 all(abs(r[2] - FX_BIG * math.tan(math.radians(abs(v) / 120.0))) < 0.0006
                     for r, v in zip(rows, rates) if v == v))
            rates_abs = [abs(v) for v in rates[1:] if v == v]
            need(f"正文写了 {name} 的偏航率 {lo_hi(rates_abs, 1)} 度每秒和拖影 {lo_hi(streaks, 2)} 个像素",
                 f"{lo_hi(rates_abs, 1)} 度每秒" in text and f"{lo_hi(streaks, 2)} 个像素" in text)
            need(f"正文写了 {name} 变了的像素 {lo_hi(changed)}",
                 lo_hi(changed) in text and f"占 {100.0 * min(changed) / PIXELS:.1f}% 到 {100.0 * max(changed) / PIXELS:.1f}%" in text)
            need(f"正文写了 {name} 平均的差和最大的差",
                 f"平均的差 {lo_hi([r[3][2] for r in rows], 3)} 个灰阶" in text and f"最大的 {lo_hi([r[3][3] for r in rows])}" in text)
            need(f"{name} 里没有差 16 个灰阶以上的像素", max(r[3][1] for r in rows) == 0 and "差 16 个灰阶以上的 0 个" in text)
            need(f"正文写了 {name} 暗条的边",
                 f"关 {lo_hi([r[4][0] for r in rows])} 列，开 {lo_hi([r[4][1] for r in rows])} 列" in text)
        else:
            need(f"dump/{name} 开和关每一拍都逐字节相同", max(changed) == 0 and "每一拍都逐字节相同" in text)
            need(f"正文写了 {name} 的拍数", f"{len(rows)} 拍" in text)
    limit = FX_BIG * math.tan(math.radians(45.0 / 120.0))
    need(f"正文写了 45 度每秒时的拖影 {limit:.1f} 个像素", f"{limit:.1f} 个像素" in text)

    # ---- 截图的会话和日志 ----
    for name, (shutter, line) in SHOTS.items():
        s = session(root, "shots", name)
        out = read(root, os.path.join("shots", name, "stdout.txt"))
        need(f"shots/{name} 的构建是 {BUILD}、动态模糊开着", s["client_build"] == BUILD and s["motion_blur"] == "1")
        need(f"shots/{name} 的日志里快门是 {shutter} 度、有「{line[:12]}」",
             f"动态模糊：开，快门 {shutter} 度" in out and line in out)

    # ---- 图、机器状态、提交 ----
    if with_images:
        for name in IMAGES:
            path = os.path.join(root, "images", name)
            need(f"images/{name} 存在且是 JPEG", os.path.exists(path) and open(path, "rb").read(3) == b"\xff\xd8\xff")
            need(f"正文提及 {name}", name in text)
    state = read(root, "machine_state_0910.txt")
    m = re.search(r"load averages: ([\d.]+ [\d.]+ [\d.]+)", state)
    need("machine_state_0910.txt 里有负载", m is not None)
    if m is not None:
        need("负载照抄进正文", "、".join(m.group(1).split()) in text)
    top = {}
    for line in state.splitlines():
        m = re.match(r"\s*\d+\s+([\d.]+)\s+(.*)$", line)
        if m and ("Browser" in m.group(2) or "WindowServer" in m.group(2) or "BaiduIM" in m.group(2) or "Chrome" in m.group(2)):
            top.setdefault(m.group(2).strip().split(" (")[0], []).append(m.group(1))
    for name, count in (("Browser Helper", 1), ("WindowServer", 1), ("BaiduIM", 1), ("Google Chrome He", 2)):
        pcts = top.get(name, [])
        need(f"machine_state_0910.txt 里 {name} 有 {count} 个读数", len(pcts) >= count)
        for pct in sorted(pcts, key=float, reverse=True)[:count]:
            need(f"正文写了 {name} 的 {pct}%", f"{pct}%" in text)
    m = re.search(r"(\d+)%; charging", state)
    need("machine_state_0910.txt 里记着在充电、电量照抄进正文", m is not None and f"充电（{m.group(1)}%）" in text)
    need("machine_state_0910.txt 里记着合盖睡眠", "Clamshell Sleep" in state and "合盖睡眠" in text)
    m = re.search(r"Clamshell Sleep.*?\(Charge:(\d+)%\)", state)
    need("合盖睡眠时的电量照抄进正文", m is not None and f"电量 {m.group(1)}%" in text)
    for commit in sorted(set(re.findall(r"提交 `([0-9a-f]{7})`", text))):
        ok = subprocess.run(["git", "-C", ROOT, "cat-file", "-e", commit + "^{commit}"], capture_output=True).returncode == 0
        need(f"正文点名的提交 {commit} 在 git 里", ok)
    return missing


def selftest():
    """自检。正文里的数逐个改坏、原始记录里的数逐个改坏，每一次核对都要报出东西来；一样都没改时 MISSING 是 0。"""
    text = read(HERE, "RESULTS.md")
    clean = run(HERE, text, with_images=False)
    if clean:
        print("自检：正文没有改坏时就报了：", *clean, sep="\n  ")
        return 1
    changes = [
        ("59.99 到 60.02", "59.97 到 60.02"),
        ("模糊通道 p50 1.1097 毫秒", "模糊通道 p50 1.1098 毫秒"),
        ("523128 到 571410", "523128 到 571411"),
        ("背景：对 CPU 最大的差 1 个灰阶，超过 1 的像素 0 个", "背景：对 CPU 最大的差 0 个灰阶，超过 1 的像素 0 个"),
        ("22.3 到 23.7 度每秒", "22.3 到 23.8 度每秒"),
        ("每一拍都逐字节相同", "每一拍都几乎相同"),
        ("13.77、10.84、10.53", "13.78、10.84、10.53"),
        ("关 16 到 43 列，开 16 到 44 列", "关 16 到 43 列，开 16 到 45 列"),
        ("最大的差 7 个灰阶", "最大的差 8 个灰阶"),
        ("提交 `1c95255`", "提交 `0000000`"),
    ]
    failed = 0
    for old, new in changes + [(BUILD, BUILD[:-1] + "2")]:      # 构建号在正文里到处都换成别的
        assert old in text, f"自检要改的那一句不在正文里：{old}"
        found = run(HERE, text.replace(old, new), with_images=False)
        print(f"正文「{old[:24]}」改坏 → 报 {len(found)} 条" + (f"，头一条：{found[0][:50]}" if found else ""))
        failed += not found
    # 原始记录
    with tempfile.TemporaryDirectory() as tmp:
        for folder, names in (("ab", RUNS), ("big", BIG), ("dump", DUMPS), ("shots", SHOTS)):
            for name in names:
                os.makedirs(os.path.join(tmp, folder, name))
                for f in ("client_session.csv", "client_frames.csv", "beats.csv", "stdout.txt"):
                    src = os.path.join(HERE, folder, name, f)
                    if os.path.exists(src):
                        shutil.copy(src, os.path.join(tmp, folder, name, f))
        for f in ("RESULTS.md", "build.txt", "motion_test.txt", "old_path.txt", "e2e_moltenvk.txt", "e2e_kosmickrisp.txt",
                  "summary.md", "card_turn.txt", "card_cruise.txt", "lake_turn.txt", "machine_state_0910.txt"):
            shutil.copy(os.path.join(HERE, f), os.path.join(tmp, f))
        os.makedirs(os.path.join(tmp, "images"))
        shutil.copy(os.path.join(HERE, "images", "hover.txt"), os.path.join(tmp, "images", "hover.txt"))

        def rewrite(name, old, new):
            path = os.path.join(tmp, name)
            with open(path, encoding="utf-8") as f:
                data = f.read()
            assert old in data, f"自检要改的那一处不在 {name} 里：{old}"
            with open(path, "w", encoding="utf-8") as f:
                f.write(data.replace(old, new, 1))

        def set_field(name, key, value):
            path = os.path.join(tmp, name)
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                row = next(iter(reader))
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                row[key] = value
                writer.writerow(row)

        records = [  # (记录, 改法, 恢复的改法, 报出来的那一条里应该有的字)
            ("ab/blur_1/client_session.csv", lambda: set_field("ab/blur_1/client_session.csv", "fps_mean", "59.90"),
             lambda: set_field("ab/blur_1/client_session.csv", "fps_mean", "59.99"), "帧率不低于"),
            ("ab/blur_2/client_session.csv", lambda: set_field("ab/blur_2/client_session.csv", "gpu_motion_ms_p50", "0.3284"),
             lambda: set_field("ab/blur_2/client_session.csv", "gpu_motion_ms_p50", "0.3283"), "和 CSV 重算的一样"),
            ("card_turn.txt", lambda: rewrite("card_turn.txt", " 2.691 | ", " 2.692 | "),
             lambda: rewrite("card_turn.txt", " 2.692 | ", " 2.691 | "), "fx·tan"),
            ("summary.md", lambda: rewrite("summary.md", "| noblur_1 | 60.01 |", "| noblur_1 | 60.02 |"),
             lambda: rewrite("summary.md", "| noblur_1 | 60.02 |", "| noblur_1 | 60.01 |"), "和 CSV 重算的一样"),
            ("images/hover.txt", lambda: rewrite("images/hover.txt", "两张逐字节相同", "两张几乎相同"),
             lambda: rewrite("images/hover.txt", "两张几乎相同", "两张逐字节相同"), "逐字在正文"),
        ]
        for name, change, restore, expect in records:
            change()
            found = run(tmp, text, with_images=False)
            hit = any(expect in item for item in found)
            print(f"记录 {name} 改坏一个数 → " + ("报出来了" if hit else "没有报出来"))
            failed += not hit
            restore()
    print("自检：" + ("都报出来了" if not failed else f"{failed} 处没有报出来"))
    return 1 if failed else 0


def main():
    if "--selftest" in sys.argv[1:]:
        return selftest()
    missing = run(HERE, read(HERE, "RESULTS.md"))
    for item in missing:
        print("MISSING:", item)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
