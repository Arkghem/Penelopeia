#!/usr/bin/env python3
"""把 RESULTS.md 里的数对着同目录的原始输出逐个核对。最后一行应是 MISSING: 0。

用法：python3 check_numbers.py
核这些：对照的表（拿 ab_summary.py 现算一遍，和 ab/table.md、RESULTS.md 里的逐字相同）和它底下的两句；十六遍的
退出码、构建号、留图那一句（221 张、4 个线程、0 次等到上限、每张 PNG 的时间）；正文里的范围（帧率、第 200 到 420 拍
的间隔、PNG 的时间）；欠载的段都在第 200 拍以前；阴性对照（turn_summary.json、渲染器的汇总、逐拍的 CSV 里欠载的段）；
全量测试和自检；PNG 的基准；拼图的尺寸。纯文字的改动不归它管。
"""
import csv
import json
import os
import re
import statistics
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = "802e592"
missing = []


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def need(what, ok):
    if not ok:
        missing.append(what)


def main():
    results = read("RESULTS.md")

    # 1. 对照的表：现算一遍
    table = subprocess.run([sys.executable, os.path.join(HERE, "ab_summary.py"), os.path.join(HERE, "ab")],
                           capture_output=True, text=True, check=True).stdout
    need("ab/table.md 和现算的一样", table == read("ab/table.md"))
    for line in table.splitlines():
        if line.startswith(("|", "不留图：", "留图：")):
            need(f"RESULTS.md 里有「{line[:36]}…」", line in results)

    runs = {}
    for source in ("card", "lake"):
        for i in (1, 2, 3, 4):
            for arm in ("plain", "dump"):
                name = f"{source}_{arm}_{i}"
                with open(os.path.join(HERE, "ab", f"{name}.session.csv"), newline="") as f:
                    session = list(csv.DictReader(f))[0]
                runs[name] = {"out": read(f"ab/{name}.txt"), "session": session}
    need("十六遍都是退出码 0", all("renderer exit 0" in r["out"] for r in runs.values()))
    need(f"十六遍的构建号都是 {BUILD}", all(r["session"]["client_build"] == BUILD for r in runs.values()))
    need(f"RESULTS.md 里写了构建号的那一句", f"构建号 `{BUILD}`（提交 `b06c910` 加 `{BUILD}`）" in results)

    # 2. 留图那一句和每张 PNG 的时间
    dumps = {n: r for n, r in runs.items() if "_dump_" in n}
    medians = {}
    for name, r in dumps.items():
        m = re.search(r"^留图：第 200 到 420 拍，写了 221 张（交来 221 张，失败 0 张），每张 PNG 中位数 ([\d.]+) 毫秒"
                      r"（4 个线程一起写），攒着没写的到了上限 (\d+) 次", r["out"], re.M)
        need(f"{name}：留图那一句（221 张、4 个线程）", m is not None)
        if m:
            need(f"{name}：0 次等到上限", m[2] == "0")
            medians[name] = float(m[1])
    card = [v for n, v in medians.items() if n.startswith("card")]
    lake = [v for n, v in medians.items() if n.startswith("lake")]
    need("RESULTS.md 里每张 PNG 的时间（测试卡 12.3 到 12.6、回放 38.3 到 39.7）",
         len(card) == 4 and len(lake) == 4 and
         f"测试卡 {min(card):.1f} 到 {max(card):.1f} 毫秒、回放 {min(lake):.1f} 到 {max(lake):.1f} 毫秒" in results)

    # 3. 正文里的范围：帧率、欠载、第 200 到 420 拍的间隔
    def fps(arm):
        return [float(r["session"]["fps_mean"]) for n, r in runs.items() if f"_{arm}_" in n]

    def underruns(arm):
        return [int(r["session"]["underruns"]) for n, r in runs.items() if f"_{arm}_" in n]

    def repeats(arm):
        return [int(r["session"]["repeats"]) for n, r in runs.items() if f"_{arm}_" in n]

    lo = [min(fps(a)) for a in ("plain", "dump")]
    hi = [max(fps(a)) for a in ("plain", "dump")]
    need("RESULTS.md 里的帧率范围（两边都是 59.97 到 60.02）",
         lo[0] == lo[1] and hi[0] == hi[1] and f"两边的 `fps_mean` 都是 {lo[0]:.2f} 到 {hi[0]:.2f}" in results)
    plain_cells = [[float(x) for x in line.rsplit("|", 2)[-2].split("/")[0].split("、")] for line in table.splitlines()
                   if line.startswith("|") and not line.startswith("| 帧源") and not line.startswith("|---")]
    dump_cells = [[float(x) for x in line.rsplit("|", 2)[-2].split("/")[1].split("、")] for line in table.splitlines()
                  if line.startswith("|") and not line.startswith("| 帧源") and not line.startswith("|---")]
    sentence = (f"最大值不留图是 {min(c[0] for c in plain_cells):.2f} 到 {max(c[0] for c in plain_cells):.2f} 毫秒、"
                f"留图是 {min(c[0] for c in dump_cells):.2f} 到 {max(c[0] for c in dump_cells):.2f}，"
                f"p95 不留图 {min(c[1] for c in plain_cells):.2f} 到 {max(c[1] for c in plain_cells):.2f}、"
                f"留图 {min(c[1] for c in dump_cells):.2f} 到 {max(c[1] for c in dump_cells):.2f}")
    need(f"RESULTS.md 里第 200 到 420 拍的间隔范围「{sentence}」", sentence in results)

    # 4. 欠载的段（ab/underruns.txt 是从 /tmp 里的逐拍 CSV 汇总的）
    segments = {}
    for line in read("ab/underruns.txt").splitlines()[1:]:
        name, _, text = line.partition("  ")
        segments[name] = [] if text.strip() == "无" else [tuple(float(x) for x in s.split()) for s in text.strip().split("、")]
    for arm in ("plain", "dump"):
        need(f"{arm}：欠载的次数和会话 CSV 一致", all(len(segments[n]) == int(r["session"]["underruns"])
                                                 for n, r in runs.items() if f"_{arm}_" in n))
    card_dump = [s for n, segs in segments.items() if n.startswith("card_dump") for s in segs]
    need("留图的 4 遍测试卡上各 1 次欠载", all(len(segments[f"card_dump_{i}"]) == 1 for i in (1, 2, 3, 4)))
    need("不留图的 4 遍测试卡上 3 遍有欠载", sum(len(segments[f"card_plain_{i}"]) == 1 for i in (1, 2, 3, 4)) == 3)
    need("回放的 8 遍都没有欠载", all(not segments[n] for n in segments if n.startswith("lake")))
    need("留图的 4 遍测试卡上，欠载都在第 200 拍以前", all(s[4] < 200 for s in card_dump))
    need("RESULTS.md 里留图那几遍欠载的拍和秒",
         f"欠载在第 {int(min(s[3] for s in card_dump))} 到 {int(max(s[4] for s in card_dump))} 拍"
         f"（{min(s[0] for s in card_dump):.1f} 到 {max(s[1] for s in card_dump):.1f} 秒）" in results)
    plain_ranges = sorted({(int(s[3]), int(s[4])) for s in segments["card_plain_2"] + segments["card_plain_3"] + segments["card_plain_4"]})
    text = "和".join(f"第 {a} 到 {b} 拍" for a, b in plain_ranges)
    need(f"RESULTS.md 里不留图那几遍欠载的拍「{text}」", f"不留图的三遍在{text}" in results)

    # 5. 阴性对照
    summary = json.load(open(os.path.join(HERE, "control", "turn_summary.json"), encoding="utf-8"))
    t, p = summary["turn"], summary["psnr"]
    need("阴性对照判的是不合规", p["verdict"] == "不合规")
    need("阴性对照留了 221 张", summary["dumped"] == {"first": 200, "last": 420, "count": 221})
    numbers = (
        f"第 {t['rise']} 拍开始，第 {t['peak']} 拍到峰值 {t['peak_deg']:.2f} 度，第 {t['catchup']} 拍接上，转向那一段 "
        f"{t['catchup'] - t['rise'] + 1} 拍",
        f"重投影一拍最多转 {summary['warp']['applied_max_deg']:.2f} 度",
        f"（第 {t['catchup']} 拍）对前一拍的 PSNR 是 {p['catchup_db']:.2f} 分贝",
        f"{p['baseline_pairs']} 对相邻两拍的 PSNR 中位数 {p['baseline_db']:.2f} 分贝（最低 {p['baseline_min_db']:.2f}，"
        f"最高 {p['baseline_max_db']:.2f}）",
        f"低了 {p['drop_db']:.2f} 分贝",
        f"`pose_delta_deg` 是 {p['catchup_delta_prev_deg']:.3f} 度",
        f"只回落 {p['catchup_delta_prev_deg']:.1f} 度",
        f"低了 {p['drop_db']:.0f} 分贝",
    )
    for n in numbers:
        need(f"RESULTS.md 里「{n}」", n in results)
    q = summary["pose_delta_deg"]["turn"]
    need("转向那一段的 pose_delta_deg 从 p50 到最大都是 20.00", q["p50"] == q["max"] == 20.0 and q["n"] == t["catchup"] - t["rise"] + 1)
    need("RESULTS.md 里写了那一段的 pose_delta_deg", "p50 到最大都是 20.00 度" in results and "没有钳制" in results and summary["warp"]["clamped_beats"] == 0)
    lines = read("control/summary_lines.txt")
    m = re.search(r"每张 PNG 中位数 ([\d.]+) 毫秒（4 个线程一起写），攒着没写的到了上限 (\d+) 次", lines)
    need("阴性对照的渲染器汇总里有留图那一句", m is not None)
    if m:
        need("阴性对照 0 次等到上限", m[2] == "0")
        need(f"阴性对照每张 PNG {m[1]} 毫秒写进了 RESULTS.md", f"每张 PNG 中位数 {m[1]} 毫秒" in results)
    need("阴性对照 60.0 帧/秒、欠载 1 次", "平均 60.0 帧/秒" in lines and "欠载 1，欠载重复 13" in lines)
    with open(os.path.join(HERE, "control", "turn", "client_frames.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    rep = [i for i, r in enumerate(rows) if r["repeated"] == "1"]
    need(f"阴性对照的欠载在第 {rep[0]} 到 {rep[-1]} 拍，留图以前", rows[rep[0]]["frame_id"] and rep[-1] < 200)
    need(f"RESULTS.md 里写了那一遍欠载的拍「第 {rep[0]} 到 {rep[-1]} 拍」", f"第 {rep[0]} 到 {rep[-1]} 拍" in results)
    with open(os.path.join(HERE, "control", "turn", "client_session.csv"), newline="") as f:
        need(f"阴性对照的构建号是 {BUILD}", list(csv.DictReader(f))[0]["client_build"] == BUILD)
    sheet = open(os.path.join(HERE, "control", "catchup_000367.png"), "rb").read(24)
    need("拼图是 832x464 的三张并排（加两道 8 像素的缝）", struct.unpack(">II", sheet[16:24]) == (3 * 832 + 16, 464))
    need("逐拍的 PSNR 表是 221 行（表头加 220 对）", sum(1 for _ in open(os.path.join(HERE, "control", "psnr.csv"))) == 221)

    # 6. 全量测试和自检
    tests = read(f"tests_{BUILD}.txt")
    need("ctest 14 个全过", "100% tests passed out of 14" in tests)
    total = re.search(r"Total Test time \(real\) =\s+([\d.]+) sec", tests)
    need("ctest 的总用时在输出里", total is not None)
    if total:
        need(f"ctest 总用时 {total.group(1)} 秒写进了 RESULTS.md", f"一共 {total.group(1)} 秒" in results)
    m = re.search(r"Ran (\d+) tests in ([\d.]+)s", tests)
    need("Python 69 条全过", m is not None and m.group(1) == "69" and "python tests exit 0" in tests)
    if m:
        need(f"Python {m.group(1)} 条、{m.group(2)} 秒写进了 RESULTS.md", f"{m.group(1)} 条全过，{m.group(2)} 秒" in results)
    for label, pattern, text in (("逐拍留图", r"\[PASS\] beatdump: (\d+) checks", "单元测试 {} 项"),
                                 ("前景的 GPU 测试", r"\[PASS\] foreground: (\d+) checks", "GPU 测试 {} 项"),
                                 ("游戏状态", r"\[PASS\] game: (\d+) checks", "游戏状态 {} 项全过")):
        m = re.search(pattern, tests)
        need(f"{label}的单元测试全过", m is not None)
        if m:
            need(f"{label}的 {m.group(1)} 项写进了 RESULTS.md", text.format(m.group(1)) in results)
    m1 = re.search(r"合规的模型：合规：判定 合规，接上那一拍 ([\d.]+) 分贝，基线 ([\d.]+) 分贝，低 ([\d.]+) 分贝", tests)
    m2 = re.search(r"不合规的模型：不合规：判定 不合规，接上那一拍 ([\d.]+) 分贝，基线 ([\d.]+) 分贝，低 ([\d.]+) 分贝", tests)
    if m1 and m2:
        need("合规的自检三个数写进了 RESULTS.md",
             f"低 {float(m1[3]):.2f} 分贝（接上那一拍 {m1[1]} 分贝，基线 {m1[2]}）" in results)
        need("不合规的自检写进了 RESULTS.md", f"低 {float(m2[3]):.2f} 分贝，判不合规" in results)
    need("没接上的自检在", "没接上：没接上：判定 没接上" in tests and "[PASS] analyze_turn 自检" in tests and "selftest exit 0" in tests)

    # 7. PNG 的基准：每个级别三遍的中位数
    levels = {}
    for level, a, b, c in re.findall(r"^级别 (\d)：\d+ 字节，([\d.]+) / ([\d.]+) / ([\d.]+) 毫秒$", read("png_bench.txt"), re.M):
        levels[int(level)] = statistics.median(float(x) for x in (a, b, c))
    need("PNG 的基准量了 1 到 4、6、8 六个级别", sorted(levels) == [1, 2, 3, 4, 6, 8])
    need("PNG 的基准：级别 8 的中位数写进了 RESULTS.md", f"默认的级别 8 是 {levels[8]:.1f} 毫秒" in results)
    need("PNG 的基准：级别 1 的中位数写进了 RESULTS.md", f"最低的级别 1 是 {levels[1]:.1f} 毫秒" in results)
    need("PNG 的基准：输入是 C1 的真帧截图", "images/replay_lake.png" in read("png_bench.txt") and "832 x 464" in read("png_bench.txt"))

    for what in missing:
        print("MISSING:", what)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
