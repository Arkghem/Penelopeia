#!/usr/bin/env python3
"""核对 2026-12-15_C21_dissolve/RESULTS.md 里的数。

    python3 check_numbers.py              核一遍，最后一行应是 MISSING: 0
    python3 check_numbers.py --selftest   自检：把正文里的数、原始记录里的数逐个改坏，每一次核对都要报出来

核这些：构建号（build.txt、两份测试记录的抬头、每一份会话的 CSV）；逐像素的测试（两个运行时的项数、验证层的条数、带数的行
逐字在正文、留下来的比例对解析的在 2 个百分点以内）；老路的测试和端到端的结论行；剪影里丢掉的比例（coverage.txt 的每一行
自己算得上：部分除以整体、各部分之和；summary.md 的那几行从 txt 重拼，又逐字在正文）；相邻两拍（seq.txt，同上；同一张神经
帧的两拍里丢掉的决定不变、换了神经帧才变）；节拍的表（summary.md 的每一行逐字在正文，表里的数从 ab/、big/ 的
client_session.csv 重算；判据 2 的结论和表对得上）；截图的会话和日志；图在；机器状态里的数在正文；正文里点名的提交都在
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
BUILD = "1a9dfdb"            # build.txt、测试记录的抬头：提交以后 git describe 的结果
CSV_BUILD = "ad3ef94-dirty"  # 会话的 CSV 里的 client_build：二进制是 17:41 编的，那时 C21 的改动还没提交
RUNS = ("off_1", "on_1", "off_2", "on_2", "off_3", "on_3")
BIG = ("off_1664", "on_1664")
SHOTS = {"hover_45": ("0.50", "留图：第 45 到 45 拍，写了 3 张"),
         "body_hover_45": ("0.50", "留图：第 45 到 45 拍，写了 3 张"),
         "turn_936": ("0.50", "留图：第 936 到 936 拍，写了 3 张"),
         "card_hover_45": ("0.50", "留图：第 45 到 45 拍，写了 3 张")}
STRENGTH = {"s025": "0.25", "s075": "0.75", "s100": "1.00"}
IMAGES = ("hover_45_pair.jpg", "hover_45.jpg", "body_hover_45_pair.jpg", "turn_936_pair.jpg", "turn_936.jpg",
          "card_hover_45_pair.jpg", "strengths.jpg")
KEYS = ("fps_mean", "frame_ms_p50", "frame_ms_p95", "underruns", "gpu_upload_ms_p50", "gpu_scene_ms_p50", "gpu_motion_ms_p50",
        "gpu_bloom_ms_p50", "gpu_composite_ms_p50", "gpu_frame_ms_p50")
COLUMNS = ("gpu_upload_ms_p50", "gpu_scene_ms_p50", "gpu_motion_ms_p50", "gpu_bloom_ms_p50", "gpu_composite_ms_p50",
           "gpu_frame_ms_p50")
BAND_PX = 4
MEASURED = ("CPU：", "斜 60 度", "桨叶：", "换一张神经帧", "颗粒：")
# 自检里在正文上做的改动：(原句, 改坏的句子)。第一组改一处，第二组把所有的都改掉
SELFTEST_TEXT = [
    ("留下来的 2232（0.9474）", "留下来的 2233（0.9474）"),
    ("剪影 15299 个像素，丢掉的 1567 个", "剪影 15299 个像素，丢掉的 1568 个"),
    ("六遍的帧率 57.25 到 59.96", "六遍的帧率 57.25 到 59.97"),
    ("第一遍（17:46 开始，`timing_attempt1.txt`）六遍的帧率 59.22 到 59.99", "第一遍（17:46 开始，`timing_attempt1.txt`）六遍的帧率 59.22 到 59.98"),
    ("**判据 2 按原文不过**", "**判据 2 按原文过**"),
    ("负载 7.02、7.00、6.03", "负载 7.02、7.00、6.04"),
    ("`WindowServer` 80.2%", "`WindowServer` 80.3%"),
    ("`steam_osx` 66.9%", "`steam_osx` 66.8%"),
    ("Python 共 86 条", "Python 共 87 条"),
    ("ctest 18 个", "ctest 19 个"),
    ("MoltenVK 上 `warp 42`", "MoltenVK 上 `warp 43`"),
    ("剪影里 24.4% 的像素归不进任何一类", "剪影里 24.5% 的像素归不进任何一类"),
    ("那一圈 9.6%、里面 0.6%，溶解集中在轮廓上", "那一圈 9.6%、里面 0.7%，溶解集中在轮廓上"),
    ("只看机体 6.3%。", "只看机体 6.4%。"),
    ("场景通道 p50 0.7005 毫秒、帧率 57.81", "场景通道 p50 0.7005 毫秒、帧率 57.82"),
    ("`off_1664`）帧率 59.82", "`off_1664`）帧率 59.83"),
]
SELFTEST_TEXT_ALL = [
    ("`1a9dfdb`", "`1a9dfdc`"),
    ("`[PASS] dissolve: 29 checks`", "`[PASS] dissolve: 30 checks`"),
]


def read(root, name):
    with open(os.path.join(root, name), encoding="utf-8") as f:
        return f.read()


def session(root, *parts):
    with open(os.path.join(root, *parts, "client_session.csv"), newline="") as f:
        return list(csv.DictReader(f))[0]


def table_row(name, s):
    """和 analyze.py 的 table_row() 同一个拼法。"""
    note = "帧率不到 59.98 或者有欠载" if (float(s["fps_mean"]) < 59.98 or s["underruns"] != "0") else ""
    cells = [name, s["fps_mean"], f"{s['frame_ms_p50']} / {s['frame_ms_p95']}", s["underruns"]] + \
        [s[k] if s[k] else "—" for k in COLUMNS] + [note]
    return "| " + " | ".join(str(c) for c in cells) + " |"


def lo_hi(values, digits=3):
    values = [v for v in values if v == v]
    return f"{min(values):.{digits}f} 到 {max(values):.{digits}f}" if min(values) != max(values) else f"{values[0]:.{digits}f}"


def parse_coverage(root):
    """coverage.txt：名字 剪影 丢掉 留下 其余 | 轮廓带 丢掉 | 里面 丢掉 | 颗粒平均 最大 | 剪影以外变了"""
    rows = {}
    with open(os.path.join(root, "coverage.txt"), encoding="utf-8") as f:
        next(f)
        for line in f:
            if not line.strip():
                continue
            head, band, inner, grain, outside = line.split("|")
            t = head.split()      # 名字 剪影 N 丢掉 N 留下 N 其余 N
            rows[t[0]] = {
                "silhouette": int(t[2]), "discarded": int(t[4]), "kept": int(t[6]), "other": int(t[8]),
                "band": int(band.split()[1]), "band_discarded": int(band.split()[3]),
                "inner": int(inner.split()[1]), "inner_discarded": int(inner.split()[3]),
                "grain_mean": float(grain.split()[1]), "grain_max": int(grain.split()[3]),   # 颗粒平均 N 最大 N
                "outside": int(outside.split()[-1]),
            }
    return rows


def coverage_bullet(name, c):
    pct = lambda part, whole: 100.0 * part / whole if whole else float("nan")   # noqa: E731
    return (f"- **{name}**：剪影 {c['silhouette']} 个像素，丢掉的 {c['discarded']} 个（{pct(c['discarded'], c['silhouette']):.1f}%），"
            f"留下来的 {c['kept']} 个，其余 {c['other']} 个（{pct(c['other'], c['silhouette']):.1f}%）。"
            f"离轮廓不到 {BAND_PX} 个像素的那一圈（{c['band']} 个像素）丢掉 {pct(c['band_discarded'], c['band']):.1f}%，"
            f"里面（{c['inner']} 个像素）丢掉 {pct(c['inner_discarded'], c['inner']):.1f}%。"
            f"留下来的像素上颗粒的幅度平均 {c['grain_mean']:.2f} 个灰阶、最大 {c['grain_max']}；"
            f"剪影以外开着和不做溶解的差了 {c['outside']} 个像素。")


def parse_seq(root):
    """seq.txt 的每一行：前一拍 后一拍 同一张神经帧 机身不动的像素 机身里上屏的两张差 2 个灰阶以上 丢掉的前一拍 丢掉的后一拍
    两拍丢掉的不一样 其中在机身上。"""
    rows = []
    with open(os.path.join(root, "seq.txt"), encoding="utf-8") as f:
        next(f)
        for line in f:
            if not line.strip():
                continue
            t = line.split()
            rows.append((int(t[0]), int(t[1]), t[2] == "1", int(t[3]), int(t[4]), int(t[5]), int(t[6]), int(t[7]), int(t[8])))
    return rows


def seq_bullets(rows):
    """和 analyze.py 的 seq_bullets() 同一个拼法。"""
    if not rows:
        return []
    same = [r for r in rows if r[2]]
    changed = [r for r in rows if not r[2]]

    def span(items, i):
        return lo_hi([r[i] for r in items], 0)

    out = [f"- {len(rows)} 对相邻的拍，其中 {len(same)} 对放着同一张神经帧、{len(changed)} 对换了神经帧。"]
    per_beat = [v for r in rows for v in (r[5], r[6])]
    out.append(f"- 丢掉的片元（上屏的那张和同一拍的背景差不到 3 个灰阶的剪影像素）：每一拍丢掉 {min(per_beat)} 到 {max(per_beat)} 个。"
               f"同一张神经帧的 {len(same)} 对里，两拍丢掉的不一样的有 {span(same, 7)} 个，落在机身不动的像素上的 "
               f"{span(same, 8)} 个（其余在桨上，桨每一拍都在转）；换了神经帧的 {len(changed)} 对里不一样的有 {span(changed, 7)} 个，"
               f"落在机身不动的像素上的 {span(changed, 8)} 个。")
    out.append(f"- 机身不动的像素（两拍不做溶解的那张逐字节相同）上，上屏的两张差 2 个灰阶以上的：同一张神经帧的 {len(same)} 对里 "
               f"{span(same, 4)} 个（每对 {span(same, 3)} 个像素里），换了神经帧的 {len(changed)} 对里 {span(changed, 4)} 个"
               f"（每对 {span(changed, 3)} 个像素里）。差 1 个灰阶的不算：解算的光照在两次神经帧之间还在平滑，颗粒把亮度乘过了舍入的边界。")
    return out


def run(root, text, with_images=True):
    missing = []

    def need(what, ok):
        if not ok:
            missing.append(what)

    # ---- 构建号 ----
    need(f"build.txt 是 {BUILD}", read(root, "build.txt").strip().endswith(BUILD))
    need(f"构建号 {BUILD} 在正文", BUILD in text)
    need(f"正文写了会话的 CSV 里的构建号 {CSV_BUILD}（二进制是提交以前编的）", CSV_BUILD in text)
    for name in ("dissolve_test.txt", "old_path.txt"):
        need(f"{name} 的抬头是 {BUILD}", any(line.startswith(f"# 构建：{BUILD}") for line in read(root, name).splitlines()[:4]))

    # ---- 逐像素的测试 ----
    test = read(root, "dissolve_test.txt")
    mv, _, kk = test.partition("# KosmicKrisp")
    need("dissolve_test.txt 有两个运行时的两段", bool(mv.strip()) and bool(kk.strip()))
    need("MoltenVK 29 项", "[PASS] dissolve: 29 checks" in mv and "`[PASS] dissolve: 29 checks`" in text)
    need("KosmicKrisp 29 项，正文的表里两格都写了", "[PASS] dissolve: 29 checks" in kk and text.count("`[PASS] dissolve: 29 checks`") == 2)
    need("两段的验证层都是 0 条", mv.count("验证层的消息：0 条") == 1 and kk.count("验证层的消息：0 条") == 1)
    measured = [line for line in mv.splitlines() if line.startswith(MEASURED)]
    need("MoltenVK 那一段有 5 行带数的行", len(measured) == 5)
    for line in measured:
        need(f"带数的行「{line[:22]}」逐字在正文", line in text)
        need(f"KosmicKrisp 那一段也有同一行「{line[:22]}」", line in kk.splitlines())
    m = re.search(r"斜 60 度的板：(\d+) 个像素，留下来的 (\d+)（([\d.]+)），解析的 ([\d.]+)，噪声取均值的 ([\d.]+)；逐像素和 CPU 不同的 (\d+) 个", mv)
    if m is not None:
        kept, analytic, mean_noise, mismatch = float(m.group(3)), float(m.group(4)), float(m.group(5)), int(m.group(6))
        need("斜 60 度的板留下来的比例对解析的差不到 2 个百分点", abs(kept - analytic) < 0.02 and abs(kept - mean_noise) < 0.02)
        need("斜 60 度的板逐像素和 CPU 不同的不到 0.1%", mismatch < 0.001 * int(m.group(1)))
        need("留下来的个数和比例对得上", abs(int(m.group(2)) / int(m.group(1)) - kept) < 0.0001)
    else:
        need("dissolve_test.txt 里有斜 60 度的板那一行", False)
    m = re.search(r"桨叶：(\d+) 个像素，留下来的 (\d+)（([\d.]+)），解析的 ([\d.]+)；逐像素和 CPU 不同的 (\d+) 个", mv)
    if m is not None:
        need("桨叶留下来的比例对解析的差不到 2 个百分点、逐像素不同的不到 0.1%",
             abs(float(m.group(3)) - float(m.group(4))) < 0.02 and int(m.group(5)) < 0.001 * int(m.group(1)))
    else:
        need("dissolve_test.txt 里有桨叶那一行", False)

    # ---- 老路和端到端 ----
    old = read(root, "old_path.txt")
    for token in ("[PASS] warp: 42 checks", "383 项检查，0 项失败", "[PASS] drone: 71 checks", "[PASS] post: 53 checks",
                  "[PASS] motion: 27 checks", "[PASS] camera: 1237 checks", "[PASS] flight: 104 checks",
                  "[PASS] lighting: 82 checks", "[PASS] warp: 37 checks", "[PASS] drone: 69 checks", "[PASS] post: 48 checks",
                  "[PASS] motion: 25 checks"):
        need(f"old_path.txt 里有「{token}」", token in old)
    need("old_path.txt 里的验证层都是 0 条",
         all(line.endswith("验证层的消息 0 条") for line in old.splitlines() if line.startswith("penelopeia_")))
    for token in ("warp 42", "gpu_timer 383", "drone 71", "post 53", "motion 27", "warp 37", "drone 69", "post 48",
                  "motion 25", "camera 1237", "flight 104", "lighting 82"):
        need(f"正文提到老路的「{token}」", token in text)
    for name in ("e2e_moltenvk.txt", "e2e_kosmickrisp.txt"):
        e2e = read(root, name)
        need(f"{name} 是 16 条全过", "Ran 16 tests" in e2e and e2e.rstrip().endswith("OK") and "FAILED" not in e2e)
        need(f"正文提及 {name}", name in text)
    need("正文写了端到端 16 条", "`Ran 16 tests`" in text)
    source = open(os.path.join(ROOT, "mock", "test_flight_play.py"), encoding="utf-8").read()
    for token in ("def test_dissolve_columns", "def test_dump_ab_dissolve", "def test_dump_ab_bg"):
        need(f"test_flight_play.py 里有 {token}", token in source and token[4:] in text)
    tests = 0
    for name in sorted(os.listdir(os.path.join(ROOT, "mock"))):
        if name.startswith("test_") and name.endswith(".py"):
            with open(os.path.join(ROOT, "mock", name), encoding="utf-8") as f:
                tests += len(re.findall(r"^\s+(?:async\s+)?def test_\w+\(", f.read(), flags=re.M))
    need(f"mock/ 里按 def test_ 数是 86 条（正文写了「Python 共 86 条」），数到 {tests}",
         tests == 86 and "Python 共 86 条" in text)
    ctest = "/opt/homebrew/bin/ctest"
    build_dir = os.path.join(ROOT, "renderer", "build")
    if os.path.exists(ctest) and os.path.isdir(build_dir):
        listing = subprocess.run([ctest, "--test-dir", build_dir, "-N"], capture_output=True, text=True).stdout
        total = re.search(r"Total Tests: (\d+)", listing)
        need("ctest 里是 18 个（正文写了「ctest 18 个」）", total is not None and total.group(1) == "18" and "ctest 18 个" in text)

    # ---- 剪影里丢掉的比例 ----
    summary = read(root, "summary.md")
    coverage = parse_coverage(root)
    need(f"coverage.txt 有 {len(SHOTS)} 行", len(coverage) == len(SHOTS))
    for name, c in coverage.items():
        parts = c["discarded"] + c["kept"] + c["other"]
        # 既像丢掉又像留下的像素（模糊的边上）同时算在两类里，所以和不会比剪影小，多出来的很少
        need(f"{name}：丢掉、留下、其余之和不小于剪影、多出来的不到 0.5%", 0 <= parts - c["silhouette"] < 0.005 * c["silhouette"])
        need(f"{name}：轮廓带和里面之和等于剪影", c["band"] + c["inner"] == c["silhouette"])
        need(f"{name}：轮廓带和里面丢掉的和等于整体", c["band_discarded"] + c["inner_discarded"] == c["discarded"])
        bullet = coverage_bullet(name, c)
        need(f"summary.md 里 {name} 的那一行和 coverage.txt 重算的一样", bullet in summary.splitlines())
        need(f"正文里 {name} 的那一行和 summary.md 的一样", bullet in text.splitlines())
        pct = 100.0 * c["discarded"] / c["silhouette"]
        need(f"正文写了 {name} 丢掉的比例 {pct:.1f}%", f"{pct:.1f}%" in text)
    body = coverage.get("body_hover_45")
    if body is not None:
        band = 100.0 * body["band_discarded"] / body["band"]
        inner = 100.0 * body["inner_discarded"] / body["inner"]
        need(f"正文写了只看机体时轮廓带丢掉 {band:.1f}%、里面 {inner:.1f}%",
             f"那一圈 {band:.1f}%、里面 {inner:.1f}%" in text and f"是 {band:.1f}% 对 {inner:.1f}%" in text)
        need("只看机体时里面丢掉的不到 2%，轮廓带丢掉的比里面多", inner < 2.0 and band > inner)
    hover = coverage.get("hover_45")
    if hover is not None:
        need(f"正文写了悬停时颗粒的平均幅度 {hover['grain_mean']:.2f}", f"{hover['grain_mean']:.2f}" in text)
        if body is not None:
            whole, body_only = 100.0 * hover["discarded"] / hover["silhouette"], 100.0 * body["discarded"] / body["silhouette"]
            need(f"正文写了重跑和第一遍对得上的那一句（悬停 {whole:.1f}%、只看机体 {body_only:.1f}%）",
                 f"悬停时剪影里丢掉 {whole:.1f}%、只看机体 {body_only:.1f}%" in text)
            need("正文写了悬停时带桨和桨盘的比例和只看机体的比例",
                 f"带桨和桨盘丢掉 {whole:.1f}%" in text and f"只看机体（`--no-props`，`images/body_hover_45_pair.jpg`）丢掉 {body_only:.1f}%" in text)

    # ---- 相邻的两拍 ----
    seq = parse_seq(root)
    need("seq.txt 有 23 对以上", len(seq) >= 23)
    for line in seq_bullets(seq):
        need(f"summary.md 里相邻两拍的这一行和 seq.txt 重算的一样：{line[:30]}", line in summary.splitlines())
    same = [r for r in seq if r[2]]
    changed = [r for r in seq if not r[2]]
    for line in seq_bullets(seq):
        need(f"正文里相邻两拍的这一行和 summary.md 的一样：{line[:30]}", line in text.splitlines())
    if same and changed:
        # 同一张神经帧：机身上丢掉的决定不变、亮度差 2 个灰阶以上的很少；换了神经帧：丢掉的换了一批
        need("同一张神经帧的每一对里，机身上两拍丢掉的不一样的不超过 1 个", all(r[8] <= 1 for r in same))
        need("同一张神经帧的每一对里，机身上差 2 个灰阶以上的不超过 10 个", all(r[4] <= 10 for r in same))
        need("换了神经帧的每一对里，机身上两拍丢掉的不一样的超过 100 个", all(r[8] > 100 for r in changed))
        need("换了神经帧的每一对里，机身上差 2 个灰阶以上的超过 100 个", all(r[4] > 100 for r in changed))
        need("每一拍丢掉的和剪影那一段悬停时的数是同一个量级（1300 到 1900）", all(1300 <= v <= 1900 for r in seq for v in (r[5], r[6])))
        need("正文写了相邻两拍的读法（0 到 1 个、590 到 1445 个）", "0 到 1 个" in text and "590 到 1445 个" in text)

    # ---- 节拍和 1664x928 ----
    table = {}
    for folder, names in (("ab", RUNS), ("big", BIG)):
        for name in names:
            s = session(root, folder, name)
            table[name] = s
            row = table_row(name, s)
            need(f"summary.md 里 {folder}/{name} 的那一行和 CSV 重算的一样", row in summary.splitlines())
            need(f"{folder}/{name} 的那一行逐字在正文", row in text)
            need(f"{folder}/{name} 的构建是 {CSV_BUILD}", s["client_build"] == CSV_BUILD)
            slow = float(s["fps_mean"]) < 59.98 or s["underruns"] != "0"
            need(f"{folder}/{name} 的备注和帧率、欠载对得上", row.endswith("|  |") != slow)
            # 14 秒里去掉预热的 2 秒；帧率不到 60 时拍数按比例少
            need(f"{folder}/{name} 是 14 秒（预热之后 12 秒，拍数等于 12 乘帧率）",
                 abs(float(s["duration_s"]) - 12.0) < 0.05 and abs(int(s["presented_frames"]) - 12.0 * float(s["fps_mean"])) <= 1.0)
            need(f"{folder}/{name} 的 dissolve 对得上", s["dissolve"] == ("0.00" if name.startswith("off") else "0.50"))
    fps = [float(table[n]["fps_mean"]) for n in RUNS]
    need(f"正文写了六遍的帧率 {min(fps):.2f} 到 {max(fps):.2f}", f"{min(fps):.2f} 到 {max(fps):.2f}" in text)
    underruns = sum(int(table[n]["underruns"]) for n in RUNS)
    need(f"正文写了六遍的欠载合计 {underruns}", f"欠载合计 {underruns}" in text)
    need("六遍的欠载合计那两行和 summary.md 的一样", all(l in text.splitlines() for l in summary.splitlines() if l.startswith("- 六遍的帧率")))
    # 判据 2：每一遍都到 59.98 以上、没有欠载才算过；正文里的结论要和表对得上
    passed = all(float(table[n]["fps_mean"]) >= 59.98 and table[n]["underruns"] == "0" for n in list(RUNS) + list(BIG))
    need("正文对判据 2 的结论和表对得上（每一遍都到 59.98 以上、没有欠载才写过）", ("判据 2 按原文不过" in text) != passed)
    need("正文的小节标题和结论都按表写了判据 2 过还是不过",
         (("## 节拍（判据 2 不过" in text) == (not passed)) and (("判据 2 按原文不过" in text) == (not passed)))
    first = read(root, "timing_attempt1.txt")
    m = re.search(r"六遍的帧率 ([\d.]+ 到 [\d.]+)，欠载合计 (\d+)", first)
    need("timing_attempt1.txt 里有第一遍的帧率", m is not None)
    if m is not None:
        need("正文写了第一遍的帧率和欠载", f"六遍的帧率 {m.group(1)}，欠载合计 {m.group(2)}" in text)
    scene = [float(table[n]["gpu_scene_ms_p50"]) for n in RUNS]
    need(f"正文写了场景通道的 GPU 时间 {lo_hi(scene)} 毫秒", f"{lo_hi(scene)} 毫秒" in text)
    on, off = table["on_1664"], table["off_1664"]
    need(f"正文写了 1664x928 上场景通道 p50 {on['gpu_scene_ms_p50']} 毫秒、帧率 {on['fps_mean']}、关着的 {off['fps_mean']}",
         f"场景通道 p50 {on['gpu_scene_ms_p50']} 毫秒、帧率 {on['fps_mean']}" in text and f"帧率 {off['fps_mean']}" in text)
    turn = coverage.get("turn_936")
    if turn is not None:
        other = 100.0 * turn["other"] / turn["silhouette"]
        need(f"正文写了转向那一拍归不进任何一类的 {other:.1f}%", f"{other:.1f}% 的像素归不进任何一类" in text)
    card = coverage.get("card_hover_45")
    if card is not None:
        pct = 100.0 * card["discarded"] / card["silhouette"]
        need(f"正文写了测试卡上丢掉的比例 {pct:.1f}%", f"接近（{pct:.1f}%）" in text)
    if hover is not None and body is not None:
        need(f"正文写了剪影以外的差的像素（悬停 {hover['outside']}、只看机体 {body['outside']}）",
             f"悬停 {hover['outside']} 个、只看机体 {body['outside']} 个" in text)

    # ---- 截图和强度的会话与日志 ----
    for name, (amount, line) in SHOTS.items():
        s = session(root, "shots", name)
        out = read(root, os.path.join("shots", name, "stdout.txt"))
        need(f"shots/{name} 的构建是 {CSV_BUILD}、溶解的强度 {amount}", s["client_build"] == CSV_BUILD and s["dissolve"] == amount)
        need(f"shots/{name} 的日志里有「{line}」", line in out)
    for name, amount in STRENGTH.items():
        s = session(root, "strength", name)
        out = read(root, os.path.join("strength", name, "stdout.txt"))
        need(f"strength/{name} 的构建是 {CSV_BUILD}、溶解的强度 {amount}", s["client_build"] == CSV_BUILD and s["dissolve"] == amount)
        need(f"strength/{name} 的日志里写着重开为 {amount}", f"溶解噪声：开，强度 {amount}" in out)
    with open(os.path.join(root, "dump", "seq", "beats.csv"), newline="") as f:
        beats = list(csv.DictReader(f))
    need("dump/seq 的 beats.csv 每拍三行", len(beats) == 75 and sum(1 for b in beats if b["file"].endswith("_bg.png")) == 25)
    with open(os.path.join(root, "images", "hover.txt"), encoding="utf-8") as f:
        hover_text = f.read()
    for line in hover_text.splitlines():
        if line.startswith(("strengths.jpg", "hover_45（")):
            need(f"hover.txt 的「{line[:24]}」逐字在正文", line in text)

    # ---- 图、机器状态、提交 ----
    if with_images:
        for name in IMAGES:
            path = os.path.join(root, "images", name)
            need(f"images/{name} 存在且是 JPEG", os.path.exists(path) and open(path, "rb").read(3) == b"\xff\xd8\xff")
            need(f"正文提及 {name}", name in text)
    # 机器状态可能有好几份（节拍跑了两遍、按拍停的截图重跑过一份）：每一份的负载和最占 CPU 的两个进程都要在正文里
    states = sorted(n for n in os.listdir(root) if n.startswith("machine_state") and n.endswith(".txt"))
    need("有机器状态", len(states) >= 1)
    for name in states:
        state = read(root, name)
        need(f"正文点名了 {name}", name in text)
        m = re.search(r"load averages: ([\d.]+ [\d.]+ [\d.]+)", state)
        need(f"{name} 的负载照抄进正文", m is not None and "、".join(m.group(1).split()) in text)
        top = {}
        for line in state.splitlines():
            m = re.match(r"\s*\d+\s+([\d.]+)\s+(.*)$", line)
            if m:
                top[m.group(2).strip().split(" (")[0]] = m.group(1)
        for proc in ("WindowServer", "BaiduIM") + (("steam_osx",) if "steam_osx" in top else ()):
            need(f"{name} 里 {proc} 的读数 {top.get(proc)}% 在正文", proc in top and f"{proc}` {top[proc]}%" in text)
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
    failed = 0
    for old, new in SELFTEST_TEXT:
        assert old in text, f"自检要改的那一句不在正文里：{old}"
        got = run(HERE, text.replace(old, new, 1), with_images=False)
        print(f"正文「{old[:24]}」改坏 → 报 {len(got)} 条" + (f"，头一条：{got[0][:50]}" if got else ""))
        failed += not got
    for old, new in SELFTEST_TEXT_ALL:
        assert old in text, f"自检要改的那一句不在正文里：{old}"
        got = run(HERE, text.replace(old, new), with_images=False)
        print(f"正文里「{old[:24]}」全改成别的 → 报 {len(got)} 条" + (f"，头一条：{got[0][:50]}" if got else ""))
        failed += not got
    with tempfile.TemporaryDirectory() as tmp:
        for folder, names in (("ab", RUNS), ("big", BIG), ("shots", SHOTS), ("strength", STRENGTH)):
            for name in names:
                os.makedirs(os.path.join(tmp, folder, name))
                for f in ("client_session.csv", "stdout.txt"):
                    src = os.path.join(HERE, folder, name, f)
                    if os.path.exists(src):
                        shutil.copy(src, os.path.join(tmp, folder, name, f))
        os.makedirs(os.path.join(tmp, "dump", "seq"))
        shutil.copy(os.path.join(HERE, "dump", "seq", "beats.csv"), os.path.join(tmp, "dump", "seq", "beats.csv"))
        os.makedirs(os.path.join(tmp, "images"))
        for f in ("RESULTS.md", "build.txt", "dissolve_test.txt", "old_path.txt", "e2e_moltenvk.txt", "e2e_kosmickrisp.txt",
                  "summary.md", "coverage.txt", "seq.txt", "timing_attempt1.txt"):
            shutil.copy(os.path.join(HERE, f), os.path.join(tmp, f))
        shutil.copy(os.path.join(HERE, "images", "hover.txt"), os.path.join(tmp, "images", "hover.txt"))
        for f in os.listdir(HERE):
            if f.startswith("machine_state"):
                shutil.copy(os.path.join(HERE, f), os.path.join(tmp, f))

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

        first = RUNS[0]
        with open(os.path.join(HERE, "coverage.txt"), encoding="utf-8") as f:
            cov_line = next(l for l in f if l.startswith("hover_45 "))
        with open(os.path.join(HERE, "seq.txt"), encoding="utf-8") as f:
            seq_line = next(l for l in f if l.startswith("40 "))
        assert "1593 1550 71 1" in seq_line and "剪影 15299 丢掉 1567" in cov_line, (seq_line, cov_line)
        fps = session(HERE, "ab", first)["fps_mean"]
        records = [  # (记录, 改法, 恢复的改法, 报出来的那一条里应该有的字)
            (f"ab/{first}/client_session.csv", lambda: set_field(f"ab/{first}/client_session.csv", "fps_mean", "59.90"),
             lambda: set_field(f"ab/{first}/client_session.csv", "fps_mean", fps), "逐字在正文"),
            ("ab/off_2/client_session.csv", lambda: set_field("ab/off_2/client_session.csv", "dissolve", "0.50"),
             lambda: set_field("ab/off_2/client_session.csv", "dissolve", "0.00"), "dissolve 对得上"),
            ("coverage.txt", lambda: rewrite("coverage.txt", "剪影 15299 丢掉 1567", "剪影 15299 丢掉 1568"),
             lambda: rewrite("coverage.txt", "剪影 15299 丢掉 1568", "剪影 15299 丢掉 1567"), "那一行"),
            ("seq.txt", lambda: rewrite("seq.txt", "1593 1550 71 1", "1593 1550 71 2"),      # 机身上丢掉的不一样：1 改成 2
             lambda: rewrite("seq.txt", "1593 1550 71 2", "1593 1550 71 1"), "不超过 1 个"),
            ("dissolve_test.txt", lambda: rewrite("dissolve_test.txt", "[PASS] dissolve: 29 checks", "[PASS] dissolve: 29 check"),
             lambda: rewrite("dissolve_test.txt", "[PASS] dissolve: 29 check", "[PASS] dissolve: 29 checks"), "29 项"),
            ("images/hover.txt", lambda: rewrite("images/hover.txt", "上屏的神经帧 8:8", "上屏的神经帧 8:9"),
             lambda: rewrite("images/hover.txt", "上屏的神经帧 8:9", "上屏的神经帧 8:8"), "逐字在正文"),
        ]
        for name, change, restore, expect in records:
            change()
            got = run(tmp, text, with_images=False)
            hit = any(expect in item for item in got)
            print(f"记录 {name} 改坏一个数 → " + ("报出来了" if hit else f"没有报出来（要有的字：{expect}）"))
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
