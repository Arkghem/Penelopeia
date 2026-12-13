#!/usr/bin/env python3
"""把 RESULTS.md 里的数对着同目录的原始记录逐个核对。最后一行应是 MISSING: 0。

用法：python3 check_numbers.py
核这些：几何的表（clamp_tradeoff.py --section geometry）和 18 遍真模型转向的账（--section tradeoff）现算一遍，逐字都在
RESULTS.md 里；渲染器实际画的那一条（band_check.py，只用进了 git 的 JPEG 和 CSV 重量）的表逐字在；结论里的几句
（尺子和解析差多少、10 度占多少、20 度的甩一下从 15 压到 10 的账、和模型差多少、分组的账）现算；五个钳制值的会话
（构建号、帧率、欠载、内参的来源）；三个量具的自检；图在；机器状态里记了构建号。纯文字的改动不归它管。
"""
import csv
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
G3 = os.path.join(ROOT, "data", "metrics", "2026-12-13_G3")
C15 = os.path.join(ROOT, "data", "metrics", "2026-12-14_C15_frame_pose")
BUILD = "3071ce2"
CLAMPS = ("5", "8", "10", "15", "25")
sys.path.insert(0, HERE)
import band_check as bc  # noqa: E402
import clamp_tradeoff as ct  # noqa: E402

missing = []


def need(what, ok):
    if not ok:
        missing.append(what)


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def runs():
    return sorted(glob.glob(os.path.join(C15, "turn_*"))) + sorted(glob.glob(os.path.join(G3, "turn_*")))


def px(fraction, axis):
    return fraction * (ct.WIDTH if axis == "yaw" else ct.HEIGHT)


def facts():
    """RESULTS.md 里要原样有的句子和数，都从量具现算。"""
    out = {}
    # 判据 1：尺子的一整条比解析式宽多少像素（2 度到 40 度；60 度俯仰整幅都出画，不算）
    gaps = {"yaw": [], "pitch": []}
    for deg in ct.ANGLES:
        if deg > 40.0:
            continue
        for axis in gaps:
            gaps[axis].append(px(ct.streak(deg, axis)[0], axis) - ct.analytic_band(deg, axis))
    out["尺子和解析"] = "一整条比解析式宽：偏航 %.1f 到 %.1f 像素，俯仰 %.1f 到 %.1f 像素（2 度到 40 度）" % (
        min(gaps["yaw"]), max(gaps["yaw"]), min(gaps["pitch"]), max(gaps["pitch"]))
    # 判据 2：10 度
    yaw, pitch = ct.streak(10.0, "yaw"), ct.streak(10.0, "pitch")
    out["10 度"] = "10 度时偏航右边一整条是宽的 %.1f%%（%.0f 列），俯仰下面一整条是高的 %.1f%%（%.0f 列）；整幅在画面之外的，尺子 %.1f%%、%.1f%%，解析 %.2f%%、%.2f%%" % (
        100.0 * yaw[0], px(yaw[0], "yaw"), 100.0 * pitch[0], px(pitch[0], "pitch"),
        100.0 * yaw[1], 100.0 * pitch[1], 100.0 * ct.analytic_total(10.0, "yaw"), 100.0 * ct.analytic_total(10.0, "pitch"))

    # 判据 3：账。右转 20 度的 6 遍是 C15 的 a、b、c 各开和关；另外三组各两遍
    loaded = [ct.load_beats(d) for d in runs()]
    groups = {"右转 20 度": ("turn_a_off", "turn_a_on", "turn_b_off", "turn_b_on", "turn_c_off", "turn_c_on"),
              "左转 40 度": ("turn_l40_off", "turn_l40_on"), "右转 60 度": ("turn_r60_off", "turn_r60_on"),
              "俯仰 15 度": ("turn_p_off", "turn_p_on")}
    by = {name: (axis, beats) for name, axis, beats in loaded}
    rng = lambda names, clamp, key: [ct.tradeoff(by[n][1], clamp, by[n][0])[key] for n in names]

    def span(values, fmt="%.1f"):
        """范围“小 到 大”；都一样时只写一个。"""
        lo, hi = fmt % min(values), fmt % max(values)
        return lo if lo == hi else lo + " 到 " + hi

    def dash(values, fmt):
        """范围“小–大”；都一样时只写一个。"""
        lo, hi = fmt % min(values), fmt % max(values)
        return lo if lo == hi else lo + "–" + hi

    s15, s10 = rng(groups["右转 20 度"], 15.0, "streak_s"), rng(groups["右转 20 度"], 10.0, "streak_s")
    d15, d10 = rng(groups["右转 20 度"], 15.0, "deficit_s"), rng(groups["右转 20 度"], 10.0, "deficit_s")
    t15, t10 = rng(groups["右转 20 度"], 15.0, "clamped_s"), rng(groups["右转 20 度"], 10.0, "clamped_s")
    less = [100.0 * (1.0 - b / a) for a, b in zip(s15, s10)]
    more = [b / a for a, b in zip(d15, d10)]
    out["20 度的账"] = ("右转 20 度的 %d 遍，钳制从 15 压到 10：条纹从 %s %%·秒降到 %s（每遍少 %s%%），"
                   "欠转从 %s 度·秒涨到 %s（%s 倍），欠转的时间从 %s 秒变成 %s 秒") % (
        len(s15), span(s15, "%.0f"), span(s10, "%.0f"), span(less, "%.0f"), span(d15), span(d10), span(more),
        span(t15, "%.2f"), span(t10, "%.2f"))
    out["分组的账"] = []                  # 每组一行的格子；表头写在 RESULTS.md 里
    for label, names in groups.items():
        cells = [label, "、".join(n[5:] for n in names)]
        for clamp in (5.0, 10.0, 15.0, 25.0):
            s, d, tt = (rng(names, clamp, "streak_s"), rng(names, clamp, "deficit_s"), rng(names, clamp, "clamped_s"))
            cells.append("%s / %s / %s" % (dash(s, "%.0f"), dash(d, "%.1f"), dash(tt, "%.2f")))
        out["分组的账"].append(cells)

    # 渲染器实际画的（band_check，只用进了 git 的东西）
    band = bc.run(None)
    v = lambda key: [band[c][key] for c in CLAMPS]
    strip = lambda s: s.rstrip("0").rstrip(".") if "." in s else s
    out["和模型差"] = "画面里差 %s 灰阶、条里 %s，不钳、绕回的对照 %s" % (
        span(v("inside_db")), span(v("band_db")), span(v("wrap_db"), "%.0f"))
    out["条宽"] = "条宽 %s 列（宽的 %s），尺子宽 %s 列，解析窄 %s 列" % (
        "、".join(str(x) for x in v("px")), "、".join("%.1f%%" % (100.0 * band[c]["px"] / ct.WIDTH) for c in CLAMPS),
        span([band[c]["ruler_px"] - band[c]["px"] for c in CLAMPS]).replace(".0", ""),
        span([band[c]["px"] - band[c]["analytic_px"] for c in CLAMPS]))
    # 别的场景的相机视场窄一点（HELLO 带来的内参，protocol/PROTOCOL.md），10 度的条占宽多少：同一条模型
    out["别的场景"] = "10 度的条占宽：" + "，".join(
        "%s %.1f%%" % (label, 100.0 * (ct.WIDTH - bc.band_start(10.0, (fx, fx, 415.777863, 231.785187))) / ct.WIDTH)
        for label, fx in (("湖和长城", 415.529785), ("巨石阵", 476.908997), ("城堡、小巷、龙", 502.911591)))
    # 五个钳制值的会话：构建号、帧率、欠载、钳到上限的拍（渲染器退出的汇总行）
    import re
    sessions, clamped = [], []
    for c in CLAMPS:
        with open(os.path.join(HERE, "turn_c%s" % c, "client_session.csv"), newline="") as f:
            sessions.append(list(csv.DictReader(f))[0])
        with open(os.path.join(HERE, "jobs", "turn_c%s.log" % c), encoding="utf-8") as f:
            clamped.append(int(re.search(r"钳到上限 (\d+) 拍", f.read()).group(1)))
    out["会话"] = "五个钳制值各一遍：构建都是 %s，帧率 %s，欠载 %s，重投影钳到上限的拍依次是 %s" % (
        "、".join(sorted({s["client_build"] for s in sessions})), span([float(s["fps_mean"]) for s in sessions], "%.2f"),
        span([int(s["underruns"]) for s in sessions], "%d"), "、".join(str(x) for x in clamped))
    out["会话表"] = [                   # 每个钳制值一行的格子；表头写在 RESULTS.md 里
        ["%s°" % c, "`%s`" % s["client_build"], s["fps_mean"], s["playback_fps_p50"], s["underruns"], s["dropped_frames_client"], str(k)]
        for c, s, k in zip(CLAMPS, sessions, clamped)]
    return out, band, [ct.load_beats(d) for d in runs()]


def main():
    results = read("RESULTS.md")
    geometry = subprocess.run([sys.executable, os.path.join(HERE, "clamp_tradeoff.py"), "--section", "geometry"],
                              capture_output=True, text=True, check=True).stdout.splitlines()
    need("几何的表有内容", len(geometry) >= 10)
    for line in geometry:
        need(f"几何的表的「{line[:40]}…」", line in results)

    out, band, loaded = facts()
    trade = ct.section_tradeoff([d for d in runs()])
    need("账的表有内容", len(trade) >= 40)
    for line in trade:
        need(f"账的表的「{line[:40]}…」", line in results)
    for line in bc.table(band):
        need(f"band_check 的表的「{line[:40]}…」", line in results)
    for what, text in out.items():
        if isinstance(text, str):
            need(f"RESULTS.md 里有「{text}」（{what}）", text in results)
        else:                           # 表：每一行都要原样在
            for cells in text:
                need(f"RESULTS.md 里有一行「{' | '.join(cells[:3])}」", "| " + " | ".join(cells) + " |" in results)

    # 五个钳制值的会话
    for c in CLAMPS:
        with open(os.path.join(HERE, "turn_c%s" % c, "client_session.csv"), newline="") as f:
            s = list(csv.DictReader(f))[0]
        need(f"turn_c{c} 的构建号是 {BUILD}", s["client_build"] == BUILD)
        need(f"turn_c{c} 的帧率到 60（{s['fps_mean']}）", 59.9 <= float(s["fps_mean"]) <= 60.05)
        need(f"turn_c{c} 不欠载", int(s["underruns"]) == 0)
        need(f"turn_c{c} 的 warp_max_deg 是 {c}（{s['warp_max_deg']}）", float(s["warp_max_deg"]) == float(c))
        need(f"turn_c{c} 的内参来自 HELLO", s["intrinsics_from"] == "来自 HELLO（场景自己的）")
    need("RESULTS.md 里写了构建号", f"`{BUILD}`" in results)

    # 量具的自检
    for tool in ("clamp_tradeoff.py", "band_check.py"):
        proc = subprocess.run([sys.executable, os.path.join(HERE, tool), "--selftest"], capture_output=True, text=True)
        need(f"{tool} 的自检", proc.returncode == 0 and "[FAIL]" not in proc.stdout)
    proc = subprocess.run(["bash", "-n", os.path.join(HERE, "run_clamp.sh")], capture_output=True, text=True)
    need("run_clamp.sh 语法没错", proc.returncode == 0)

    # 图在
    for name in ("clamp_right_edge.jpg", "clamp_10_vs_25.jpg") + tuple("peak_c%s.jpg" % c for c in CLAMPS) + tuple("source_c%s.jpg" % c for c in CLAMPS):
        path = os.path.join(HERE, "images", name)
        need(f"images/{name} 在，是 JPEG", os.path.exists(path) and open(path, "rb").read(3) == b"\xff\xd8\xff")
        if not name.startswith(("peak_", "source_")):
            need(f"RESULTS.md 里提到了 {name}", name in results)
    state = read("machine_state.txt")
    need("machine_state.txt 里记了电量、负载和构建号", "%;" in state and "load averages" in state and BUILD in state)

    for what in missing:
        print("MISSING:", what)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
