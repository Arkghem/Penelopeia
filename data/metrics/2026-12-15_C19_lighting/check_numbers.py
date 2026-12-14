#!/usr/bin/env python3
"""核对 2026-12-15_C19_lighting/RESULTS.md 里的数。

    python3 check_numbers.py

做的事：（1）拿 analyze.py 从原始的 CSV 把 summary.md 重算一遍，和留着的逐字比；（2）summary.md 里抄进正文的表和要点、
bands.md 的表、lighting_test.txt 里带“[量]”的行、cold_core 的三行，逐字在正文；（3）正文叙述里的数从原始的 CSV 重算
（回放上的曲线、试跑的留档、帧率和 GPU 时间的范围）；（4）判据的结论和重算的一致，构建号、光照的来源、截图都对得上。
最后一行应是 MISSING: 0。只用标准库（images.py 量的那几个数在 bands.md 里，这里不重算）。"""
import csv
import io
import math
import os
import re
import sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True          # 不在数据目录里留 __pycache__
sys.path.insert(0, HERE)
import analyze  # noqa: E402

missing = []


def need(what, ok):
    if not ok:
        missing.append(what)


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def session(*parts):
    with open(os.path.join(HERE, *parts, "client_session.csv"), newline="") as f:
        return list(csv.DictReader(f))[0]


def frames(rel):
    rows = [r for r in analyze.read(os.path.join(HERE, rel, "client_frames.csv")) if r["t_submit_ns"]]
    f = analyze.neural_frames(rows)
    return f, analyze.script_time(f)


def num(r, name):
    return analyze.num(r, name)


def main():
    text = read("RESULTS.md")

    # （1）summary.md 从原始的 CSV 重算
    buffer = io.StringIO()
    old_argv = sys.argv
    sys.argv = ["analyze.py", HERE]
    try:
        with redirect_stdout(buffer):
            analyze.main()
    finally:
        sys.argv = old_argv
    summary = read("summary.md")
    need("summary.md 和 analyze.py 重算的一样", buffer.getvalue().split("\n")[:-1] == summary.split("\n")[:-1] or
         buffer.getvalue().strip() == summary.strip())

    # （2）抄进正文的行逐字在
    lines = summary.splitlines()
    table_and_points = [l for l in lines if l.startswith(("| ", "神经帧 ", "悬停（", "转半圈（", "画面里有"))]
    need("summary.md 有 0.5 秒的表", sum(1 for l in lines if re.match(r"\| \d+\.\d\d \|", l)) >= 55)
    kept = [l for l in table_and_points if l in text]
    need("正文抄了表的一半以上和全部要点", len(kept) >= 30 and all(l in text for l in lines if l.startswith(("神经帧 ", "悬停（", "转半圈（", "画面里有"))))
    for l in read("bands.md").splitlines():
        if l.startswith("| "):
            need(f"bands.md 的「{l[:30]}」逐字在正文", l in text)
    test = read("lighting_test.txt")
    need("单元测试 82 项全过", "[PASS] lighting: 82 checks" in test and "FAILED" not in test)
    need("正文写了 82 项", "82 项" in text)
    quant = [l for l in test.splitlines() if l.startswith("[量]")]
    need("单元测试有 8 行带“[量]”", len(quant) == 8)
    for l in quant:
        need(f"lighting_test.txt 的「{l[:28]}」逐字在正文", l in text)
    cold = [l for l in read(os.path.join("trials", "cold_core", "qos_test.txt")).splitlines() if "中位数" in l]
    need("cold_core 有三行数", len(cold) == 3)
    for l in cold:
        need(f"cold_core 的「{l[:24]}」逐字在正文", l in text)

    # （4a）构建、光照的来源、节拍
    build = read("build.txt").split("：")[-1].strip()
    need("构建号是干净的", re.fullmatch(r"[0-9a-f]{7}", build) is not None)
    need("正文写了构建号", f"`{build}`" in text)
    runs = {"runs/image_30s": "image", "runs/fixed_30s": "fixed", "runs/sun_30s": "image+sun", "runs/big_stream_14s": "image"}
    for rel, source in runs.items():
        s = session(*rel.split("/"))
        need(f"{rel} 的构建", s["client_build"] == build)
        need(f"{rel} 的光照来源", s["light_source"] == source)
        need(f"{rel} 帧率不低于 59.9、没有欠载", float(s["fps_mean"]) >= 59.9 and s["underruns"] == "0")
    for name in ("image_60", "fixed_60", "sun_60", "hud_60"):
        s = session("shots", name)
        out = read(os.path.join("shots", name, "stdout.txt"))
        need(f"截图 {name} 的构建、停在第 60 个神经帧", s["client_build"] == build and "神经帧 60，" in out)
    for i in (1, 2, 3):
        for kind in ("image", "fixed"):
            s = session("ab", f"{kind}_{i}")
            need(f"ab/{kind}_{i} 的构建、帧率、欠载", s["client_build"] == build and float(s["fps_mean"]) >= 59.9 and s["underruns"] == "0")
            need(f"ab/{kind}_{i} 是 12 秒 720 拍", s["presented_frames"] == "720")
    for rel in ("runs/image_30s", "runs/sun_30s"):
        out = read(os.path.join(HERE, rel, "stdout.txt"))
        m = re.search(r"工作线程解算 (\d+) 张，排队里顶掉 (\d+) 张", out)
        shown = re.search(r"上屏 (\d+) 神经帧", out)
        need(f"{rel} 解算的张数和上屏的差不过 1、顶掉 0", m is not None and shown is not None
             and abs(int(m.group(1)) - int(shown.group(1))) <= 1 and m.group(2) == "0")

    # （3）叙述里的数从原始的 CSV 重算
    ff, tt = frames("runs/image_30s")
    ratio = [num(r, "light_env1_lum") / num(r, "light_env_lum") for r in ff]
    need("正文的一阶项比例", f"一阶项是它的 {min(ratio) * 100:.0f}% 到 {max(ratio) * 100:.0f}%" in text)
    late = [(t, num(r, "light_conc"), num(r, "light_sun_lum")) for t, r in zip(tt, ff) if 20.3 <= t <= 21.8]
    spot = [x for x in late if x[1] >= 0.9]
    before = max(x for x in late if x[0] < spot[0][0])
    need("正文里 20 秒处的亮斑", len(spot) == 5 and f"{spot[0][0]:.1f} 秒处有 {len(spot)} 帧" in text
         and f"{min(x[1] for x in spot):.2f} 到 {max(x[1] for x in spot):.2f}" in text
         and f"从 {before[2]:.2f} 升到 {max(x[2] for x in late):.2f}" in text)
    mid = max(num(r, "light_conc") for t, r in zip(tt, ff) if 11.8 <= t <= 12.5)
    need("正文里 12 秒处的集中度", f"集中度到 {mid:.2f}" in text)
    # 方向光是给定的：所有有方向光的拍里方向都一样
    dirs = {(r["light_sun_x"], r["light_sun_y"], r["light_sun_z"]) for r in ff if num(r, "light_sun_lum") > 0}
    need("方向光的方向在 469 个神经帧里只有一个", len(dirs) == 1)
    # 试跑的留档
    f0, t0 = frames("trials/moment_all_axes_30s")
    ratio0 = [num(r, "light_env1_lum") / num(r, "light_env_lum") for r in f0]
    first0 = num(f0[0], "light_sun_lum")
    low0 = sum(1 for t, r in zip(t0, f0) if t >= 1.0 and num(r, "light_sun_lum") < 0.1 * first0)
    tot0 = sum(1 for t in t0 if t >= 1.0)
    need("试跑的“不到开头十分之一”", f"{low0} / {tot0} = {100.0 * low0 / tot0:.1f}%" in text and f"{100.0 * low0 / tot0:.1f}% 的神经帧方向光的强度不到开头的十分之一" in text)
    need("试跑的一阶项比例", f"{min(ratio0) * 100:.1f}% 到 {max(ratio0) * 100:.1f}%" in text)
    for rel in ("trials/moment_all_axes_30s", "trials/spot_or_default_30s"):
        need(f"{rel} 是试跑时的构建", session(*rel.split("/"))["client_build"] == "49f1ed8-dirty")
    f1, t1 = frames("trials/spot_or_default_30s")
    hover1 = analyze.stability(f1, t1, analyze.HOVER)
    need("试跑的一秒内 86.6 度", f"{hover1[3]:.1f} 度" in text and hover1[3] > 80.0)
    # 节拍的范围
    s3 = [session("runs", n) for n in ("image_30s", "fixed_30s", "sun_30s")]
    fps3 = [float(s["fps_mean"]) for s in s3]
    need("三遍 30 秒的帧率范围", f"{min(fps3):.2f} 到 {max(fps3):.2f} 帧/秒、欠载 0；交替的六遍" in text)
    ab = {k: [session("ab", f"{k}_{i}") for i in (1, 2, 3)] for k in ("image", "fixed")}
    abfps = [float(s["fps_mean"]) for k in ab for s in ab[k]]
    need("交替六遍的帧率范围", f"交替的六遍 {min(abfps):.2f} 到 {max(abfps):.2f} 帧/秒、欠载 0" in text)
    g = {k: [float(s["gpu_frame_ms_p50"]) for s in ab[k]] for k in ab}
    need("交替六遍的 GPU 范围", f"开着解算 {min(g['image']):.3f} 到 {max(g['image']):.3f} 毫秒、固定光 {min(g['fixed']):.3f} 到 {max(g['fixed']):.3f} 毫秒" in text)
    p50s = [ab["image"][i]["light_ms_p50"] for i in (0, 1, 2)]
    need("交替三遍的解算 p50", "3.1050、2.2583、3.1289" in text and p50s == ["3.1050", "2.2583", "3.1289"])
    need("三遍 30 秒的解算 p50", session("runs", "image_30s")["light_ms_p50"] in text and session("runs", "sun_30s")["light_ms_p50"] in text
         and session("runs", "big_stream_14s")["light_ms_p50"] in text)

    # （4b）判据的结论
    hover = analyze.stability(ff, tt, analyze.HOVER)
    need("判据 2 的结论：过", hover[1] < 0.10 and hover[3] < 5.0 and "2. **回放上：过。**" in text)
    need("判据 2 的数在正文", f"相邻神经帧之间环境光的亮度变的最大 {hover[1] * 100:.2f}%（门槛 10%）" in text
         and f"方向光一秒内最多转 {hover[3]:.3f} 度（门槛 5 度）" in text)
    turn = analyze.stability(ff, tt, analyze.TURN)
    need("转半圈那一段的数在正文", f"转半圈那一段单列：最大 {turn[1] * 100:.2f}%、p95 {turn[2] * 100:.2f}%" in text)
    for rel, budget in (("runs/image_30s", 6.0), ("runs/big_stream_14s", 16.0)):
        allrows = [r for r in analyze.read(os.path.join(HERE, rel, "client_frames.csv")) if r["t_submit_ns"] and r["light_ms"]]
        t0_ = float(allrows[0]["t_submit_ns"])
        ms = [float(r["light_ms"]) for r in allrows if float(r["t_submit_ns"]) - t0_ >= 2e9]
        med = analyze.percentile(ms, 50)
        need(f"{rel} 的解算时间在改写后的门槛以内", med < budget and f"{med:.3f}" in text)
    need("判据 3 的结论：按原文不过、改写后过", "3. **解算的时间：按原文不过，按改写后的过。**" in text)
    need("判据 5 的结论：过", min(abfps) >= 59.9 and "5. **节拍：过。**" in text)
    need("判据 4 的结论：按原文一半", "4. **人看：按原文一半。**" in text)

    # 截图
    images = sorted(os.listdir(os.path.join(HERE, "images")))
    for name in ("image_60.jpg", "fixed_60.jpg", "sun_60.jpg", "hud_60.jpg", "compare_60.jpg"):
        path = os.path.join(HERE, "images", name)
        need(f"images/{name} 存在且是 JPEG", os.path.exists(path) and open(path, "rb").read(3) == b"\xff\xd8\xff")
        need(f"正文提及 {name}", name in text)
    need("images/ 里没有 PNG", not any(n.endswith(".png") for n in images))
    need("runs/ 里没有 PNG", not any(n.endswith(".png") for n in os.listdir(os.path.join(HERE, "runs"))))

    for item in missing:
        print("MISSING:", item)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
