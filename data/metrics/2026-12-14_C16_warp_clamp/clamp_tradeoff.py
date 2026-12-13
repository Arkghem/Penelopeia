#!/usr/bin/env python3
"""重投影的钳制（C16，2026-12-14）：一拍最多转多少度，压低以后条纹少多少、欠转多多少。

  python3 clamp_tradeoff.py --section geometry        转多少度，出画的条纹占多少（只用几何，pose_gain.py 的 rotate）
  python3 clamp_tradeoff.py <指标目录>... --section tradeoff
                                                     拿跑过的转向（client_frames.csv）算：钳制取各个值时，
                                                     条纹在画面里占多少、持续多久；画面比相机欠转多少、持续多久
  python3 clamp_tradeoff.py --selftest

为什么要压低：重投影只有旋转、没有补全，转出画面的那一条是拉伸的条纹（边缘钳位）。G3 量到转向以后 2.2 到 3.2 秒
的新帧都带着条纹，右转 20 度时右边一整条占 27%。钳制压低，条纹少，代价是这段延迟里画面比相机欠转得更多
（欠转的角度 = 要转的减去钳制）。两个量都是几何和位姿的事，和画面内容无关，所以拿哪一天的转向算都一样。
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-12-13_G3"))
import numpy as np  # noqa: E402
import pose_gain as pg  # noqa: E402  和渲染器的重投影同一条数学

WIDTH, HEIGHT = 832, 464
ANGLES = (2.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 60.0)
CLAMPS = (5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0)


def streak(deg: float, axis: str = "yaw") -> tuple[float, float]:
    """转 deg 度时出画的像素占多少：（一整条，占宽或高；连细边，占整幅）。deg 是 0 时都是 0。"""
    if deg <= 0.0:
        return 0.0, 0.0
    keep = pg.rotate(np.ones((HEIGHT, WIDTH), np.float32), **{axis: deg})[1]
    # 有效位离画面的边留 4 个像素（双线性采样要 4 个邻居都在里面），再往里收 2 个像素，所以量出来的一条比解析
    # 地算（analytic_band，最后一条边）宽 5 到 7 个像素。中线整条都无效时，一整条就是整个宽（或高）
    if axis == "yaw":
        valid = np.flatnonzero(keep[HEIGHT // 2])
        band = WIDTH if valid.size == 0 else WIDTH - 1 - int(valid[-1])
        return band / WIDTH, 1.0 - float(keep.mean())
    valid = np.flatnonzero(keep[:, WIDTH // 2])
    band = HEIGHT if valid.size == 0 else HEIGHT - 1 - int(valid[-1])
    return band / HEIGHT, 1.0 - float(keep.mean())


def band_width(deg: float, axis: str = "yaw") -> float:
    """一整条有多少像素（量出来的）。"""
    return streak(deg, axis)[0] * (WIDTH if axis == "yaw" else HEIGHT)


def analytic_band(deg: float, axis: str = "yaw") -> float:
    """一整条有多少像素，解析地算：输出像素 (u, v) 的来源是 R·(X, Y, 1) 换回的像素；中线上最右边那个还取自
    画面内部的输出像素，它的来源正好在画面的最后一条边上。偏航：X = (r·cosθ − sinθ)/(cosθ + r·sinθ)，
    r = (宽−1−cx)/fx；俯仰同理，换成 Y、(高−1−cy)/fy。"""
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == "yaw":
        r = (WIDTH - 1 - pg.CX) / pg.FX
        return WIDTH - 1 - (pg.CX + pg.FX * (r * c - s_) / (c + r * s_))
    r = (HEIGHT - 1 - pg.CY) / pg.FY
    return HEIGHT - 1 - (pg.CY + pg.FY * (r * c - s_) / (c + r * s_))


_BAND_GRID = {}


def band(deg: float, axis: str = "yaw") -> float:
    """一整条占宽（或高）的比例，给逐拍的账用：0 到 90 度每 0.25 度量一次（streak），中间线性插值。"""
    if axis not in _BAND_GRID:
        _BAND_GRID[axis] = [streak(a, axis)[0] for a in np.arange(0.0, 90.0 + 0.25, 0.25)]
    grid = _BAND_GRID[axis]
    if deg >= 90.0:
        return 1.0
    x = deg / 0.25
    i = int(x)
    return grid[i] + (grid[i + 1] - grid[i]) * (x - i)


def analytic_total(deg: float, axis: str = "yaw") -> float:
    """整幅里落在画面之外的像素占多少，解析地算（B4 的 outside_fraction.py 是同一条式子）：偏航 θ 时每一列
    的来源按 1/z₁ 放缩，z₁ = cosθ − sinθ·x，这一列还在画面里的行占 min(1, z₁)；来源出了最后一条边的列
    整列不算。俯仰同理，换成行。"""
    if deg <= 0.0:
        return 0.0
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == "yaw":
        n, f, centre = WIDTH, pg.FX, pg.CX
    else:
        n, f, centre = HEIGHT, pg.FY, pg.CY
    t = (np.arange(n, dtype=np.float64) + 0.5 - centre) / f          # 这一列（行）在相机里的方向
    z = c - s_ * t
    inside = c * t + s_ <= (n - 1 - centre) / f * z                    # 来源还在最后一条边以内
    return 1.0 - float(np.sum(np.minimum(1.0, z[inside])) / n)


def section_geometry():
    lines = ["| 要转的角度 | 偏航：一整条占宽 | 同一个，解析 | 整幅在画面之外，解析 | 尺子量的整幅 | "
             "俯仰：一整条占高 | 同一个，解析 | 整幅在画面之外，解析 | 尺子量的整幅 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for deg in ANGLES:
        y, yt = streak(deg, "yaw")
        p, pt = streak(deg, "pitch")
        lines.append("| %.0f° | %.1f%% | %.1f%% | %.2f%% | %.1f%% | %.1f%% | %.1f%% | %.2f%% | %.1f%% |" % (
            deg, 100.0 * y, 100.0 * analytic_band(deg, "yaw") / WIDTH, 100.0 * analytic_total(deg, "yaw"), 100.0 * yt,
            100.0 * p, 100.0 * analytic_band(deg, "pitch") / HEIGHT, 100.0 * analytic_total(deg, "pitch"), 100.0 * pt))
    return lines


def open_text(path):
    """按文本打开；大的原始记录在 git 里是 .gz。"""
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt", encoding="utf-8", newline="")
    return open(path, encoding="utf-8", newline="")


def load_beats(metrics_dir):
    """每一拍的（时刻秒，要转的角度，轴）。要转的角度是 pose_delta_deg（帧的位姿到玩家相机）；轴看这一遍是偏航
    还是俯仰转得多。只留位姿已知的拍。"""
    axis = "pitch" if os.path.exists(os.path.join(metrics_dir, "pose_gain_pitch.json")) else "yaw"
    beats = []
    with open_text(os.path.join(metrics_dir, "client_frames.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["pose_delta_deg"]]
    t0 = int(rows[0]["t_submit_ns"])
    for r in rows:
        beats.append(((int(r["t_submit_ns"]) - t0) / 1e9, float(r["pose_delta_deg"])))
    return os.path.basename(os.path.normpath(metrics_dir)), axis, beats


def tradeoff(beats, clamp: float, axis: str) -> dict:
    """钳制取 clamp 时的四个量。每一拍按它和上一拍的间隔算。"""
    streak_s = deficit_s = deficit_max = clamped_s = asked_max = 0.0
    prev = None
    for t, asked in beats:
        if prev is not None:
            dt = t - prev
            applied = min(asked, clamp)
            streak_s += band(applied, axis) * dt                # 条纹占的画面 × 时间（%·秒）
            deficit = max(asked - clamp, 0.0)
            deficit_s += deficit * dt                           # 欠转的角度 × 时间（度·秒）
            deficit_max = max(deficit_max, deficit)
            clamped_s += dt if deficit > 0.0 else 0.0           # 欠转持续的时间
        asked_max = max(asked_max, asked)
        prev = t
    return {"streak_s": 100.0 * streak_s, "deficit_s": deficit_s, "deficit_max": deficit_max, "clamped_s": clamped_s,
            "asked_max": asked_max}


def section_tradeoff(dirs):
    runs = [load_beats(d) for d in dirs]
    lines = ["| 遍 | 轴 | 要转的最大角度 | " + " | ".join("钳 %.0f°：条纹（%%·秒）" % c for c in CLAMPS) + " |",
             "|---|---|---|" + "---|" * len(CLAMPS)]
    for name, axis, beats in runs:
        cells = ["%.0f" % tradeoff(beats, c, axis)["streak_s"] for c in CLAMPS]
        lines.append("| %s | %s | %.1f° | %s |" % (name, axis, tradeoff(beats, CLAMPS[0], axis)["asked_max"], " | ".join(cells)))
    lines += ["", "| 遍 | " + " | ".join("钳 %.0f°：欠转（度·秒）" % c for c in CLAMPS) + " |", "|---|" + "---|" * len(CLAMPS)]
    for name, axis, beats in runs:
        cells = ["%.1f" % tradeoff(beats, c, axis)["deficit_s"] for c in CLAMPS]
        lines.append("| %s | %s |" % (name, " | ".join(cells)))
    lines += ["", "| 遍 | " + " | ".join("钳 %.0f°：欠转最长（秒）" % c for c in CLAMPS) + " |", "|---|" + "---|" * len(CLAMPS)]
    for name, axis, beats in runs:
        cells = ["%.2f" % tradeoff(beats, c, axis)["clamped_s"] for c in CLAMPS]
        lines.append("| %s | %s |" % (name, " | ".join(cells)))
    return lines


def selftest() -> int:
    failures = 0
    ones = np.ones((HEIGHT, WIDTH), np.float32)
    checks = (
        ("不转没有条纹", streak(0.0) == (0.0, 0.0)),
        ("右转 20 度：右边一整条 27%、连细边 32%",
         round(100.0 * streak(20.0, "yaw")[0]) == 27 and round(100.0 * streak(20.0, "yaw")[1]) == 32),
        ("向下看 15 度：下面 28%、连细边 31%",
         round(100.0 * streak(15.0, "pitch")[0]) == 28 and round(100.0 * streak(15.0, "pitch")[1]) == 31),
        ("解析：偏航的一整条，量出来的比解析的多 5 到 7 个像素（有效位离边 4 个像素、再收 2 个，加上取整）",
         all(4.9 <= band_width(a, "yaw") - analytic_band(a, "yaw") < 7.0 for a in (2.0, 5.0, 10.0, 20.0, 40.0))),
        ("解析：俯仰的一整条同理",
         all(4.9 <= band_width(a, "pitch") - analytic_band(a, "pitch") < 7.0 for a in (2.0, 5.0, 10.0, 20.0, 40.0))),
        ("俯仰 60 度：中线整条都出了画面", streak(60.0, "pitch")[0] == 1.0),
        ("解析的整幅和 B4 那次的 outside_fraction.txt 对得上（差不到 0.2 个百分点）：偏航 10° 17.80%、15° 24.48%、30° 40.29%，俯仰 10° 20.11%、15° 28.76%",
         all(abs(100.0 * analytic_total(a, ax) - want) < 0.2 for a, ax, want in
             ((10.0, "yaw", 17.80), (15.0, "yaw", 24.48), (30.0, "yaw", 40.29), (10.0, "pitch", 20.11), (15.0, "pitch", 28.76)))),
        ("尺子量的整幅比解析的多 1.5 到 3 个百分点（有效位离边 4 个像素、再收 2 个）",
         all(1.5 < 100.0 * (streak(a, ax)[1] - analytic_total(a, ax)) < 3.0
             for a in (5.0, 10.0, 15.0, 25.0) for ax in ("yaw", "pitch"))),
        ("条纹随角度单调涨", all(streak(a, "yaw")[0] < streak(b, "yaw")[0] for a, b in zip(ANGLES, ANGLES[1:]))),
        ("查表：0.25 度的格子上就是量出来的值，格子中间和量出来的差不到 1 个像素（量出来的按整像素跳）",
         band(10.0, "yaw") == streak(10.0, "yaw")[0] and
         all(abs(band(a, ax) - streak(a, ax)[0]) * (WIDTH if ax == "yaw" else HEIGHT) < 1.0
             for a in (5.1, 10.3, 17.7, 33.3) for ax in ("yaw", "pitch")) and
         band(95.0, "yaw") == 1.0),
        ("钳制的账：要转 20 度，钳 10 度；两拍相隔 1 秒（第一拍没有间隔，不算）：条纹 = 10 度时的一整条 × 1 秒，"
         "欠转 = 10 度 × 1 秒，欠转最长 1 秒，欠转最多 10 度",
         (lambda t: abs(t["streak_s"] - 100.0 * band(10.0, "yaw")) < 1e-9 and t["deficit_s"] == 10.0
          and t["clamped_s"] == 1.0 and t["deficit_max"] == 10.0 and t["asked_max"] == 20.0)(
             tradeoff([(0.0, 20.0), (1.0, 20.0)], 10.0, "yaw"))),
        ("钳制的账：角度不到钳制时按要转的算，不欠转",
         (lambda t: t["streak_s"] == 100.0 * band(8.0, "yaw") and t["deficit_s"] == 0.0)(
             tradeoff([(0.0, 8.0), (1.0, 8.0)], 10.0, "yaw"))),
        ("钳 25 度时不欠转，条纹按要转的 20 度算",
         (lambda t: t["deficit_s"] == 0.0 and t["clamped_s"] == 0.0)(tradeoff([(0.0, 20.0), (1.0, 20.0)], 25.0, "yaw"))),
    )
    for label, ok in checks:
        print("%s %s" % ("[PASS]" if ok else "[FAIL]", label))
        failures += not ok
    print("%s clamp_tradeoff 自检" % ("[PASS]" if failures == 0 else "[FAIL]"))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="重投影的钳制：压低以后条纹少多少、欠转多多少")
    parser.add_argument("metrics", nargs="*")
    parser.add_argument("--section", choices=("geometry", "tradeoff"))
    parser.add_argument("--out")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.section == "geometry":
        text = "\n".join(section_geometry()) + "\n"
    elif args.section == "tradeoff":
        if not args.metrics:
            parser.error("要给跑过转向的指标目录")
        text = "\n".join(section_tradeoff(args.metrics)) + "\n"
    else:
        parser.error("要给 --section")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print("表写进了", args.out)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
