#!/usr/bin/env python3
"""C16：渲染器实际画出来的那一条有多宽、是什么，对着留图量，再和几何的表比。

  python3 band_check.py [留图的根目录]       默认 /tmp/c16_clamp：读 peak_beats.json 挑的那一拍的 PNG，存成 JPEG，量，写 band_check.json
  python3 band_check.py --from-images        只用进了 git 的东西重量（images/ 的 JPEG、turn_c*/ 的 CSV），核对脚本用
  python3 band_check.py --selftest

重投影只有旋转、没有补全。相机向右转 θ，输出像素 (u, v) 的射线在帧相机里转回来是 (X, Y, Z)，取自神经帧的
(fx·X/Z + cx, fy·Y/Z + cy)。转到头的那一列右边缘之外，来源的横坐标超过了神经帧的最后一列，采样器把它钳在最后一列
上；纵坐标照样按 Y/Z 变。所以出画的那一条不是每行一个颜色，是最后一列被竖着拉伸、越靠右拉得越开的样子，肉眼看是
斜着的条纹。这一条里没有一样像素来自画面内部。

这里三件事对着看：
  模型    CPU 上按同一条数学重采样那一拍显示的神经帧（录制的 JPEG），横坐标钳在 [0, 宽−1]：和渲染器的留图逐像素比
  绕回    同一个模型，纵坐标不钳（对照：要不是“钳在边缘”，条里的差会很大）
  宽      模型里来源的横坐标超过最后一列的输出列数；尺子（clamp_tradeoff.band_width，有效位留 4 像素、再收 2 像素）；
          解析（clamp_tradeoff.analytic_band，最后一条边）

我原先以为偏航只挪列、不动行，拿“每行一个颜色”去量条宽，量出来只有 2 像素：错了。旋转以后射线的 Z 变了，
行也跟着变（只有地平线那一行不动）。
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import clamp_tradeoff as ct  # noqa: E402

WIDTH, HEIGHT = ct.WIDTH, ct.HEIGHT
RECORDING = os.path.join(ROOT, "data", "recordings", "g1_lake", "frames")


def model(pixels: np.ndarray, deg: float, k: tuple[float, float, float, float], wrap: bool = False) -> np.ndarray:
    """偏航转 deg 度的重投影，CPU 上的双线性重采样，和渲染器的着色器同一条数学（Composer.cpp 的 kWarpFrag）。"""
    fx, fy, cx, cy = k
    th = math.radians(deg)
    r = (np.arange(WIDTH) + 0.5 - cx) / fx
    z = math.cos(th) - r * math.sin(th)
    sx = fx * (r * math.cos(th) + math.sin(th)) / z + cx - 0.5
    yv = (np.arange(HEIGHT) + 0.5 - cy) / fy
    sy = fy * yv[:, None] / z[None, :] + cy - 0.5
    sx = np.clip(sx, 0.0, WIDTH - 1.0)
    sy = np.clip(sy, 0.0, HEIGHT - 1.0) if not wrap else sy % HEIGHT
    x0 = np.floor(sx).astype(int)
    ax = (sx - x0)[None, :, None]
    y0 = np.floor(sy).astype(int)
    ay = sy - y0
    x1, y1 = np.minimum(x0 + 1, WIDTH - 1), np.clip(y0 + 1, 0, HEIGHT - 1)
    top = (1 - ax) * pixels[y0, x0[None, :]] + ax * pixels[y0, x1[None, :]]
    bot = (1 - ax) * pixels[y1, x0[None, :]] + ax * pixels[y1, x1[None, :]]
    return (1 - ay)[..., None] * top + ay[..., None] * bot


def band_start(deg: float, k: tuple[float, float, float, float]) -> int:
    """出画的那一条从哪一列起（之后全是）：来源的纹素坐标到了最后一列（sx ≥ 宽−1，再往右插值的两头都是最后一列）。"""
    fx, _, cx, _ = k
    th = math.radians(deg)
    r = (np.arange(WIDTH) + 0.5 - cx) / fx
    sx = fx * (r * math.cos(th) + math.sin(th)) / (math.cos(th) - r * math.sin(th)) + cx - 0.5
    return int(np.argmax(sx >= WIDTH - 1.0))


def frame_at(metrics_dir: str, beat: int) -> tuple[int, int]:
    """这一拍上屏的是录制的哪一帧：beats.csv 把拍号对到提交时刻，client_frames.csv 里有 chunk 和 idx。"""
    with open(os.path.join(metrics_dir, "beats.csv"), newline="") as f:
        t = next(r["t_submit_ns"] for r in csv.DictReader(f) if int(r["beat"]) == beat)
    with open(os.path.join(metrics_dir, "client_frames.csv"), newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["t_submit_ns"] == t)
    return int(row["chunk"]), int(row["idx"])


def compare(gpu: np.ndarray, source: np.ndarray, deg: float, k, start: int) -> dict:
    inside = slice(0, start)
    band = slice(start, WIDTH)
    err = lambda a, b, cols: float(np.abs(a[:, cols] - b[:, cols]).max(axis=2).mean())
    clamp, wrap = model(source, deg, k), model(source, deg, k, wrap=True)
    return {"start": start, "px": WIDTH - start, "inside_db": err(clamp, gpu, inside), "band_db": err(clamp, gpu, band),
            "wrap_db": err(wrap, gpu, band)}


def session(metrics_dir: str) -> dict:
    with open(os.path.join(metrics_dir, "client_session.csv"), newline="") as f:
        s = list(csv.DictReader(f))[0]
    return {"k": tuple(float(s[n]) for n in ("fx", "fy", "cx", "cy")), "build": s["client_build"], "fps": s["fps_mean"],
            "underruns": s["underruns"], "warp_max_deg": s["warp_max_deg"]}


def run(root: str | None) -> dict:
    with open(os.path.join(HERE, "peak_beats.json"), encoding="utf-8") as f:
        peaks = json.load(f)
    out = {}
    for c in sorted(peaks, key=float):
        metrics = os.path.join(HERE, "turn_c%s" % c)
        s = session(metrics)
        beat, deg = peaks[c]["beat"], peaks[c]["warp_applied_deg"]
        k = s["k"]
        chunk, idx = frame_at(metrics, beat)
        src_jpeg = os.path.join(HERE, "images", "source_c%s.jpg" % c)
        peak_jpeg = os.path.join(HERE, "images", "peak_c%s.jpg" % c)
        if root:
            recording = os.path.join(RECORDING, "chunk_%06d_f%02d.jpg" % (chunk, idx))
            shutil.copyfile(recording, src_jpeg)
            Image.open(os.path.join(root, c, peaks[c]["file"])).convert("RGB").save(peak_jpeg, quality=95)
        gpu = np.asarray(Image.open(peak_jpeg).convert("RGB")).astype(float)
        source = np.asarray(Image.open(src_jpeg).convert("RGB")).astype(float)
        start = band_start(deg, k)
        row = compare(gpu, source, deg, k, start)
        row.update(beat=beat, chunk=chunk, idx=idx, applied_deg=deg, k=list(k), build=s["build"], fps=s["fps"],
                   ruler_px=round(ct.band_width(deg, "yaw"), 1), analytic_px=round(ct.analytic_band(deg, "yaw"), 1))
        out[c] = row
        print("钳 %s 度：转了 %.1f 度，第 %d 拍（录制的 %d-%02d 帧）；条从第 %d 列起，%d 列 = 宽的 %.1f%%；尺子 %.1f 列，解析 %.1f 列；"
              "和模型差：画面里 %.1f、条里 %.1f 灰阶，绕回的对照 %.1f" % (
                  c, deg, beat, chunk, idx, start, row["px"], 100.0 * row["px"] / WIDTH, row["ruler_px"], row["analytic_px"],
                  row["inside_db"], row["band_db"], row["wrap_db"]))
    with open(os.path.join(HERE, "band_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


HEAD = ["| 钳制 | 转了 | 取的那一拍 | 录制的帧 | 条从第几列起 | 条宽：模型 | 尺子 | 解析 | 和模型差：画面里 | 条里 | 绕回的对照 |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]


def table(out: dict) -> list[str]:
    lines = list(HEAD)
    for c, r in out.items():
        lines.append("| %s° | %.1f° | %d | %d-%02d | %d | %d（%.1f%%） | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
            c, r["applied_deg"], r["beat"], r["chunk"], r["idx"], r["start"], r["px"], 100.0 * r["px"] / WIDTH,
            r["ruler_px"], r["analytic_px"], r["inside_db"], r["band_db"], r["wrap_db"]))
    return lines


def selftest() -> int:
    k = (WIDTH / 2.0, HEIGHT / 2.0, (WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0)      # 水平视场正好 90°
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(float)
    image = np.stack([xx, yy, np.zeros_like(xx)], axis=2)                   # 红色是列号，绿色是行号：线性的，插值不绕
    centre = model(image, 20.0, k)[int(k[3]), int(k[2]), :]                  # 像素中心正好在光轴上的那一个（cx、cy 都是 .5）
    band = band_start(20.0, k)
    inside_rows = model(image, 20.0, k)[:, 5, 1]                             # 靠左边一列的来源行号
    checks = (
        ("转 0 度就是原图", float(np.abs(model(image, 0.0, k) - image).max()) <= 1e-9),
        ("向右转 20 度：画面中心取自 cx + fx·tan 20°", abs(centre[0] - (k[2] + k[0] * math.tan(math.radians(20.0)))) <= 0.5),
        ("地平线那一行不动（Y = 0）", abs(centre[1] - k[3]) <= 0.5),
        ("别的行按 1/Z 变：靠左一列里，来源的行号离中心比输出更近",
         abs(inside_rows[-1] - (k[3] + (HEIGHT - 0.5 - k[3]) / (math.cos(math.radians(20.0)) + (k[2] / k[0]) * math.sin(math.radians(20.0))))) <= 0.5),
        ("水平视场 90° 时条从 tan(45°−20°) 那一列起",
         band == int(np.ceil(k[2] + k[0] * math.tan(math.radians(25.0)) - 0.5))),
        ("条里每一列只有最后一列的红色", np.all(model(image, 20.0, k)[:, band:, 0] >= WIDTH - 1.0)),
        ("条里的行也在变（Y/Z），不是每行一个颜色", np.ptp(model(image, 20.0, k)[:, band + 4:, 1], axis=0).min() > 2.0),
        ("解析的条比模型说的窄（模型算到最后一列的外沿）", ct.analytic_band(20.0, "yaw") <= WIDTH - band),
    )
    failures = 0
    for label, ok in checks:
        print("%s %s" % ("[PASS]" if ok else "[FAIL]", label))
        failures += not ok
    print("%s band_check 自检" % ("[PASS]" if failures == 0 else "[FAIL]"))
    return 1 if failures else 0


def main() -> int:
    if "--selftest" in sys.argv:
        return selftest()
    out = run(None if "--from-images" in sys.argv else (sys.argv[1] if len(sys.argv) > 1 else "/tmp/c16_clamp"))
    print("\n".join(table(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
