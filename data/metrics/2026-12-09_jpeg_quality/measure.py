#!/usr/bin/env python3
"""JPEG 码率随质量和色度采样的变化，量在真帧上。

数据是 data/recordings/g1_lake/frames/（不进 git）里的录制帧，JPEG 质量 90、4:2:0，每 N 帧取 1 帧，
解回 RGB 后按各档质量和色度采样重新编码，记每帧的字节数和编码耗时，写成同目录的 jpeg_quality.csv，
另存一张各档的局部对比图 quality_compare.png（放大 2 倍，对应 Retina 上的显示大小）。

帧是从质量 90 再编码的，不是原始帧，所以低质量档会略偏大；质量 90 那一档和原文件的大小对照，
可以看出这个偏差。编码耗时是这台 Mac 上 Pillow 的数，只是参考，pod 上的耗时是 B9 的事。
KB、MB 都按 1024 算，和 G1 的记录一致。

    python3 data/metrics/2026-12-09_jpeg_quality/measure.py [--every 5]
"""
from __future__ import annotations

import argparse
import csv
import io
import statistics
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FRAMES = ROOT / "data" / "recordings" / "g1_lake" / "frames"
QUALITIES = (50, 60, 70, 75, 80, 85, 90)
SUBSAMPLING = (("4:2:0", 2), ("4:4:4", 0))     # Pillow 的取值：2 是 4:2:0，0 是 4:4:4
FPS = 16.0
CROP = (400, 230, 640, 370)                     # 对比图取的局部：树干、枝条和水面倒影


def nearest_rank(values, pct):
    ordered = sorted(values)
    rank = -(-pct * len(ordered) // 100)
    return ordered[max(rank - 1, 0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--every", type=int, default=5, help="take one frame in every N")
    args = ap.parse_args()
    files = sorted(FRAMES.glob("*.jpg"))[::args.every]
    if not files:
        raise SystemExit(f"no frames under {FRAMES}")

    stats = {(q, name): {"bytes": [], "ms": []} for q in QUALITIES for name, _ in SUBSAMPLING}
    original = []
    for path in files:
        img = Image.open(path).convert("RGB")
        original.append(path.stat().st_size)
        for q in QUALITIES:
            for name, s in SUBSAMPLING:
                buf = io.BytesIO()
                t0 = time.perf_counter()
                img.save(buf, "JPEG", quality=q, subsampling=s)
                ms = (time.perf_counter() - t0) * 1000.0
                stats[(q, name)]["bytes"].append(buf.tell())
                stats[(q, name)]["ms"].append(ms)

    with open(HERE / "jpeg_quality.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["quality", "subsampling", "frames", "mean_kb", "median_kb", "p90_kb", "max_kb",
                    "mb_per_s_at_16fps", "encode_ms_median", "encode_ms_p90"])
        for q in QUALITIES:
            for name, _ in SUBSAMPLING:
                b, ms = stats[(q, name)]["bytes"], stats[(q, name)]["ms"]
                mean_kb = statistics.fmean(b) / 1024
                w.writerow([q, name, len(b), f"{mean_kb:.1f}", f"{statistics.median(b) / 1024:.1f}",
                            f"{nearest_rank(b, 90) / 1024:.1f}", f"{max(b) / 1024:.1f}",
                            f"{mean_kb * FPS / 1024:.3f}", f"{statistics.median(ms):.2f}",
                            f"{nearest_rank(ms, 90):.2f}"])

    # 局部对比图：每列一档质量，每行一种色度采样
    tile_path = FRAMES / "chunk_000010_f08.jpg"
    if not tile_path.is_file():
        tile_path = files[len(files) // 2]
    tile_img = Image.open(tile_path).convert("RGB")
    cols = (90, 80, 70, 60, 50)
    scale, pad, label_h = 2, 6, 22
    tw, th = (CROP[2] - CROP[0]) * scale, (CROP[3] - CROP[1]) * scale
    canvas = Image.new("RGB", (pad + len(cols) * (tw + pad), pad + len(SUBSAMPLING) * (label_h + th + pad)),
                       (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14)
    except OSError:
        font = ImageFont.load_default()
    for r, (name, s) in enumerate(SUBSAMPLING):
        for c, q in enumerate(cols):
            buf = io.BytesIO()
            tile_img.save(buf, "JPEG", quality=q, subsampling=s)
            tile = Image.open(buf).convert("RGB").crop(CROP).resize((tw, th), Image.BILINEAR)
            x = pad + c * (tw + pad)
            y = pad + r * (label_h + th + pad)
            canvas.paste(tile, (x, y + label_h))
            draw.text((x, y + 3), f"q{q} {name}  {buf.tell() / 1024:.0f} KB", fill=(232, 236, 242), font=font)
    canvas.save(HERE / "quality_compare.png", optimize=True)

    print(f"frames: {len(files)} of {len(sorted(FRAMES.glob('*.jpg')))}; tile: {tile_path.name}")
    print(f"original q90 files: mean {statistics.fmean(original) / 1024:.1f} KB, "
          f"median {statistics.median(original) / 1024:.1f} KB, p90 {nearest_rank(original, 90) / 1024:.1f} KB")
    with open(HERE / "jpeg_quality.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            print("  ".join(f"{c:>10}" if i >= 3 else f"{c:>12}" for i, c in enumerate(row)))


if __name__ == "__main__":
    main()
