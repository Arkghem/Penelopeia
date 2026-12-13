#!/usr/bin/env python3
"""C16 给人看的图（1:1，JPEG）：每个钳制值取重投影转到头的那一拍，右边出画的条纹各占多宽。

  python3 clamp_images.py [留图的根目录]        默认 /tmp/c16_clamp；每个钳制值一个子目录

  clamp_right_edge.jpg      每个钳制值一张：那一拍的右半边（右起 416 列、中间 232 行），1:1，从上到下按钳制值排
  clamp_10_vs_25.jpg        钳 10 度和 25 度的整幅，1:1
  ../peak_beats.json        每个钳制值取的是哪一拍、转了多少度（给 check_numbers.py 用）

“转到头的那一拍”：留图里 warp_applied_deg 最大的拍里最早的一拍（钳制了的就是钳制值），要是它换了神经帧的拍，
这样整张画面是同一张神经帧转出来的。
"""
from __future__ import annotations

import csv
import json
import os
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")


def peak(dump: str) -> tuple[int, float]:
    with open(os.path.join(dump, "beats.csv"), newline="") as f:
        rows = [(int(r["beat"]), float(r["warp_applied_deg"]), r["upload"]) for r in csv.DictReader(f)]
    top = max(w for _, w, _ in rows)
    # 优先取换了神经帧的拍（整张画面是同一张神经帧转出来的）；没有就取任意一拍
    beats = [b for b, w, upload in rows if w == top and upload == "1"] or [b for b, w, _ in rows if w == top]
    return min(beats), top


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/c16_clamp"
    os.makedirs(OUT, exist_ok=True)
    clamps = sorted((float(c) for c in os.listdir(root) if os.path.isdir(os.path.join(root, c))))
    tiles = []
    peaks = {}
    for c in clamps:
        dump = os.path.join(root, str(int(c)) if c == int(c) else str(c))
        beat, warp = peak(dump)
        peaks[str(int(c))] = {"beat": beat, "warp_applied_deg": warp,
                              "file": "beat_%06d.png" % beat}
        image = Image.open(os.path.join(dump, "beat_%06d.png" % beat)).convert("RGB")
        crop = image.crop((image.width - 416, image.height // 2 - 116, image.width, image.height // 2 + 116))
        # 标签用英文：PIL 的默认字体没有汉字，写中文是一排方框
        tiles.append((("clamp %d deg: beat %d, turned %.1f deg; right 416 columns, middle 232 rows, 1:1" % (c, beat, warp)),
                      crop))
        if c in (10.0, 25.0):
            image.save(os.path.join(OUT, "clamp_%d_full.jpg" % c), quality=92)
    w, h = tiles[0][1].size
    sheet = Image.new("RGB", (w, len(tiles) * (h + 22)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for k, (text, tile) in enumerate(tiles):
        y = k * (h + 22)
        draw.text((4, y + 4), text, fill=(0, 0, 0))
        sheet.paste(tile, (0, y + 22))
    sheet.save(os.path.join(OUT, "clamp_right_edge.jpg"), quality=92)
    a = Image.open(os.path.join(OUT, "clamp_10_full.jpg"))
    b = Image.open(os.path.join(OUT, "clamp_25_full.jpg"))
    both = Image.new("RGB", (a.width + b.width + 6, a.height + 22), (255, 255, 255))
    both.paste(a, (0, 22))
    both.paste(b, (a.width + 6, 22))
    draw = ImageDraw.Draw(both)
    draw.text((4, 4), "left: clamp 10 deg (peak beat %d); right: clamp 25 deg (peak beat %d); 1:1" % (
        peaks["10"]["beat"], peaks["25"]["beat"]), fill=(0, 0, 0))
    both.save(os.path.join(OUT, "clamp_10_vs_25.jpg"), quality=92)
    os.remove(os.path.join(OUT, "clamp_10_full.jpg"))
    os.remove(os.path.join(OUT, "clamp_25_full.jpg"))
    with open(os.path.join(HERE, "peak_beats.json"), "w", encoding="utf-8") as f:
        json.dump(peaks, f, indent=2)
    for name in ("clamp_right_edge.jpg", "clamp_10_vs_25.jpg"):
        print(name, Image.open(os.path.join(OUT, name)).size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
