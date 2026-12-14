#!/usr/bin/env python3
"""开着无人机的截图和不画的逐像素比：机体以外背景变不变（场景通道多了一次 RGBA16F 的来回）。读 run_shots.sh 的四张图，
写 background_diff.txt。要 numpy 和 Pillow。

    python3 background_diff.py [目录]     默认本目录
"""
import os
import sys

import numpy as np
from PIL import Image

NAMES = (("cube", "立方体，0.30 米"), ("helmet", "头盔，0.30 米"), ("helmet_big", "头盔，1.20 米"))


def main():
    here = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    base = np.asarray(Image.open(os.path.join(here, "images", "nodrone.png")).convert("RGB")).astype(np.int16)
    lines = ["图                像素总数   差 0      差 1     差 2 以上   机体的包围盒（x0–x1，y0–y1）   包围盒外扩 2 像素以外的最大差"]
    for name, label in NAMES:
        img = np.asarray(Image.open(os.path.join(here, "images", f"{name}.png")).convert("RGB")).astype(np.int16)
        if img.shape != base.shape:
            raise SystemExit(f"{name}.png 的大小 {img.shape[1]}x{img.shape[0]} 和不画的那张 {base.shape[1]}x{base.shape[0]} 不一样")
        diff = np.abs(base - img).max(axis=2)
        ys, xs = np.nonzero(diff >= 2)
        if len(xs) == 0:
            raise SystemExit(f"{name}.png 里没有差 2 以上的像素：机体没画出来")
        outside = diff.copy()
        outside[max(0, ys.min() - 2):ys.max() + 3, max(0, xs.min() - 2):xs.max() + 3] = 0
        total = diff.size
        lines.append(f"{name + '（' + label + '）':<20} {total:>9}   {(diff == 0).sum():>8}   {(diff == 1).sum():>8}   "
                     f"{len(xs):>8}   {xs.min()}–{xs.max()}，{ys.min()}–{ys.max()}   {outside.max()}")
    lines.append(f"图的大小 {base.shape[1]}x{base.shape[0]}。机体的包围盒是差 2 以上的像素的；差 1 的是 RGBA16F 来回的舍入，全图都有")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    with open(os.path.join(here, "background_diff.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
