#!/usr/bin/env python3
"""C19 的截图：PNG 转成 JPEG（质量 95），再把三种光下的机体各裁一块（240x200，最近邻放大两倍）拼成一张并排的图，
最后量机体的顶部和底部各一块的平均色（给“人看”那一条配几个数）。

    python3 images.py <images 目录>

要 Pillow。PNG 不进 git（每张 2.2 MB）。裁的那一块和量的两块都是写死的：第 60 个神经帧（加速中）头盔在 1664x928 上
大约占 x 789–872、y 643–728，裁 (712, 548)–(952, 748)；顶部取 x 810–850、y 643–668，底部取 x 810–850、y 700–728。
"""
import os
import sys

from PIL import Image, ImageDraw, ImageStat

NAMES = ("image_60", "fixed_60", "sun_60")      # 从左到右
LABELS = ("image light", "fixed (--no-image-light)", "--sun manual")
BOX = (712, 548, 952, 748)
TOP = (810, 643, 850, 668)
BOTTOM = (810, 700, 850, 728)


def mean_rgb(image, box):
    return tuple(ImageStat.Stat(image.crop(box)).mean)


def main() -> int:
    folder = sys.argv[1]
    for name in sorted(os.listdir(folder)):
        if name.endswith(".png"):
            path = os.path.join(folder, name)
            Image.open(path).convert("RGB").save(path[:-4] + ".jpg", quality=95)
            os.remove(path)
    crops = []
    for name, label in zip(NAMES, LABELS):
        image = Image.open(os.path.join(folder, name + ".jpg")).convert("RGB")
        crops.append((image.crop(BOX).resize((480, 400), Image.NEAREST), label))
    sheet = Image.new("RGB", (490 * len(crops), 424), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, (crop, label) in enumerate(crops):
        sheet.paste(crop, (i * 490, 24))
        draw.text((i * 490 + 6, 6), label, fill=(255, 255, 255))
    sheet.save(os.path.join(folder, "compare_60.jpg"), quality=93)
    print(f"images/：compare_60.jpg（裁的是 {BOX}，放大两倍）。机体顶部、底部各一块的平均色（0 到 255，sRGB）：")
    print()
    print("| 图 | 顶部 | 底部 | 顶部的亮度 ÷ 底部的 | 底部的蓝 ÷ 红 |")
    print("|---|---|---|---|---|")
    for name, label in zip(NAMES, LABELS):
        image = Image.open(os.path.join(folder, name + ".jpg")).convert("RGB")
        top, bottom = mean_rgb(image, TOP), mean_rgb(image, BOTTOM)
        lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        print(f"| {name} | ({top[0]:.0f}, {top[1]:.0f}, {top[2]:.0f}) | ({bottom[0]:.0f}, {bottom[1]:.0f}, {bottom[2]:.0f}) | "
              f"{lum(top) / lum(bottom):.2f} | {bottom[2] / bottom[0]:.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
