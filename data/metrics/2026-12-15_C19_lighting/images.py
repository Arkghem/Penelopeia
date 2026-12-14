#!/usr/bin/env python3
"""C19 的截图：PNG 转成 JPEG（质量 95），再把三种光下的机体各裁一块（240x200，最近邻放大两倍）拼成一张并排的图。

    python3 images.py <images 目录>

要 Pillow。PNG 不进 git（每张 2.2 MB）。裁的那一块是写死的：第 60 个神经帧（加速中）头盔在 1664x928 上大约占
x 776–886、y 636–735，裁 (712, 548)–(952, 748)。
"""
import os
import sys

from PIL import Image, ImageDraw

NAMES = ("image_60", "fixed_60", "sun_60")      # 从左到右
LABELS = ("image light", "fixed (--no-image-light)", "--sun manual")
BOX = (712, 548, 952, 748)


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
        crop = image.crop(BOX).resize((480, 400), Image.NEAREST)
        crops.append((crop, label))
    sheet = Image.new("RGB", (490 * len(crops), 424), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, (crop, label) in enumerate(crops):
        sheet.paste(crop, (i * 490, 24))
        draw.text((i * 490 + 6, 6), label, fill=(255, 255, 255))
    sheet.save(os.path.join(folder, "compare_60.jpg"), quality=93)
    print(f"images/：{len(NAMES) + 1} 张 JPEG 和 compare_60.jpg（裁的是 {BOX}，放大两倍）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
