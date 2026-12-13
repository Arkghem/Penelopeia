#!/usr/bin/env python3
"""把前景测试留下的三张图拼成一页：顶面、和重投影对齐、对齐的左上角放大。

用法：python3 sheet.py <PENELOPEIA_FG_DUMP 的目录> <输出.png>
输入是 penelopeia_foreground_test 留的 2_cap.png 和 5_aligned.png（1664x928），放大一律用最近邻，不加抗锯齿。
"""
import sys

from PIL import Image


def main() -> None:
    dump, out = sys.argv[1], sys.argv[2]
    cap = Image.open(f"{dump}/2_cap.png").convert("RGB")
    aligned = Image.open(f"{dump}/5_aligned.png").convert("RGB")

    # (来源, 左上 x, 上 y, 宽, 高, 放大倍数)
    tiles = [
        (cap, 792, 424, 80, 80, 4),          # 从上方看的顶面
        (aligned, 930, 60, 86, 380, 3),      # 红：前景；绿：源帧里的轮廓经重投影以后露出来的边
        (aligned, 940, 70, 70, 50, 8),       # 上一块的左上角
    ]
    width = sum(t[3] * t[5] for t in tiles) + 20 * (len(tiles) - 1)
    height = max(t[4] * t[5] for t in tiles)
    sheet = Image.new("RGB", (width, height), (40, 40, 40))
    x = 0
    for source, left, top, w, h, scale in tiles:
        tile = source.crop((left, top, left + w, top + h)).resize((w * scale, h * scale), Image.NEAREST)
        sheet.paste(tile, (x, 0))
        x += w * scale + 20
    sheet.save(out)
    print(f"{out}: {width} x {height}")


if __name__ == "__main__":
    main()
