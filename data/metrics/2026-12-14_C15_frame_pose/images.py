#!/usr/bin/env python3
"""C15 给人看的图（1:1，JPEG）：一个在动的隐帧的 4 张视频帧，开着和关着各拼一行。

  python3 images.py [留图的根目录]        默认 /tmp/c15_keep/<遍>/beat_XXXXXX.png（run_turns.sh 留的）

  four_frames_on_vs_off.jpg   两行：上面是开着的 a_on 第 369、373、377、380 拍（隐帧 91.12 到 91.15，声明转 9.66 度），
                             下面是关着的 a_off 第 370、374、378、382 拍（隐帧 183.12 到 183.15，声明转 10.28 度）。
                             每张是换了一张神经帧的那一拍上屏的画面，1:1；每张上画了一条横线、一条竖线做参照
  four_frames_crop.jpg        同样的 8 张，只留烽火台那一块（x 150 到 550、y 60 到 300），1:1
看什么：关着的一行里，4 张画面依次往右挪又跳回去（画面从上一个隐帧的朝向走到这一个，重投影却按转完的位姿算）；
开着的一行里 4 张基本停在同一处。两行是两遍不同的生成，只能各行里面比，不能跨行比。
"""
from __future__ import annotations

import csv
import os
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
ROWS = (("on", "turn_a_on", "a_on", (369, 373, 377, 380)), ("off", "turn_a_off", "a_off", (370, 374, 378, 382)))


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/c15_keep"
    os.makedirs(OUT, exist_ok=True)
    tiles = []
    for mode, metrics, dump, beats in ROWS:
        with open(os.path.join(HERE, metrics, "client_frames.csv"), newline="") as f:
            rows = {int(r["t_submit_ns"]): r for r in csv.DictReader(f)}
        with open(os.path.join(HERE, metrics, "beats.csv"), newline="") as f:
            by_beat = {int(r["beat"]): r for r in csv.DictReader(f)}
        for beat in beats:
            r = rows[int(by_beat[beat]["t_submit_ns"])]
            image = Image.open(os.path.join(root, dump, "beat_%06d.png" % beat)).convert("RGB")
            draw = ImageDraw.Draw(image)
            draw.line((0, image.height // 2, image.width, image.height // 2), fill=(255, 0, 255), width=1)
            draw.line((300, 0, 300, image.height), fill=(255, 0, 255), width=1)
            idx = int(r["idx"])
            text = ("%s  beat %d  frame %s.%d (j=%d): camera %+5.1f, pose on the frame %+5.1f, warp %.1f deg%s"
                    % ("on " if mode == "on" else "off", beat, r["chunk"], idx, idx % 4, float(r["cam_yaw_deg"]),
                       float(r["frame_yaw_deg"]), float(r["warp_applied_deg"]),
                       "" if mode == "on" else "  [--no-pose-lerp]"))
            tiles.append((text, image))
    w, h = tiles[0][1].size
    per = len(ROWS[0][3])
    sheet = Image.new("RGB", (per * (w + 4) - 4, len(ROWS) * (h + 22)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for k, (text, tile) in enumerate(tiles):
        x, y = (k % per) * (w + 4), (k // per) * (h + 22)
        draw.text((x + 4, y + 4), text, fill=(0, 0, 0))
        sheet.paste(tile, (x, y + 22))
    sheet.save(os.path.join(OUT, "four_frames_on_vs_off.jpg"), quality=92)
    print("four_frames_on_vs_off.jpg", sheet.size)

    # 同样的 8 张，只留烽火台那一块（x 150 到 550、y 60 到 300），1:1，看烽火台相对竖线挪了多少
    box = (150, 60, 550, 300)
    crops = [(text, tile.crop(box)) for text, tile in tiles]
    cw, ch = crops[0][1].size
    zoom = Image.new("RGB", (per * (cw + 4) - 4, len(ROWS) * (ch + 22)), (255, 255, 255))
    draw = ImageDraw.Draw(zoom)
    for k, (text, tile) in enumerate(crops):
        x, y = (k % per) * (cw + 4), (k // per) * (ch + 22)
        draw.text((x + 4, y + 4), text, fill=(0, 0, 0))
        zoom.paste(tile, (x, y + 22))
    zoom.save(os.path.join(OUT, "four_frames_crop.jpg"), quality=92)
    print("four_frames_crop.jpg", zoom.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
