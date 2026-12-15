#!/usr/bin/env python3
"""C21（溶解噪声）的图。读 run_c21.sh 留在 images/ 里的 PNG（按拍停的三张：上屏的、_off 不做溶解的、_bg 不画无人机的；换强度的
几张），把无人机裁出来并排放大两倍（不做溶解的 | 上屏的；强度 0.25、0.5、0.75、1.0 并排），写回 images/ 的 JPEG 和 hover.txt。
要 numpy 和 Pillow。PNG 不进 git。"""
import csv
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MARGIN = 40          # 剪影外面再留这么多像素


def load(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def frame_row(root, name):
    """按拍停的那一拍在 client_frames.csv 里的那一行（拍号按 beats.csv 的 t_submit_ns 对过去）。"""
    with open(os.path.join(root, "shots", name, "client_frames.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(root, "shots", name, "beats.csv"), newline="") as f:
        beats = list(csv.DictReader(f))
    by_time = {r["t_submit_ns"]: i for i, r in enumerate(rows)}
    return rows[by_time[beats[0]["t_submit_ns"]]] if beats and beats[0]["t_submit_ns"] in by_time else rows[-1]


def silhouette_box(off, bg):
    """不做溶解的那张和不画无人机的那张不同的地方，就是无人机的剪影；往外放 MARGIN 个像素。"""
    diff = np.abs(np.asarray(off, dtype=np.int16) - np.asarray(bg, dtype=np.int16)).max(axis=2) > 8
    ys, xs = np.nonzero(diff)
    w, h = off.size
    return (max(int(xs.min()) - MARGIN, 0), max(int(ys.min()) - MARGIN, 0),
            min(int(xs.max()) + MARGIN + 1, w), min(int(ys.max()) + MARGIN + 1, h))


def side_by_side(images, box, scale):
    parts = [im.crop(box) for im in images]
    w, h = parts[0].size
    out = Image.new("RGB", ((w + 8) * len(parts) - 8, h), (255, 255, 255))
    for i, part in enumerate(parts):
        out.paste(part, (i * (w + 8), 0))
    return out.resize((out.width * scale, out.height * scale), Image.LANCZOS)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    img = os.path.join(root, "images")
    text = []
    hover_box = None

    def save(im, name):
        im.save(os.path.join(img, name), quality=95, subsampling=0)

    for name in ("hover_45", "body_hover_45", "turn_936", "card_hover_45"):
        paths = [os.path.join(img, name + suffix + ".png") for suffix in ("", "_off", "_bg")]
        if not all(os.path.exists(p) for p in paths):
            continue
        on, off, bg = (load(p) for p in paths)
        box = silhouette_box(off, bg)
        if name == "hover_45":
            hover_box = box
        row = frame_row(root, name)
        text.append(f"{name}（物理按拍走）：物理时钟 {row['flight_t']} 秒，机体的位置 ({row['drone_x_m']}, {row['drone_y_m']}, "
                    f"{row['drone_z_m']}) 米，机头俯仰 {row['drone_pitch_deg']} 度，玩家偏航 {row['cam_yaw_deg']} 度；上屏的神经帧 "
                    f"{row['chunk']}:{row['idx']}")
        text.append(f"{name}：左 不做溶解（--dump-ab-no-dissolve 那一张），右 上屏的（强度 0.50）；裁剪的范围 {box}，放大两倍"
                    f"（{name}_pair.jpg）")
        save(side_by_side([off, on], box, 2), f"{name}_pair.jpg")
        save(on, f"{name}.jpg")

    # 强度：不做溶解的和 0.25、0.5、0.75、1.0 并排，裁悬停那一张的范围
    names = [("hover_45_off", "不做溶解"), ("s025", "0.25"), ("hover_45", "0.50"), ("s075", "0.75"), ("s100", "1.0")]
    if hover_box and all(os.path.exists(os.path.join(img, n + ".png")) for n, _ in names):
        save(side_by_side([load(os.path.join(img, n + ".png")) for n, _ in names], hover_box, 2), "strengths.jpg")
        text.append("strengths.jpg：从左到右 不做溶解、强度 0.25、0.50（默认）、0.75、1.0，悬停的第 45 拍，裁剪的范围同上，放大两倍")

    with open(os.path.join(img, "hover.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
