#!/usr/bin/env python3
"""C20 后半（动态模糊）的图和悬停的数。读 run_c20b.sh 留在 images/ 里的 PNG（按拍停的截图，开和关两张）、shots/ 里的
beats.csv 和 client_frames.csv、dump/ 里的 PNG（每拍开和关两张），写回 images/ 的 JPEG（1:1 或者放大两倍并排）和
hover.txt。要 numpy 和 Pillow。PNG 不进 git。"""
import csv
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def diff_of(a, b):
    return np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16)).max(axis=2)


def describe(label, plain, other, text):
    """两张图的差：变了的像素、差 16 个灰阶以上的像素和它们的位置、变得多的那一块往外 20 个像素的差。"""
    diff = diff_of(plain, other)
    ys, xs = np.nonzero(diff)
    if not xs.size:
        text.append(f"{label}：两张逐字节相同")
        return diff
    text.append(f"{label}：变了的像素 {int(xs.size)} 个（整幅 {diff.size} 个，占 {100.0 * xs.size / diff.size:.2f}%），"
                f"最大的差 {int(diff.max())} 个灰阶；差 16 个灰阶以上的 {int((diff > 16).sum())} 个")
    sy, sx = np.nonzero(diff > 16)
    if sx.size:
        outside = diff.copy()
        outside[max(int(sy.min()) - 20, 0):int(sy.max()) + 21, max(int(sx.min()) - 20, 0):int(sx.max()) + 21] = 0
        text.append(f"{label}：差 16 个灰阶以上的在 u {int(sx.min())} 到 {int(sx.max())}、v {int(sy.min())} 到 {int(sy.max())}；"
                    f"这一块往外 20 个像素以外，变了的像素 {int((outside > 0).sum())} 个，最大的差 {int(outside.max())} 个灰阶")
    else:
        text.append(f"{label}：没有差 16 个灰阶以上的像素")
    return diff


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    img = os.path.join(root, "images")
    text = []

    def save(im, name):
        im.save(os.path.join(img, name), quality=95, subsampling=0)

    def side_by_side(images, box, scale):
        parts = [im.crop(box) for im in images]
        w, h = parts[0].size
        out = Image.new("RGB", ((w + 8) * len(parts) - 8, h), (255, 255, 255))
        for i, part in enumerate(parts):
            out.paste(part, (i * (w + 8), 0))
        return out.resize((out.width * scale, out.height * scale), Image.LANCZOS) if scale != 1 else out

    def frame_row(name, beat):
        # 拍号对到 client_frames.csv 的行号（beats.csv 里的 t_submit_ns）
        with open(os.path.join(root, "shots", name, "client_frames.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        with open(os.path.join(root, "shots", name, "beats.csv"), newline="") as f:
            beats = list(csv.DictReader(f))
        by_time = {r["t_submit_ns"]: i for i, r in enumerate(rows)}
        return rows[by_time[beats[0]["t_submit_ns"]]] if beats and beats[0]["t_submit_ns"] in by_time else rows[-1]

    def state(row):
        return (f"物理时钟 {row['flight_t']} 秒，机体的位置 ({row['drone_x_m']}, {row['drone_y_m']}, {row['drone_z_m']}) 米，"
                f"机头俯仰 {row['drone_pitch_deg']} 度，玩家偏航 {row['cam_yaw_deg']} 度")

    # ---- 1. 起飞后悬停，第 45 拍（物理按拍走）：开和关的两张 ----
    on, off = load(os.path.join(img, "hover_45.png")), load(os.path.join(img, "hover_45_off.png"))
    text.append("第 45 拍（起飞后的悬停，物理按拍走），同一遍里的两张：" + state(frame_row("hover_45", 45)))
    diff = describe("第 45 拍，开和关的两张", off, on, text)
    save(side_by_side([off, on], (640, 560, 1050, 830), 2), "hover_45_crop.jpg")
    save(on, "hover_45.jpg")

    # ---- 2. 转半圈的中途，第 936 拍：关、开（快门 180 度）、开（快门 360 度）----
    names = ("turn_936_off", "turn_936", "turn360_936")
    shots = {n: load(os.path.join(img, n + ".png")) for n in names}
    text.append("第 936 拍（转半圈的中途，物理按拍走），同一遍里的两张：" + state(frame_row("turn_936", 936)) +
                "；上屏的神经帧 " + frame_row("turn_936", 936)["chunk"] + ":" + frame_row("turn_936", 936)["idx"])
    describe("第 936 拍，开和关的两张", shots["turn_936_off"], shots["turn_936"], text)
    for n in ("turn_936_off", "turn_936"):
        save(shots[n], n + ".jpg")
    if os.path.exists(os.path.join(img, "turn_hud_250.png")):
        save(load(os.path.join(img, "turn_hud_250.png")), "turn_hud_250.jpg")
    save(side_by_side([shots[n] for n in names], (0, 264, 640, 664), 1), "turn_edge.jpg")               # 左边：转出画面的那一侧
    save(side_by_side([shots[n] for n in names], (512, 264, 1152, 664), 1), "turn_centre.jpg")          # 中间
    # 机体：按背景此刻对应的相机画，重投影钳在 10 度、玩家相机多转的那几十度没跟上，所以它不在画面正中而在左边
    save(side_by_side([shots[n] for n in names], (180, 560, 660, 820), 2), "turn_drone.jpg")
    text.append("转半圈的中途（turn_edge.jpg、turn_centre.jpg、turn_drone.jpg）：三张并排是 关 | 开（快门 180 度）| 开（快门 360 度），"
                "前两张 1:1，机体那张放大两倍")

    # ---- 3. 留图里的一拍：第 915 拍，湖的录制（上关、下开）----
    beat = 915
    on_path = os.path.join(root, "dump", "lake_turn", "png", f"beat_{beat:06d}.png")
    off_path = os.path.join(root, "dump", "lake_turn", "png", f"beat_{beat:06d}_off.png")
    if os.path.exists(on_path) and os.path.exists(off_path):
        on, off = load(on_path), load(off_path)
        box = (0, 264, 640, 664)
        out = Image.new("RGB", ((box[2] - box[0]) * 2 + 8, (box[3] - box[1]) * 2 + 8), (255, 255, 255))
        out.paste(off.crop(box), (0, 0))
        out.paste(on.crop(box), (box[2] + 8, 0))
        out.paste(off.crop((1024, 264, 1664, 664)), (0, box[3] - box[1] + 8))
        out.paste(on.crop((1024, 264, 1664, 664)), (box[2] + 8, box[3] - box[1] + 8))
        save(out.resize((out.width * 2, out.height * 2), Image.LANCZOS), f"lake_beat_{beat}.jpg")
        text.append(f"湖的录制里留图的第 {beat} 拍（lake_beat_{beat}.jpg）：左列 关、右列 开；上面一行是左边 640x400（暗条），"
                    "下面一行是右边 640x400；放大两倍")

    with open(os.path.join(img, "hover.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
