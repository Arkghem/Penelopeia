#!/usr/bin/env python3
"""C20 后半（动态模糊）的图和悬停的数。读 run_c20b.sh 留在 images/ 里的 PNG、shots/ 和 dump/ 里的 CSV 和 PNG，写回 images/ 的
JPEG（1:1 或者放大两倍并排）和 hover.txt。要 numpy 和 Pillow。PNG 不进 git。"""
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
    """两张图的差：变了的像素、差 16 个灰阶以上的像素和它们的位置、变得多的那一块往外 20 个像素以外的差。"""
    diff = diff_of(plain, other)
    ys, xs = np.nonzero(diff)
    if not xs.size:
        text.append(f"{label}：两张逐字节相同")
        return
    text.append(f"{label}：变了的像素 {int(xs.size)} 个（整幅 {diff.size} 个），最大的差 {int(diff.max())} 个灰阶；"
                f"差 16 个灰阶以上的 {int((diff > 16).sum())} 个")
    sy, sx = np.nonzero(diff > 16)
    if sx.size:
        outside = diff.copy()
        outside[max(int(sy.min()) - 20, 0):int(sy.max()) + 21, max(int(sx.min()) - 20, 0):int(sx.max()) + 21] = 0
        text.append(f"{label}：差 16 个灰阶以上的在 u {int(sx.min())} 到 {int(sx.max())}、v {int(sy.min())} 到 {int(sy.max())}；"
                    f"这一块往外 20 个像素以外，变了的像素 {int((outside > 0).sum())} 个，最大的差 {int(outside.max())} 个灰阶")
    else:
        text.append(f"{label}：没有差 16 个灰阶以上的像素")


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
        with open(os.path.join(root, "shots", name, "client_frames.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        return rows[beat] if beat < len(rows) else rows[-1]

    # ---- 1. 按帧号停的第 12 个神经帧：相机不动、放的是同一张，背景在各次运行之间逐字节相同 ----
    plain = load(os.path.join(img, "hover_noblur_12.png"))
    blur = load(os.path.join(img, "hover_blur_12.png"))
    describe("第 12 个神经帧（按帧号停），开和关的两张", plain, blur, text)
    a, b = frame_row("hover_noblur_12", 10 ** 6), frame_row("hover_blur_12", 10 ** 6)
    text.append(f"第 12 个神经帧：两次运行停下的那一拍物理时钟是 {a['flight_t']} 和 {b['flight_t']} 秒，"
                f"机头俯仰 {a['drone_pitch_deg']} 和 {b['drone_pitch_deg']} 度（按墙上的钟走，两次不一样）")
    d = diff_of(plain, blur)
    ys, xs = np.nonzero(d > 16)
    if xs.size:
        box = (max(int(xs.min()) - 40, 0), max(int(ys.min()) - 40, 0), min(int(xs.max()) + 41, plain.width), min(int(ys.max()) + 41, plain.height))
    else:
        box = (660, 600, 1030, 790)
    save(side_by_side([plain, blur], box, 2), "hover_12_crop.jpg")
    save(blur, "hover_blur_12.jpg")

    # ---- 2. 按拍停的第 45 拍（物理按拍走）：悬停时机体的差对噪声 ----
    names = ("hover_noblur_45", "hover_blur_45", "hover_noblur2_45")
    if all(os.path.exists(os.path.join(img, n + ".png")) for n in names):
        plain, blur, plain2 = (load(os.path.join(img, n + ".png")) for n in names)
        rows = [frame_row(n, 45) for n in names]
        same = len({(r["flight_t"], r["drone_x_m"], r["drone_z_m"], r["drone_roll_deg"], r["drone_pitch_deg"], r["drone_heading_deg"],
                     r["cam_yaw_deg"], r["cam_pitch_deg"], r["cam_x"], r["cam_y"], r["cam_z"]) for r in rows}) == 1
        text.append("第 45 拍（物理按拍走），三次运行的物理时钟、机体的位置和姿态、相机的位姿"
                    + ("逐字相同" if same else "不一样") + f"（物理时钟 {rows[0]['flight_t']} 秒，机头俯仰 {rows[0]['drone_pitch_deg']} 度）")
        describe("第 45 拍，开和关的两张", plain, blur, text)
        describe("第 45 拍，两次都关的两张（噪声的参照）", plain, plain2, text)
        # 开和关的两张变了、而两次都关的两张没变的像素：这才是模糊带来的
        both = (diff_of(plain, blur) > 0) & ~(diff_of(plain, plain2) > 0)
        text.append(f"第 45 拍：开和关的两张变了、而两次都关的两张没变的像素 {int(both.sum())} 个，"
                    f"最大的差 {int((diff_of(plain, blur) * both).max())} 个灰阶")
        save(side_by_side([plain, blur, plain2], (640, 560, 1050, 830), 2), "hover_45_crop.jpg")

    # ---- 3. 转半圈的中途，第 936 拍 ----
    names = ("turn_noblur_936", "turn_blur_936", "turn_blur360_936")
    shots = {n: load(os.path.join(img, n + ".png")) for n in names}
    rows = [frame_row(n, 936) for n in ("turn_noblur_936", "turn_blur_936", "turn_noblur2_936", "turn_blur360_936")]
    text.append(f"第 936 拍（转半圈的中途）：四次运行的物理时钟 {', '.join(sorted({r['flight_t'] for r in rows}))} 秒，"
                f"玩家偏航 {', '.join(sorted({r['cam_yaw_deg'] for r in rows}))} 度，上屏的神经帧 "
                f"{', '.join(sorted({r['chunk'] + ':' + r['idx'] for r in rows}))}，上屏的帧到玩家相机的转角 "
                f"{', '.join(sorted({r['pose_delta_deg'] for r in rows}))} 度")
    for n in ("turn_noblur_936", "turn_blur_936"):
        save(shots[n], n + ".jpg")
    if os.path.exists(os.path.join(img, "turn_hud_250.png")):
        save(load(os.path.join(img, "turn_hud_250.png")), "turn_hud_250.jpg")
    save(side_by_side([shots[n] for n in names], (0, 264, 640, 664), 1), "turn_edge.jpg")               # 左边：转出画面的那一侧
    save(side_by_side([shots[n] for n in names], (512, 264, 1152, 664), 1), "turn_centre.jpg")          # 中间
    save(side_by_side([shots[n] for n in names], (640, 540, 1056, 856), 2), "turn_drone.jpg")           # 机体
    text.append("转半圈的中途（turn_edge.jpg、turn_centre.jpg、turn_drone.jpg）：三张并排是 关 | 开（快门 180 度）| 快门 360 度，"
                "前两张 1:1，机体那张放大两倍")

    # ---- 4. 留图里的一拍：第 915 拍 ----
    beat = 915
    paths = [os.path.join(root, "dump", n, "png", f"beat_{beat:06d}.png") for n in ("turn_noblur", "turn_blur", "turn_noblur2")]
    if all(os.path.exists(p) for p in paths):
        plain, blur, plain2 = (load(p) for p in paths)
        box = (0, 264, 640, 664)
        out = Image.new("RGB", ((box[2] - box[0]) * 2 + 8, (box[3] - box[1]) * 2 + 8), (255, 255, 255))
        out.paste(plain.crop(box), (0, 0))
        out.paste(blur.crop(box), (box[2] + 8, 0))
        out.paste(plain2.crop(box), (0, box[3] - box[1] + 8))
        out.paste(blur.crop(box), (box[2] + 8, box[3] - box[1] + 8))
        save(out.resize((out.width * 2, out.height * 2), Image.LANCZOS), f"beat_{beat}_edge.jpg")
        text.append(f"留图里的第 {beat} 拍（beat_{beat}_edge.jpg）：左列是 关、再关一遍，右列都是 开；左边 640x400 放大两倍")

    with open(os.path.join(img, "hover.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(line for line in text if line) + "\n")
    print("\n".join(line for line in text if line))


if __name__ == "__main__":
    main()
