#!/usr/bin/env python3
"""G3 给人看的图（1:1，JPEG）。留图的 PNG 在 /tmp 里，不进 git；这个脚本说明每张图是怎么从留图里挑出来拼的。

  python3 images.py [留图的根目录]        默认 /tmp；转向的留图在 <根>/g3_turn/<遍>，5 分钟的在 <根>/g3_5min/<名字>

  streaks_mid_turn.jpg                转向中途、重投影转到头的那一拍：右转 20 度一遍、向下看 15 度一遍，出画的条纹
  a_four_beats.jpg                    a 遍：转向以前、接上前一拍、接上前两拍和三拍
  p_pitch_warp_242_244_246_250.jpg    p 遍：向下看开始以后的四拍，条纹怎么长起来
  walk_5min_end.jpg                   走了 289、293.5、298 秒的三张，对着新一轮 3.8 秒的一张（质量 75 的那一遍）
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "images")
sys.path.insert(0, HERE)
import pose_gain as pg  # noqa: E402


def beat(dump: str, n: int) -> Image.Image:
    return Image.open(os.path.join(dump, f"beat_{n:06d}.png")).convert("RGB")


def sheet(tiles: list[tuple[str, Image.Image]], name: str, columns: int = 2) -> None:
    w, h = tiles[0][1].size
    rows = (len(tiles) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * (w + 6) - 6, rows * (h + 26) - 6 + 26), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for k, (text, im) in enumerate(tiles):
        x, y = (k % columns) * (w + 6), 26 + (k // columns) * (h + 26)
        canvas.paste(im, (x, y))
        draw.text((x + 4, y - 18), text, fill=(0, 0, 0))
    canvas.save(os.path.join(OUT, name), quality=92)
    print(name, canvas.size)


def mid_turn(metrics: str, dump: str, axis: str, want: float) -> tuple[int, float]:
    """留图里重投影的角度最接近 want、又没换神经帧的拍。"""
    with open(os.path.join(metrics, "client_frames.csv"), newline="") as f:
        by = {r["t_submit_ns"]: 1 for r in csv.DictReader(f)}
    with open(os.path.join(dump, "beats.csv"), newline="") as f:
        beats = list(csv.DictReader(f))
    best = None
    for b in beats:
        if b["upload"] == "0" and b["warp_applied_deg"] and b["t_submit_ns"] in by:
            a = float(b["warp_applied_deg"])
            if best is None or abs(a - want) < abs(best[1] - want):
                best = (int(b["beat"]), a)
    return best


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp"
    turns = os.path.join(root, "g3_turn")
    os.makedirs(OUT, exist_ok=True)

    tiles = []
    for run, axis, want in (("a", "yaw", 20.0), ("p", "pitch", 15.0)):
        n, a = mid_turn(os.path.join(HERE, f"turn_{run}"), os.path.join(turns, run), axis, want)
        keep = pg.rotate(np.ones((464, 832), np.float32), **{axis: a})[1]
        # 那一条条纹：偏航在右边（第 232 行里无效的列），俯仰在下边（第 416 列里无效的行）；上下或左右另有两条细边
        band = keep.shape[1] - 1 - int(np.flatnonzero(keep[232])[-1]) if axis == "yaw" else \
            keep.shape[0] - 1 - int(np.flatnonzero(keep[:, 416])[-1])
        whole = 100.0 * (1.0 - float(keep.mean()))
        where = "right" if axis == "yaw" else "bottom"
        tiles.append((f"run {run} beat {n}: warp {a:.2f} deg; streaks on the {where} "
                      f"{100.0 * band / keep.shape[1 if axis == 'yaw' else 0]:.0f}% ({whole:.0f}% of all pixels outside the source)",
                      beat(os.path.join(turns, run), n)))
    sheet(tiles, "streaks_mid_turn.jpg")

    sheet([(f"run a beat {n}", beat(os.path.join(turns, "a"), n)) for n in (230, 400, 405, 406)], "a_four_beats.jpg")
    sheet([(f"run p beat {n} (camera pitching down from beat 243)", beat(os.path.join(turns, "p"), n))
           for n in (242, 244, 246, 250)], "p_pitch_warp_242_244_246_250.jpg")

    five = os.path.join(root, "g3_5min", "a")
    if os.path.exists(os.path.join(five, "beats.csv")):
        sheet([("fresh rollout, 3.8 s (run a beat 230)", beat(os.path.join(turns, "a"), 230)),
               ("walked 289 s (beat 17345)", beat(five, 17345)),
               ("walked 293.5 s (beat 17610)", beat(five, 17610)),
               ("walked 298 s (beat 17879)", beat(five, 17879))], "walk_5min_end.jpg")
    for stale in ("p_eight_beats.jpg", "p_pitch_beats_242_244_246_250.jpg"):
        if os.path.exists(os.path.join(OUT, stale)):
            os.remove(os.path.join(OUT, stale))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
