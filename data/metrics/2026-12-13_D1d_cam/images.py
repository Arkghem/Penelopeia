#!/usr/bin/env python3
"""The pictures of D1-d for the eye, at 1:1 (a lattice one token wide is 16 pixels; so are the chips). From a
staging folder that holds, under the evaluations' names, the frames of train/pilot_cam.sh as the pod keeps
them (<name>/<sample>/<condition>.jpg) and 12 December's of the patch entry (pilot4_heldout):

    python3 images.py /tmp/d1d_frames/root          # writes images/*.jpg next to this file

    wall_1to1.jpg                 two samples, the base and the wall at strength 1 from four adapters: the
                                  patch entry (D1, pilot4), cam1, cam2 and cam4. The left half of the wall's
                                  rectangle (columns 208 to 524, rows 139 to 464), every tile 1:1
    cam2_<sample>_conditions_1to1.jpg   cam2's six conditions of a sample, columns 208 to 624, 1:1

The frames are not in git (about 25 MB an evaluation); these are.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SAMPLES = (("000_wall_forward_s102_r0_c1_full", "sample 000: wall_forward r0, chunk 1"),
          ("006_wall_lookback_s106_r1_c11_full", "sample 006: wall_lookback r1, chunk 11"))
WALL = ((208, 139, 524, 464),)          # x0, y0, x1, y1: the left half of the wall's rectangle
CONDITIONS = ("zero", "own", "wall", "floor", "mirror", "layout")


def tile(path, box):
    return Image.open(path).convert("RGB").crop(box)


def main(argv):
    root = Path(argv[0]).expanduser()
    (HERE / "images").mkdir(exist_ok=True)
    columns = (("base, no condition", "cam1_heldout", "zero"), ("patch entry: D1 pilot 4", "pilot4_heldout", "wall"),
               ("cam1: lr 1e-3", "cam1_heldout", "wall"), ("cam2: lr 1e-2", "cam2_heldout", "wall"),
               ("cam4: lr 1e-3, seed 1", "cam4_heldout", "wall"))
    box = WALL[0]
    w, h = box[2] - box[0], box[3] - box[1]
    TITLE = "the wall at strength 1, full context, 1:1; the left half of the wall's rectangle"
    page = Image.new("RGB", (len(columns) * w, len(SAMPLES) * (h + 28) + 14), "white")
    draw = ImageDraw.Draw(page)
    for r, (sample, label) in enumerate(SAMPLES):
        for c, (title, run, kind) in enumerate(columns):
            x, y = c * w, 14 + r * (h + 28)
            draw.text((x + 3, y - 13), title, fill="black")
            draw.text((x + 3, y + h + 2), label, fill="black")
            page.paste(tile(root / run / sample / f"{kind}.jpg", box), (x, y))
    draw.text((page.size[0] - 7 * len(TITLE) - 4, page.size[1] - 13), TITLE, fill="black")
    page.save(HERE / "images" / "wall_1to1.jpg", quality=90)
    print("wall_1to1.jpg", page.size)

    box = (208, 0, 624, 464)
    w, h = 416, 464
    for sample, label in SAMPLES:
        page = Image.new("RGB", (3 * w, 2 * (h + 14)), "white")
        draw = ImageDraw.Draw(page)
        for i, k in enumerate(CONDITIONS):
            x, y = (i % 3) * w, 14 + (i // 3) * (h + 14)
            draw.text((x + 3, y - 13), f"cam2 {label}: {k}, strength 1, full context, 1:1", fill="black")
            page.paste(tile(root / "cam2_heldout" / sample / f"{k}.jpg", box), (x, y))
        page.save(HERE / "images" / f"cam2_{sample[:3]}_conditions_1to1.jpg", quality=90)
        print(f"cam2_{sample[:3]}_conditions_1to1.jpg", page.size)


if __name__ == "__main__":
    main(sys.argv[1:])
