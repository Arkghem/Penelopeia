#!/usr/bin/env python3
"""The G2 pictures of the camera entry's pilot for the eye (D1-d). A lattice one token wide is 16 pixels:
    at a quarter of the size it is not there to see, so there is a sheet at 1:1 too.

    python3 sheets.py <frames root> <out dir> <name> [<name> ...] [--rows N]

<name> as in pictures.py (cam1, cam1_a2, ... then _heldout or _stonehenge). Per name and context it writes

    <out>/<name>_<context>.jpg        every sample: zero, own, wall, floor, mirror, layout at a quarter, each
                                      over the inverse depth its condition asked for
    <out>/<name>_<context>_1to1.jpg   the first N samples: zero, own and wall 1:1 in a quarter of the picture
                                      where the wall stands (rows from 30 per cent down, columns 208 to 416)

Run where the frames are (the pod), pull the sheets. What to look for at 1:1: dots or bumps 16 pixels
apart (the patch entry's texture, data/metrics/2026-12-13_D1_context/images/g2_wall_1to1.jpg), against a
picture whose surface is where the wall was asked for.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

PICTURES = ("zero", "own", "wall", "floor", "mirror", "layout")
BOX = (208, 139, 416, 464)                  # x0, y0, x1, y1: a quarter of 832x464 inside the wall's rectangle


def main(argv):
    rows = int(argv[argv.index("--rows") + 1]) if "--rows" in argv else 6
    argv = [a for a in argv if a not in ("--rows", str(rows))]
    frames_root, out = Path(argv[0]).expanduser(), Path(argv[1]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for name in argv[2:]:
        folder = frames_root / name
        samples = sorted(p for p in folder.iterdir() if p.is_dir() and (p / "zero.jpg").is_file())
        contexts = sorted({p.name.rsplit("_", 1)[1] for p in samples}, key=str)
        for context in contexts:
            here = [p for p in samples if p.name.endswith(f"_{context}")]
            page = Image.new("RGB", (len(PICTURES) * 208, len(here) * (116 + 14) + 14), "white")
            draw = ImageDraw.Draw(page)
            for r, f in enumerate(here):
                for c, k in enumerate(PICTURES):
                    x, y = c * 208, 14 + r * (116 + 14)
                    if (f / f"{k}.jpg").is_file():
                        page.paste(Image.open(f / f"{k}.jpg").convert("RGB").resize((208, 116), Image.LANCZOS), (x, y))
                        if (f / f"target_{k}.png").is_file():
                            page.paste(Image.open(f / f"target_{k}.png").convert("RGB").resize((208, 116), Image.BILINEAR), (x, y + 108))
                    draw.text((x + 3, y - 13), f"{f.name[:3]} {k}", fill="black")
            page.save(out / f"{name}_{context}.jpg", quality=85)
            ones = Image.new("RGB", (3 * (BOX[2] - BOX[0]), len(here[:rows]) * (BOX[3] - BOX[1] + 14) + 14), "white")
            draw = ImageDraw.Draw(ones)
            for r, f in enumerate(here[:rows]):
                for c, k in enumerate(("zero", "own", "wall")):
                    x, y = c * (BOX[2] - BOX[0]), 14 + r * (BOX[3] - BOX[1] + 14)
                    if (f / f"{k}.jpg").is_file():
                        ones.paste(Image.open(f / f"{k}.jpg").convert("RGB").crop(BOX), (x, y))
                    draw.text((x + 3, y - 13), f"{f.name[:3]} {k}", fill="black")
            ones.save(out / f"{name}_{context}_1to1.jpg", quality=90)
            print(name, context, page.size, ones.size)


if __name__ == "__main__":
    main(sys.argv[1:])
