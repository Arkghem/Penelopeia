#!/usr/bin/env python3
"""g3_alpha.jpg: what the picture becomes when the adapter's new columns are made stronger (--alpha),
context full. A row a revisit; from the left the adapter with the pseudo-label map at alpha 1, at alpha 2,
and at alpha 2 with the oracle as the condition; under each, what the estimator reads from it. The alpha 2
frames were kept on the pod by the alpha runs (FRAMES=1); the alpha 3 runs kept none.

Also prints the period of the dot lattice that alpha 2 draws over the picture on the Great Wall: the
horizontal autocorrelation of a picture with each row's mean taken out, averaged over two bands of rows.

    python3 alpha_sheet.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
FRAMES = HERE.parent / "eval" / "frames"
P4, SA = "g3_pilot4_", "g3_stageA_009600_"
ROWS = [
    (f"{P4}wall_lookaway_all/*_r3_c20_full", f"{P4}a2_wall_lookaway_all/*_r3_c20_full", "pilot4: the Great Wall, rollout 3"),
    (f"{SA}wall_lookaway_all/*_r3_c20_full", f"{SA}a2_wall_lookaway_all/*_r3_c20_full", "stage A: the Great Wall, rollout 3"),
    (f"{P4}stonehenge_lookaway/*_r4_c18_full", f"{P4}a2_stonehenge_lookaway/*_r4_c18_full", "pilot4: stonehenge, rollout 4"),
    (f"{SA}stonehenge_lookaway/*_r4_c18_full", f"{SA}a2_stonehenge_lookaway/*_r4_c18_full", "stage A: stonehenge, rollout 4"),
]
MARGIN = 150


def folder(pattern):
    found = sorted(FRAMES.glob(pattern))
    if len(found) != 1:
        raise SystemExit(f"{len(found)} folders match {pattern} under {FRAMES}")
    return found[0]


def lattice_period(jpg):
    """The lags at which the horizontal autocorrelation of a picture peaks (its rows' means taken out)"""
    im = np.asarray(Image.open(jpg).convert("L"), dtype=np.float64)
    prof = im - im.mean(axis=1, keepdims=True)
    prof = prof.mean(axis=0)
    prof -= prof.mean()
    ac = np.correlate(prof, prof, mode="full")[len(prof) - 1:]
    ac /= ac[0]
    return [k for k in range(2, 40) if ac[k] > ac[k - 1] and ac[k] > ac[k + 1] and ac[k] > 0.2], ac


def main():
    columns = [("alpha 1", "a1", "map"), ("alpha 2", "a2", "map"), ("alpha 2", "a2", "oracle")]
    tiles = [[(folder(a1) if run == "a1" else folder(a2)) / f"{name}.jpg" for _, run, name in columns] for a1, a2, _ in ROWS]
    w, h = Image.open(tiles[0][0]).size
    tw, th = w // 2, h // 2
    page = Image.new("RGB", (MARGIN + 2 * len(columns) * tw, len(ROWS) * (th + 24)), "white")
    draw = ImageDraw.Draw(page)
    for i, ((_, _, text), row) in enumerate(zip(ROWS, tiles)):
        y = i * (th + 24)
        draw.text((6, y + 16 + th // 2), text, fill="black")
        for j, picture in enumerate(row):
            x = MARGIN + j * 2 * tw
            page.paste(Image.open(picture).convert("RGB").resize((tw, th)), (x, y + 16))
            depth = picture.parent / ("depth_" + picture.stem.removeprefix("depth_") + ".png")
            page.paste(Image.open(depth).convert("RGB").resize((tw, th)), (x + tw, y + 16))
            if i == 0:
                draw.text((x + 4, y + 2), "adapter, " + columns[j][0] + (", oracle" if columns[j][2] == "oracle" else " + map"), fill="black")
    page.save(HERE / "g3_alpha.jpg", quality=88)
    print("g3_alpha.jpg", page.size)
    for a1, a2, text in ROWS[:2]:
        for name in ("map", "oracle"):
            lags, _ = lattice_period(folder(a2) / f"{name}.jpg")
            print(f"{text}: {name} at alpha 2, horizontal autocorrelation peaks at lags {lags[:4]} px")


if __name__ == "__main__":
    main()
