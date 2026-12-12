#!/usr/bin/env python3
"""g2_pilot4_conditions.jpg: three samples of the pilot's G2 (train/eval_adapter.py --save-frames), the
frames the engine's VAE decoded from the last latent under the five conditions, from the same noise and
the same cache. Top to bottom: a held-out wall rollout (chunk 1, whole rolling context), another held-out
wall rollout (chunk 11), and the unseen scene (stonehenge, chunk 1). Left to right: zero (NO_INFORMATION:
the base model), own, wall, floor, mirror.

    python3 make_sheet.py
"""
import os
from pathlib import Path
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROWS = [HERE / "../eval/frames/pilot4_heldout/000_wall_forward_s102_r0_c1_full",
        HERE / "../eval/frames/pilot4_heldout/006_wall_lookback_s106_r1_c11_full",
        HERE / "../eval/frames/pilot4_stonehenge/000_stonehenge_forward_s119_r0_c1_0"]
NAMES = ["zero", "own", "wall", "floor", "mirror"]

ims = [[Image.open(r / f"{n}.jpg") for n in NAMES] for r in ROWS]
w, h = ims[0][0].size
tw, th = w // 2, h // 2
sheet = Image.new("RGB", (len(NAMES) * tw, len(ROWS) * (th + 16)), "white")
dr = ImageDraw.Draw(sheet)
for i, row in enumerate(ims):
    for j, im in enumerate(row):
        x, y = j * tw, i * (th + 16)
        sheet.paste(im.resize((tw, th)), (x, y + 16))
        dr.text((x + 4, y + 2), f"{os.path.basename(ROWS[i])}  {NAMES[j]}", fill="black")
sheet.save(HERE / "g2_pilot4_conditions.jpg", quality=88)
print(sheet.size)
