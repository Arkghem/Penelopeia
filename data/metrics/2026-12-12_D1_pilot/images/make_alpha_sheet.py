#!/usr/bin/env python3
"""g2_pilot4_alpha.jpg: the condition's strength (train/eval_adapter.py --alpha) on two held-out wall
samples, the wall condition (a wall 2 u away over the lower 70 per cent of the rows and the middle half
of the columns), from the same noise and the same cache. Top to bottom: wall_forward s102 rollout 0 chunk
1, wall_lookback s106 rollout 1 chunk 11 (whole rolling context). Left to right: zero (the base model),
then pilot4 (lr 1e-3, context drop 0.9) at alpha 1 (as trained), 2 and 4.

    python3 make_alpha_sheet.py
"""
import os
from pathlib import Path
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROWS = ["000_wall_forward_s102_r0_c1_full", "006_wall_lookback_s106_r1_c11_full"]
COLS = [("pilot4_heldout", "zero", "zero"), ("pilot4_heldout", "wall", "alpha 1"),
        ("pilot4_a2_heldout", "wall", "alpha 2"), ("pilot4_a4_heldout", "wall", "alpha 4")]

ims = [[Image.open(HERE / f"../eval/frames_alpha/{e}/{r}/{n}.jpg") for e, n, _ in COLS] for r in ROWS]
w, h = ims[0][0].size
tw, th = w // 2, h // 2
sheet = Image.new("RGB", (len(COLS) * tw, len(ROWS) * (th + 16)), "white")
dr = ImageDraw.Draw(sheet)
for i, row in enumerate(ims):
    for j, im in enumerate(row):
        x, y = j * tw, i * (th + 16)
        sheet.paste(im.resize((tw, th)), (x, y + 16))
        dr.text((x + 4, y + 2), f"{ROWS[i]}  {COLS[j][2]}", fill="black")
sheet.save(HERE / "g2_pilot4_alpha.jpg", quality=88)
print(sheet.size)
