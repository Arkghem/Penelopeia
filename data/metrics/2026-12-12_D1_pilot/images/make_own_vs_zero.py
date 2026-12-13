#!/usr/bin/env python3
"""g2_pilot4_own_vs_zero.jpg: what the adapter does to a picture when the condition agrees with it (own)
against the base model's (zero), from the same noise and the same cache: the two frames and four times
their absolute difference. Top: wall_forward s102 rollout 0 chunk 1 (PSNR 25.6 dB: the same picture).
Bottom: wall_lookback s106 rollout 1 chunk 11, 2.75 s into the look back (PSNR 12.4 dB: the layout is
kept, the sky is clearer and a watchtower appears).

    python3 make_own_vs_zero.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROWS = ["000_wall_forward_s102_r0_c1_full", "006_wall_lookback_s106_r1_c11_full"]
NAMES = ["zero", "own", "|zero - own| x4"]

sheet = None
for i, row in enumerate(ROWS):
    a = Image.open(HERE / f"../eval/frames/pilot4_heldout/{row}/zero.jpg").convert("RGB")
    b = Image.open(HERE / f"../eval/frames/pilot4_heldout/{row}/own.jpg").convert("RGB")
    diff = np.abs(np.asarray(a).astype(int) - np.asarray(b).astype(int)).mean(axis=2)
    images = [a, b, Image.fromarray(np.clip(diff * 4, 0, 255).astype(np.uint8)).convert("RGB")]
    w, h = a.size
    tw, th = w // 2, h // 2
    if sheet is None:
        sheet = Image.new("RGB", (len(NAMES) * tw, len(ROWS) * (th + 14)), "white")
    dr = ImageDraw.Draw(sheet)
    for j, im in enumerate(images):
        sheet.paste(im.resize((tw, th)), (j * tw, i * (th + 14) + 14))
        dr.text((j * tw + 4, i * (th + 14) + 1), f"{row}  {NAMES[j]}", fill="black")
sheet.save(HERE / "g2_pilot4_own_vs_zero.jpg", quality=88)
print(sheet.size)
