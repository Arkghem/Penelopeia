#!/usr/bin/env python3
"""G3's revisits as two sheets, from the frames g3_revisit.py --save-frames kept (eval/frames/, context
full unless said). Each tile is to its own range.

    python3 make_sheets.py

g3_latent_map.jpg: a row a revisit. Top: what is on screen, from the left the first visit's own frame at
the revisit's camera, what the engine drew when it came back, and the same chunk generated again with
the full context: the base, the adapter with the pseudo-label map, the first visit's latents put back in
the window, and those with the oracle as the condition too. Bottom: the depth: the oracle (the first
visit's labels), the engine's own at the revisit, and what the estimator reads from the four frames. The
first four rows are the pilot's fourth adapter, the last two stage A's last one.

g3_adapter_context0.jpg: one revisit with the rolling context dropped (top) and full (bottom): the base
and the adapter with the map, with its own labels, with the oracle. Without a context the adapter
changes the picture; with one it does not (the pilot's fourth adapter).
"""
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
FRAMES = HERE.parent / "eval" / "frames"
PICTURES = ["visit", "recorded", "zero", "map", "latent", "latent_oracle"]
LABELS = ["first visit, there", "engine's revisit", "base", "adapter + map", "latent map", "latent map + oracle"]
DEPTHS = ["target_oracle", "target_own", "depth_zero", "depth_map", "depth_latent", "depth_latent_oracle"]
P4, SA = "g3_pilot4_", "g3_stageA_009600_"
ROWS = [
    (f"{P4}stonehenge_lookaway/*_r2_c18_full", "pilot4: stonehenge, rollout 2"),
    (f"{P4}stonehenge_lookaway/*_r4_c18_full", "pilot4: stonehenge, rollout 4"),
    (f"{P4}wall_lookaway_all/*_r1_c18_full", "pilot4: the Great Wall, rollout 1"),
    (f"{P4}wall_lookaway_all/*_r3_c20_full", "pilot4: the Great Wall, rollout 3"),
    (f"{SA}stonehenge_lookaway/*_r2_c18_full", "stage A: stonehenge, rollout 2"),
    (f"{SA}wall_lookaway_all/*_r1_c18_full", "stage A: the Great Wall, rollout 1"),
]
CONTEXT0 = f"{P4}wall_lookaway_all/*_r3_c20_0"
CONTEXT_FULL = f"{P4}wall_lookaway_all/*_r3_c20_full"
MARGIN = 190                                                  # the row labels, on the left


def folder(pattern):
    found = sorted(FRAMES.glob(pattern))
    if len(found) != 1:
        raise SystemExit(f"{len(found)} folders match {pattern} under {FRAMES}")
    return found[0]


def sheet(rows, columns, depth_of, labels, out):
    w, h = Image.open(rows[0][0] / f"{columns[0]}.jpg").size
    tw, th = w // 2, h // 2
    page = Image.new("RGB", (MARGIN + len(columns) * tw, len(rows) * (2 * th + 32)), "white")
    draw = ImageDraw.Draw(page)
    for i, (row, text) in enumerate(rows):
        y = i * (2 * th + 32)
        draw.text((6, y + 16 + 8), text, fill="black")
        for j, name in enumerate(columns):
            page.paste(Image.open(row / f"{name}.jpg").convert("RGB").resize((tw, th)), (MARGIN + j * tw, y + 16))
            page.paste(Image.open(row / depth_of(name)).convert("RGB").resize((tw, th)), (MARGIN + j * tw, y + th + 32))
            if i == 0:
                draw.text((MARGIN + j * tw + 4, y + 2), labels[j], fill="black")
                draw.text((MARGIN + j * tw + 4, y + th + 18), "depth: " + labels[j].replace("first visit, there", "oracle"), fill="black")
    page.save(HERE / out, quality=86)
    print(out, page.size)


def main():
    sheet([(folder(p), t) for p, t in ROWS], PICTURES, lambda n: f"{DEPTHS[PICTURES.index(n)]}.png", LABELS, "g3_latent_map.jpg")
    four = ["zero", "map", "own", "oracle"]
    sheet([(folder(CONTEXT0), "no rolling context"), (folder(CONTEXT_FULL), "full context")], four, lambda n: f"depth_{n}.png",
          ["base", "adapter + map", "adapter + own labels", "adapter + oracle"], "g3_adapter_context0.jpg")


if __name__ == "__main__":
    main()
