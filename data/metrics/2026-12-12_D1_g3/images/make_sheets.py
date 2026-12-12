#!/usr/bin/env python3
"""G3's revisits as two sheets, from the frames g3_revisit.py --save-frames kept (eval/frames/, context
full unless said). Each tile is to its own range.

    python3 make_sheets.py

g3_latent_map.jpg: a row a revisit. Top: what is on screen, from the left the first visit's own frame at
the revisit's camera, what the engine drew when it came back, and the same chunk generated again with
the full context: the base, the adapter with the pseudo-label map, the first visit's latents put back in
the window, and those with the oracle as the condition too. Bottom: the depth: the oracle (the first
visit's labels), the engine's own at the revisit, and what the estimator reads from the four frames.

g3_adapter_context0.jpg: one revisit with the rolling context dropped (top) and full (bottom): the base
and the adapter with the map, with its own labels, with the oracle. Without a context the adapter
changes the picture; with one it does not.
"""
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
FRAMES = HERE.parent / "eval" / "frames"
PICTURES = ["visit", "recorded", "zero", "map", "latent", "latent_oracle"]
LABELS = ["first visit, there", "engine's revisit", "base", "adapter + map", "latent map", "latent map + oracle"]
DEPTHS = ["target_oracle", "target_own", "depth_zero", "depth_map", "depth_latent", "depth_latent_oracle"]
ROWS = ["*_stonehenge_lookaway_s128_r2_c18_full", "*_stonehenge_lookaway_s128_r4_c18_full",
        "*_wall_lookaway_s129_r1_c18_full", "*_wall_lookaway_s129_r3_c20_full"]
CONTEXT0 = "*_wall_lookaway_s129_r3_c20_0"


def folder(pattern):
    found = sorted(FRAMES.glob(pattern))
    if not found:
        raise SystemExit(f"no {pattern} under {FRAMES}")
    return found[-1] if len(found) > 1 else found[0]          # the later evaluation's frames, when two are kept


def tile(image, tw, th):
    return image.convert("RGB").resize((tw, th))


def sheet(rows, columns, depth_of, labels, out):
    w, h = Image.open(rows[0] / f"{columns[0]}.jpg").size
    tw, th = w // 2, h // 2
    page = Image.new("RGB", (len(columns) * tw, len(rows) * (2 * th + 32)), "white")
    draw = ImageDraw.Draw(page)
    for i, row in enumerate(rows):
        y = i * (2 * th + 32)
        for j, name in enumerate(columns):
            page.paste(tile(Image.open(row / f"{name}.jpg"), tw, th), (j * tw, y + 16))
            page.paste(tile(Image.open(row / depth_of(name)), tw, th), (j * tw, y + th + 32))
            if i == 0:
                draw.text((j * tw + 4, y + 2), labels[j], fill="black")
                draw.text((j * tw + 4, y + th + 18), "depth: " + labels[j].replace("first visit, there", "oracle"), fill="black")
    page.save(HERE / out, quality=86)
    print(out, page.size)


def main():
    sheet([folder(p) for p in ROWS], PICTURES, lambda n: f"{DEPTHS[PICTURES.index(n)]}.png", LABELS, "g3_latent_map.jpg")
    four = ["zero", "map", "own", "oracle"]
    sheet([folder(CONTEXT0), folder(ROWS[3])], four, lambda n: f"depth_{n}.png",
          ["base", "adapter + map", "adapter + own labels", "adapter + oracle"], "g3_adapter_context0.jpg")


if __name__ == "__main__":
    main()
