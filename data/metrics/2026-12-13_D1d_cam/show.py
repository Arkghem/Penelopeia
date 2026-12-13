#!/usr/bin/env python3
"""D1-d for the eye: whole frames, so that the rectangle the map asked for is seen whole, and the textures
magnified. The frames are not in git (about 25 MB an evaluation); these pages are.

    python3 show.py <root>            # writes images/wall_frames.jpg, stonehenge_frames.jpg, textures_zoom.jpg

<root>/<run>_<scene>/<sample>/<kind>.jpg are the frames as train/pilot_cam.sh keeps them on the pod
(~/d1/eval/frames): run cam1..cam4, with _a2 or _a4 for the strength; scene heldout or stonehenge; kind zero,
own, wall, floor, mirror, layout. 12 December's pilot4_* (the patch entry) sit in
data/metrics/2026-12-12_D1_pilot/eval/frames. The wall asked for is the lower 70 per cent of the rows and
the middle half of the columns (train/eval_adapter.py: rows from 17 of 58 on the latent grid, columns 26 to
78): drawn red on a base; yellow is the patch that textures_zoom.jpg magnifies. Every frame is 832x464 and
is pasted 1:1; the zooms are nearest neighbour.

The base of a row is the zero-condition frame of the evaluation its second panel comes from, so those two
differ by the condition alone (the same process, the same noise). A base of another evaluation is not the
same picture on the wall with the window full (frames.py: the reference).
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WALL_SAMPLE = "006_wall_lookback_s106_r1_c11_full"
STONE_SAMPLE = "000_stonehenge_forward_s119_r0_c1_full"
STONE_SAMPLE_0 = "000_stonehenge_forward_s119_r0_c1_0"      # the one 12 December kept
ASKED = (208, 136, 624, 464)            # x0, y0, x1, y1 of the wall on the frame
ZOOM = (224, 300, 352, 380)             # the patch magnified in textures_zoom.jpg, inside ASKED
FACTOR = 4
RED, YELLOW = (235, 30, 30), (255, 215, 0)
FONTS = ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
         "/System/Library/Fonts/Supplemental/Songti.ttc", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf")


def font(size):
    for path in FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


TITLE, LABEL = font(24), font(21)
BASE = "原模型，不给条件"


def frame(root, run, scene, sample, kind):
    return Image.open(root / f"{run}_{scene}" / sample / f"{kind}.jpg").convert("RGB")


def page(root, out, title, panels, scene, sample, zoom=False):
    """panels: (label, run, kind[, sample]), three to a row. zoom: each panel is ZOOM magnified FACTOR times."""
    w, h = ((ZOOM[2] - ZOOM[0]) * FACTOR, (ZOOM[3] - ZOOM[1]) * FACTOR) if zoom else (832, 464)
    head, top = 44, 30
    sheet = Image.new("RGB", (3 * w, head + (len(panels) // 3) * (h + top) + 8), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), title, fill="black", font=TITLE)
    for i, panel in enumerate(panels):
        label, run, kind = panel[:3]
        im = frame(root, run, scene, panel[3] if len(panel) > 3 else sample, kind)
        if zoom:
            im = im.crop(ZOOM).resize((w, h), Image.NEAREST)
        x, y = (i % 3) * w, head + (i // 3) * (h + top)
        sheet.paste(im, (x, y + top))
        if kind == "zero" and not zoom:
            for box, colour, width in ((ASKED, RED, 3), (ZOOM, YELLOW, 2)):
                draw.rectangle((x + box[0], y + top + box[1], x + box[2] - 1, y + top + box[3] - 1), outline=colour, width=width)
            draw.text((x + ASKED[0] + 10, y + top + ASKED[1] - 28), "红框：图里要的是一堵 2 u 外的墙", fill=RED, font=LABEL)
        draw.text((x + 8, y + 2), label, fill="black", font=LABEL)
    sheet.save(HERE / "images" / out, quality=92)
    print(out, sheet.size)


def main(argv):
    root = Path(argv[0]).expanduser()
    cam1, cam2 = "相机入口，学习率 1e-3", "相机入口，学习率 1e-2"

    def at(name, a, context):
        return f"{name}，强度 {a}，上下文 {context}"

    patch = "第 0 层的入口（12 日第 4 组），强度 1，上下文 0"
    same = "（和右边那一格同一个进程、同一个噪声）"
    page(root, "wall_frames.jpg",
         "长城（留出），006 号样本，整幅 832×464，1:1。红框里图要的是一堵 2 u 外的墙，应当挡住后面的山和天。",
         [(f"{BASE}{same}", "cam1", "zero"), (at(cam1, 1, "满"), "cam1", "wall"), (at(cam1, 4, "满"), "cam1_a4", "wall"),
          (f"{BASE}{same}", "cam2", "zero"), (at(cam2, 1, "满"), "cam2", "wall"), (at(cam2, 4, "满"), "cam2_a4", "wall")],
         "heldout", WALL_SAMPLE)
    page(root, "stonehenge_frames.jpg",
         "巨石阵（没训练过的场景），000 号样本，整幅 1:1。红框同上。上行上下文满，下行上下文 0（12 日只留了这一块的帧）。",
         [(f"{BASE}{same}", "cam1", "zero"), (at(cam1, 1, "满"), "cam1", "wall"), (at(cam2, 1, "满"), "cam2", "wall"),
          (f"{BASE}{same}", "cam2", "zero", STONE_SAMPLE_0), (at(cam2, 4, "0"), "cam2_a4", "wall", STONE_SAMPLE_0),
          (patch, "pilot4", "wall", STONE_SAMPLE_0)],
         "stonehenge", STONE_SAMPLE)
    page(root, "textures_zoom.jpg",
         "长城，006 号样本，整幅图上黄框那一块（128×80 像素）放大 4 倍，最近邻。",
         [(BASE, "cam1", "zero"), (at(cam1, 1, "满"), "cam1", "wall"), (at(cam1, 2, "满"), "cam1_a2", "wall"),
          (at(cam1, 4, "满"), "cam1_a4", "wall"), (at(cam2, 1, "满"), "cam2", "wall"), (at(cam2, 2, "满"), "cam2_a2", "wall"),
          (at(cam2, 4, "满"), "cam2_a4", "wall"), ("第 0 层的入口（12 日第 4 组），强度 1，上下文满", "pilot4", "wall"),
          ("相机入口，错上下文 P = 1，强度 1，上下文满", "cam3", "wall")],
         "heldout", WALL_SAMPLE, zoom=True)


if __name__ == "__main__":
    main(sys.argv[1:])
