#!/usr/bin/env python3
"""D1-c's revisits as sheets, from the frames g3_revisit.py --save-frames kept. The frames are not in git
(a run's are 11 to 43 MB); the sheets are. Each tile is to its own range.

    python3 sheets.py <frames> [name ...]      # <frames>: the runs' folders, named as in lattice.py

Built on the Mac from the frames pulled over, or on the pod from where they lie (then only the sheets come
over). A sheet whose frames are not there is skipped, with a line saying so. The names:

wrong4_wall          the fourth wrong-context adapter on the Great Wall, context full, at the strength it was
                     trained with. A row a revisit (its follow against the oracle in the label); from the left:
                     the first visit's own frame at the revisit's camera, what the engine drew when it came
                     back, and the same chunk generated again: the base, the adapter with the pseudo-label
                     map, with the oracle, with its own labels. Under each: the depth (the oracle, the
                     engine's own at the revisit, what the estimator reads from the frames).
wrong4_wall_1to1     two of those rows at 1:1, a crop each: the lattice is one 2x2 patch wide, 16 pixels,
                     and does not survive being scaled down.
alpha_wrong4         the fourth adapter with the oracle at the strength it was trained with and doubled, two
                     revisits of the Great Wall and one of stonehenge.
scale_*              experiment 0: stage A's adapter (scale_wall, scale_stonehenge) and the fourth's
                     (scale_*_wrong4) with the oracle and with its own labels, at scale 1 (the context as it
                     is) and at scale 0.5 (its values halved in the cache). scale_*_1to1: one row of each at
                     1:1.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
MARGIN = 330                                                  # the row labels, on the left
WALL, STONE = "wall_lookaway_all", "stonehenge_lookaway"
WALL_ROWS = ((6, "rollout 4, chunk 18"), (9, "rollout 5, chunk 20"), (1, "rollout 1, chunk 20"))
WALL_TWO = ((6, "rollout 4, chunk 18"), (1, "rollout 1, chunk 20"))
STONE_ROWS = ((1, "rollout 2, chunk 18"), (4, "rollout 5, chunk 18"))
CROPS = ((6, "rollout 4, chunk 18", (231, 52, 601, 492), "middle"), (1, "rollout 1, chunk 20", (40, 24, 410, 464), "lower_left"))


def folder(root, run, si, context="full"):
    found = sorted(p for p in (root / run).iterdir() if p.is_dir() and p.name.startswith(f"{si:03d}_") and p.name.endswith(f"_{context}"))
    if len(found) != 1:
        raise SystemExit(f"{len(found)} folders {si:03d}_*_{context} under {root / run}")
    return found[0]


def follow(evaluation, si):
    """The row's follow against the oracle (context full), for the label."""
    path = Path(evaluation)
    if not path.is_file():
        return None
    rows = [r for r in json.loads(path.read_text())["rows"] if r["context"] == "full"]
    return rows[si].get("follow_oracle") if si < len(rows) else None


def text(v):
    return "" if v is None else f", follow {v:+.2f}".replace("-", "\u2212")


def sheet(rows, columns, out, crop=None):
    """rows: [(label, {column key: folder})]. columns: [(key, picture, depth picture or None, label)]."""
    w, h = Image.open(rows[0][1][columns[0][0]] / f"{columns[0][1]}.jpg").size
    if crop is not None:
        w, h = crop[2] - crop[0], crop[3] - crop[1]
    else:
        w, h = w // 2, h // 2
    has_depth = any(c[2] for c in columns)
    row_h = h * (2 if has_depth else 1) + 12
    page = Image.new("RGB", (MARGIN + len(columns) * w, len(rows) * row_h + 16), "white")
    draw = ImageDraw.Draw(page)
    for i, (label, cells) in enumerate(rows):
        y = 16 + i * row_h
        draw.text((6, y + 8), label, fill="black")
        for j, (key, name, depth, column) in enumerate(columns):
            im = Image.open(cells[key] / f"{name}.jpg").convert("RGB")
            page.paste(im.crop(crop) if crop is not None else im.resize((w, h)), (MARGIN + j * w, y))
            if depth:
                d = Image.open(cells[key] / f"{depth}.png").convert("RGB")
                page.paste(d.crop(crop) if crop is not None else d.resize((w, h)), (MARGIN + j * w, y + h + 12))
            if i == 0:
                draw.text((MARGIN + j * w + 4, y - 12), column, fill="black")
    page.save(HERE / out, quality=88)
    print(out, page.size)


def g3(evaluation, weight, s):
    return HERE.parent / evaluation / f"g3_{weight}_{s}.json"


def wrong4(root):
    run, ev = f"wrong4_1200_{WALL}", g3("g3curve", "wrong4_001200", WALL)
    rows = [(f"the Great Wall, {r}{text(follow(ev, si))}\nroughness {LATTICE.get((run, WALL, si), '')}", {"f": folder(root, run, si)})
            for si, r in WALL_ROWS]
    columns = [("f", "visit", "target_oracle", "first visit, there"), ("f", "recorded", "target_own", "engine's revisit"),
               ("f", "zero", "depth_zero", "base"), ("f", "map", "depth_map", "adapter + map"),
               ("f", "oracle", "depth_oracle", "adapter + oracle"), ("f", "own", "depth_own", "adapter + own labels")]
    sheet(rows, columns, "wrong4_wall.jpg")
    four = [("f", "zero", "depth_zero", "base"), ("f", "map", "depth_map", "adapter + map"),
            ("f", "oracle", "depth_oracle", "adapter + oracle"), ("f", "own", "depth_own", "adapter + own labels")]
    for si, r, box, tag in CROPS:
        sheet([(f"the Great Wall, {r}, 1:1, {tag.replace('_', ' ')}", {"f": folder(root, run, si)})], four, f"wrong4_wall_1to1_{tag}.jpg", crop=box)


def alpha(root):
    run, ev = f"wrong4_1200_{WALL}", g3("g3curve", "wrong4_001200", WALL)
    run_a2, ev_a2 = f"wrong4_a2_{WALL}", g3("g3alpha", "wrong4_a2", WALL)
    rows = [(f"the Great Wall, {r}, at 1{text(follow(ev, si))}, at 2{text(follow(ev_a2, si))}",
             {"a1": folder(root, run, si), "a2": folder(root, run_a2, si)}) for si, r in WALL_TWO]
    run_s, ev_s = f"wrong4_1200_{STONE}", g3("g3curve", "wrong4_001200", STONE)
    run_s2, ev_s2 = f"wrong4_a2_{STONE}", g3("g3alpha", "wrong4_a2", STONE)
    rows.append((f"stonehenge, {STONE_ROWS[0][1]}, at 1{text(follow(ev_s, 1))}, at 2{text(follow(ev_s2, 1))}",
                 {"a1": folder(root, run_s, 1), "a2": folder(root, run_s2, 1)}))
    sheet(rows, [("a1", "visit", "target_oracle", "first visit, there"), ("a1", "recorded", "target_own", "engine's revisit"),
                 ("a1", "zero", "depth_zero", "base"), ("a1", "oracle", "depth_oracle", "adapter + oracle, strength 1"),
                 ("a2", "oracle", "depth_oracle", "adapter + oracle, strength 2")], "alpha_wrong4.jpg")


def scale(root, name, weight, one, half):
    for s, scene, revisits in ((WALL, "wall", WALL_TWO), (STONE, "stonehenge", STONE_ROWS[:1])):
        ev1, ev5 = g3("g3scalefr", weight, s), g3("g3scalefr", f"{weight}_s0.5", s)
        rows = [(f"{scene}, {r}: at 1{text(follow(ev1, si))}, at 0.5{text(follow(ev5, si))}\nroughness at 0.5 {LATTICE.get((half.format(s=s), s, si), '')}",
                 {"s1": folder(root, one.format(s=s), si), "s5": folder(root, half.format(s=s), si)}) for si, r in revisits]
        at = lambda k, tag: [(k, "zero", "depth_zero", f"base, scale {tag}"), (k, "oracle", "depth_oracle", f"adapter + oracle, scale {tag}"),
                             (k, "own", "depth_own", f"adapter + own labels, scale {tag}")]
        sheet(rows, [("s1", "visit", "target_oracle", "first visit, there"), ("s1", "recorded", "target_own", "engine's revisit")]
              + at("s1", "1") + at("s5", "0.5"), f"scale_{scene}{name}.jpg")
        si, r, box, tag = CROPS[0] if s == WALL else (revisits[0][0], revisits[0][1], (231, 52, 601, 492), "middle")
        sheet([(f"{scene}, {r}, 1:1: scale 1{text(follow(ev1, si))}, scale 0.5{text(follow(ev5, si))}",
                {"s1": folder(root, one.format(s=s), si), "s5": folder(root, half.format(s=s), si)})],
              at("s1", "1") + at("s5", "0.5"), f"scale_{scene}{name}_1to1.jpg", crop=box)


BUILDERS = {
    "wrong4_wall": lambda root: wrong4(root),
    "alpha_wrong4": lambda root: alpha(root),
    "scale": lambda root: scale(root, "", "stageA_009600", "stageA_s1_{s}", "stageA_s0.5_{s}"),
    "scale_wrong4": lambda root: scale(root, "_wrong4", "wrong4", "wrong4_s1_{s}", "wrong4_s0.5_{s}"),
}

LATTICE = {}                                                  # (run, set, si) -> "3.1 (map) / 2.7 (oracle)", from lattice.json


def load_lattice():
    path = HERE / "lattice.json"
    if path.is_file():
        for run, d in json.loads(path.read_text()).items():
            for f in d["frames"]:
                if f["context"] == "full":
                    LATTICE[(run, d["set"], f["si"])] = f"{f['map']:.1f} (map) / {f['oracle']:.1f} (oracle)"


def main(argv=None):
    load_lattice()
    argv = argv or sys.argv
    root = Path(argv[1]).expanduser()
    for name in (argv[2:] or list(BUILDERS)):
        try:
            BUILDERS[name](root)
        except (OSError, SystemExit, StopIteration) as e:       # frames not there: not this sheet's day
            print(f"{name}: skipped, {e}")


if __name__ == "__main__":
    main()
