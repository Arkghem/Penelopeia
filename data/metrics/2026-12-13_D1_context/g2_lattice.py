#!/usr/bin/env python3
"""The pictures of G2 (the synthetic conditions: a wall 2 u out, a floor, a mirror) as they were kept on
12 December, read with the two measures of lattice.py. 12 December read the wall as "a flat board with the
scene's texture on it"; at 1:1 it is a lattice of soft bumps one token wide, at the strength the adapter was
trained with.

    python3 g2_lattice.py          # writes g2_lattice.md, g2_lattice.json and images/g2_wall_1to1.jpg

The frames are ../2026-12-12_D1_pilot/eval/frames (the fourth configuration, strength 1: five pictures a
sample) and eval/frames_alpha (strengths 1, 2 and 4: zero, own, wall): not in git. The sheets of 12 December
are ../2026-12-12_D1_pilot/images/g2_pilot4_conditions.jpg, g2_pilot4_alpha.jpg.
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw

import lattice as L

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "2026-12-12_D1_pilot" / "eval"
RUNS = (                        # (folder, configuration, strength, evaluation)
    (PILOT / "frames" / "pilot4_heldout", 4, 1, "留出的长城"), (PILOT / "frames" / "pilot4_stonehenge", 4, 1, "巨石阵"),
    (PILOT / "frames_alpha" / "pilot1_heldout", 1, 1, "留出的长城"), (PILOT / "frames_alpha" / "pilot1_a2_heldout", 1, 2, "留出的长城"),
    (PILOT / "frames_alpha" / "pilot4_a2_heldout", 4, 2, "留出的长城"),          # frames_alpha's pilot4_heldout is frames' again
    (PILOT / "frames_alpha" / "pilot4_a4_heldout", 4, 4, "留出的长城"),
)
PICTURES = ("own", "wall", "floor", "mirror")
SAMPLE = "000_wall_forward_s102_r0_c1_full"          # the wall's sample on the sheets of 12 December
MINUS = str.maketrans("-", "\u2212")


def read(folder):
    """The roughness over the base's and Q of each picture there is."""
    base = L.roughness(L.luminance(folder / "zero.jpg"))
    r = {"zero": L.period(L.luminance(folder / "zero.jpg"))[0]}
    for k in PICTURES:
        if (folder / f"{k}.jpg").is_file():
            im = L.luminance(folder / f"{k}.jpg")
            r[k] = L.ratio(L.roughness(im), base)
            r[f"Q_{k}"], r[f"period_{k}"] = L.period(im)
    return r


def one_to_one():
    """images/g2_wall_1to1.jpg: the base and the wall at the strengths 1, 2 and 4, 1:1, where the wall stands."""
    frames, alpha = PILOT / "frames", PILOT / "frames_alpha"
    tiles = [("base", frames / "pilot4_heldout" / SAMPLE / "zero.jpg"), ("wall, strength 1", frames / "pilot4_heldout" / SAMPLE / "wall.jpg"),
             ("wall, strength 2", alpha / "pilot4_a2_heldout" / SAMPLE / "wall.jpg"), ("wall, strength 4", alpha / "pilot4_a4_heldout" / SAMPLE / "wall.jpg")]
    box = (300, 110, 620, 410)
    w, h = box[2] - box[0], box[3] - box[1]
    page = Image.new("RGB", (len(tiles) * w, h + 16), "white")
    draw = ImageDraw.Draw(page)
    for i, (label, path) in enumerate(tiles):
        page.paste(Image.open(path).convert("RGB").crop(box), (i * w, 16))
        draw.text((i * w + 4, 2), label, fill="black")
    page.save(HERE / "images" / "g2_wall_1to1.jpg", quality=90)
    print("g2_wall_1to1.jpg", page.size)


def main():
    out, rows = {}, []
    for folder, n, alpha, what in RUNS:
        for f in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "zero.jpg").is_file()):
            r = read(f)
            rough = " / ".join(f"{r[k]:.2f}" if k in r else "—" for k in PICTURES)
            q = " / ".join(f"{r['Q_' + k]:+.3f}".translate(MINUS) if k in r else "—" for k in PICTURES)
            sample = f.name.split("_", 1)[1].rsplit("_", 1)[0]
            rows.append(f"| 第 {n} 组 | {alpha} | {what}，{sample} | {f.name.rsplit('_', 1)[1]} | {rough} | {q} | {r.get('period_wall', '—')} |")
            out[f"{folder.parent.name}/{folder.name}/{f.name}"] = r
    walls = [v for v in out.values() if "wall" in v]
    rough = sum(v["wall"] >= L.ROUGH for v in walls)
    periodic = sum(v["Q_wall"] > L.Q_LATTICE for v in walls)
    zero_max = max(v["zero"] for v in out.values())
    head = (f"墙的 {len(walls)} 张里 {rough} 张的粗糙比在 {L.ROUGH} 以上，{periodic} 张带周期（Q 大于 0）；"
            f"原模型的 {len(out)} 张里 Q 最大是 {zero_max:+.4f}。").translate(MINUS)
    lines = [head, "", "| 适配器 | 强度 | 样本 | 上下文 | 粗糙比：own / 墙 / 地面 / 镜像 | Q：own / 墙 / 地面 / 镜像 | 墙的周期（像素） |",
             "|---|---|---|---|---|---|---|"] + rows
    (HERE / "g2_lattice.md").write_text("\n".join(lines) + "\n")
    (HERE / "g2_lattice.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))
    one_to_one()


if __name__ == "__main__":
    main()
