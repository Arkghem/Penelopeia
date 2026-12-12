#!/usr/bin/env python3
"""The pictures of the camera entry's pilot (D1-d), read with the two measures of
data/metrics/2026-12-13_D1_context/lattice.py: the roughness of an adapter's picture over the base's picture
of the same sample (1.00 is as smooth as the base; from ROUGH = 1.5 on it is covered) and the period Q
(above Q_LATTICE = 0: a regular lattice). A picture is covered when either says so.

    python3 pictures.py <frames root> [name ...]         # G2: pictures.json and pictures.md next to this file
    python3 pictures.py <frames root> --g3 [name ...]   # G3: g3_pictures.json and g3_pictures.md

G2's frames are as eval_adapter.py --save-frames keeps them (train/pilot_cam.sh): <frames root>/<name>/
<si>_<rollout>_c<chunk>_<context>/ with zero.jpg, own.jpg, wall.jpg, floor.jpg, mirror.jpg, layout.jpg;
<name> is cam<N>, or cam<N>_a<alpha>, then _heldout (the wall) or _stonehenge. Without names every folder
under the root is read. G3's are as g3_revisit.py --save-frames keeps them (train/g3_runs.sh FRAMES=1):
<frames root>/g3_<name>_<set>/<si>_<rollout>_c<chunk>_<context>/ with zero, map, oracle, own, visit,
recorded, prev. Run it where the frames are (the pod): numpy and Pillow. The JSON comes back; the frames
do not (2026-12-13: 0.16 MB/s).

What comes out is only the picture. Whether the picture follows the map is the evaluation's own number
(train/eval_adapter.py, train/g3_revisit.py: the JSON next to the frames' parent).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "2026-12-13_D1_context"):
    if (p / "lattice.py").is_file():
        sys.path.insert(0, str(p))
        break
import lattice as L  # noqa: E402

G2 = ("own", "wall", "floor", "mirror", "layout")


def covered(r, keys):
    return any(r.get(k, 0.0) >= L.ROUGH or r.get(f"Q_{k}", -1.0) > L.Q_LATTICE for k in keys)


def g2_folder(f):
    base = L.roughness(L.luminance(f / "zero.jpg"))
    r = dict(folder=f.name, si=int(f.name[:3]), context=f.name.rsplit("_", 1)[1], Q_zero=L.period(L.luminance(f / "zero.jpg"))[0])
    for k in G2:
        if (f / f"{k}.jpg").is_file():
            im = L.luminance(f / f"{k}.jpg")
            r[k] = L.ratio(L.roughness(im), base)
            r[f"Q_{k}"], r[f"period_{k}"] = L.period(im)
    return r


def g2(frames_root, names):
    out = {}
    for name in names:
        folder = frames_root / name
        if not L.frames_root_has(folder):
            continue
        out[name] = [g2_folder(f) for f in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "zero.jpg").is_file())]
    return out


def g3(frames_root, names):
    out = {}
    for name in names:
        folder = frames_root / name
        if not L.frames_root_has(folder):
            continue
        rows = L.rows_of(folder)
        out[name] = dict(frames=rows, by_context={
            c: dict(rows=len([r for r in rows if r["context"] == c]),
                    covered=int(sum(covered(r, ("map", "oracle")) for r in rows if r["context"] == c)),
                    periodic=int(sum(L.periodic(r) for r in rows if r["context"] == c)),
                    own_covered=int(sum(covered(r, ("own",)) for r in rows if r["context"] == c)))
            for c in sorted({r["context"] for r in rows}, key=str)})
    return out


def num(x, digits=2, sign=False):
    return f"{x:+.{digits}f}".replace("-", "\u2212") if sign else f"{x:.{digits}f}".replace("-", "\u2212")


def median(rows, key, digits=2, sign=False):
    return "—" if not rows or key not in rows[0] else num(float(np.median([r[key] for r in rows])), digits, sign)


def g2_table(out):
    lines = ["| 评测 | 上下文 | 画面 | 墙：盖着 / 带周期 | 自己的标签：盖着 | 粗糙比的中位数：own / 墙 / 地面 / 镜像 / 布局 | Q 的中位数：墙 | 原模型的 Q 最大 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, rows in out.items():
        for context in sorted({r["context"] for r in rows}, key=str):
            have = [r for r in rows if r["context"] == context]
            lines.append(
                f"| {name} | {context} | {len(have)} | {sum(covered(r, ('wall',)) for r in have)} / "
                f"{sum(r.get('Q_wall', -1.0) > L.Q_LATTICE for r in have)} | {sum(covered(r, ('own',)) for r in have)} | "
                f"{' / '.join(median(have, k) for k in G2)} | {median(have, 'Q_wall', 3, True)} | "
                f"{num(max(r['Q_zero'] for r in have), 4, True)} |")
    return lines


def g3_table(out):
    lines = ["| 评测 | 上下文 | 有帧的行 | 盖着（带图或带完美图） | 带周期 | 条件是自己标签的图里盖着 | 粗糙比的中位数：带图 / 带完美图 |",
             "|---|---|---|---|---|---|---|"]
    for name, d in out.items():
        for context, c in d["by_context"].items():
            have = [r for r in d["frames"] if r["context"] == context]
            lines.append(f"| {name} | {context} | {c['rows']} | {c['covered']} | {c['periodic']} | {c['own_covered']} | "
                         f"{median(have, 'map')} / {median(have, 'oracle')} |")
    return lines


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    is_g3 = "--g3" in argv
    argv = [a for a in argv if a != "--g3"]
    frames_root = Path(argv[0]).expanduser()
    prefix = "g3_cam" if is_g3 else "cam"
    names = argv[1:] or sorted(p.name for p in frames_root.iterdir() if p.is_dir() and p.name.startswith(prefix))
    if is_g3:
        out, stem = g3(frames_root, names), "g3_pictures"
        lines = g3_table(out)
    else:
        out, stem = g2(frames_root, names), "pictures"
        lines = g2_table(out)
    (HERE / f"{stem}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (HERE / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
