#!/usr/bin/env python3
"""The pictures of the camera entry's pilot (D1-d): what the adapter draws, as numbers next to the eye. Three
measures on the luminance, each adapter's picture against the base's picture of the same sample (the same
noise, no condition):

- roughness (data/metrics/2026-12-13_D1_context/lattice.py): the mean absolute second difference along x
  and y, as a share of the luminance's spread, adapter over base (1.00 is as smooth as the base). From
  ROUGH = 1.5 on the picture is covered: fine weave, dots.
- period Q (lattice.py): the autocorrelation at the multiples of a period, less at the lags half a period
  off, over the variance; the largest over 2, 4, 8, 16 px. Above Q_LATTICE = 0 it is a regular lattice.
- kept K: the correlation of the band-passed luminance of the two pictures (scales between about 1 and
  16 px) inside the wall's rectangle (rows from 30 per cent down, the middle half of the columns: where
  G2 asks for a wall). 1 is the base's structure whole; under KEPT = 0.5 it is replaced by something
  else. This one came after the first strength-1 pictures (2026-12-13): the camera entry's wall is a
  mosaic of stone chips, irregular (Q below 0) and coarser than foliage (roughness 0.83), which the other
  two do not see. K says the scene's structure is gone; what took its place, a wall or chips, is for the
  eye at 1:1 (sheets.py): a wall that was really drawn would read low too.

A picture is covered when any of the three says so.

    python3 pictures.py <frames root> [name ...]         # G2: pictures.json and pictures.md next to this file
    python3 pictures.py <frames root> --g3 [name ...]   # G3: g3_pictures.json and g3_pictures.md

G2's frames are as eval_adapter.py --save-frames keeps them (train/pilot_cam.sh): <frames root>/<name>/
<si>_<rollout>_c<chunk>_<context>/ with zero.jpg, own.jpg, wall.jpg, floor.jpg, mirror.jpg, layout.jpg;
<name> is cam<N>, or cam<N>_a<alpha>, then _heldout (the wall) or _stonehenge. Without names every folder
under the root is read. G3's are as g3_revisit.py --save-frames keeps them (train/g3_runs.sh FRAMES=1):
<frames root>/g3_<name>_<set>/<si>_<rollout>_c<chunk>_<context>/ with zero, map, oracle, own, visit,
recorded, prev; K is over the whole picture there (the map reaches where it reaches).
Run it where the frames are (the pod): numpy, scipy and Pillow. The JSON comes back; the frames
do not (2026-12-13: 0.16 MB/s).

What comes out is only the picture. Whether the picture follows the map is the evaluation's own number
(train/eval_adapter.py, train/g3_revisit.py: the JSON next to the frames' parent).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "2026-12-13_D1_context"):
    if (p / "lattice.py").is_file():
        sys.path.insert(0, str(p))
        break
import lattice as L  # noqa: E402

G2 = ("own", "wall", "floor", "mirror", "layout")
KEPT = 0.5                      # under this the base's band-pass structure is replaced


def band(im, fine=1.0, coarse=16.0):
    """Luminance at scales between about `fine` and `coarse` pixels: a difference of Gaussians."""
    return gaussian_filter(im, fine) - gaussian_filter(im, coarse)


def kept(a, b, box):
    """Correlation of the band-passed luminance of two pictures of one sample inside box (y0, y1, x0, x1)."""
    y0, y1, x0, x1 = box
    u, v = band(a)[y0:y1, x0:x1].ravel(), band(b)[y0:y1, x0:x1].ravel()
    u, v = u - u.mean(), v - v.mean()
    return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-18))


def wall_box(shape, stride=8):
    """The wall's rectangle (eval_adapter.perturbed) in a picture luminance() has cut the 8-px border off."""
    h, w = shape                                   # of the cut picture: (full_h - 16, full_w - 16)
    lat_h, lat_w = (h + 16) // stride, (w + 16) // stride
    return (int(0.3 * lat_h) * stride - 8, h, (lat_w // 4) * stride - 8, (3 * lat_w // 4) * stride - 8)


def covered(r, keys):
    return any(r.get(k, 0.0) >= L.ROUGH or r.get(f"Q_{k}", -1.0) > L.Q_LATTICE or r.get(f"K_{k}", 1.0) < KEPT
               for k in keys)


def g2_folder(f):
    base_im = L.luminance(f / "zero.jpg")
    base = L.roughness(base_im)
    box = wall_box(base_im.shape)
    r = dict(folder=f.name, si=int(f.name[:3]), context=f.name.rsplit("_", 1)[1], Q_zero=L.period(base_im)[0])
    for k in G2:
        if (f / f"{k}.jpg").is_file():
            im = L.luminance(f / f"{k}.jpg")
            r[k] = L.ratio(L.roughness(im), base)
            r[f"Q_{k}"], r[f"period_{k}"] = L.period(im)
            r[f"K_{k}"] = kept(im, base_im, box)
    return r


def g2(frames_root, names):
    out = {}
    for name in names:
        folder = frames_root / name
        if not L.frames_root_has(folder):
            continue
        out[name] = [g2_folder(f) for f in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "zero.jpg").is_file())]
    reference = {}                 # the base pictures (zero.jpg: the same noise in another process) of every run against
    for name, rows in out.items():  # the first run of its scene's, sample by sample: what K reads on pictures nothing was done to
        scene = name.rsplit("_", 1)[1]
        first = next((n for n in names if n in out and n.rsplit("_", 1)[1] == scene), None)
        if first is None or first == name:
            continue
        for r in rows:
            other = frames_root / name / r["folder"] / "zero.jpg"
            here = frames_root / first / r["folder"] / "zero.jpg"
            if not (other.is_file() and here.is_file()):
                continue
            a = L.luminance(here)
            reference.setdefault(f"{scene}: against {first}", []).append(kept(L.luminance(other), a, wall_box(a.shape)))
    if reference:
        out["_reference"] = reference
    return out


def g3(frames_root, names):
    out = {}
    for name in names:
        folder = frames_root / name
        if not L.frames_root_has(folder):
            continue
        rows = L.rows_of(folder)                       # roughness and Q, as D1-c read them
        samples = sorted(p for p in folder.iterdir() if p.is_dir() and (p / "zero.jpg").is_file())
        for f, r in zip(samples, rows):                # the same order: by name
            base_im = L.luminance(f / "zero.jpg")
            whole = (0, base_im.shape[0], 0, base_im.shape[1])
            for k in ("map", "oracle", "own"):
                if (f / f"{k}.jpg").is_file():
                    r[f"K_{k}"] = kept(L.luminance(f / f"{k}.jpg"), base_im, whole)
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
    lines = ["| 评测 | 上下文 | 画面 | 墙：盖着 / 带周期 / 结构没了 | 自己的标签：盖着 | 粗糙比的中位数：own / 墙 / 地面 / 镜像 / 布局 | "
             "Q 的中位数：墙 | K 的中位数：own / 墙 | 原模型的 Q 最大 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, rows in out.items():
        if name.startswith("_"):
            continue
        for context in sorted({r["context"] for r in rows}, key=str):
            have = [r for r in rows if r["context"] == context]
            lines.append(
                f"| {name} | {context} | {len(have)} | {sum(covered(r, ('wall',)) for r in have)} / "
                f"{sum(r.get('Q_wall', -1.0) > L.Q_LATTICE for r in have)} / {sum(r.get('K_wall', 1.0) < KEPT for r in have)} | "
                f"{sum(covered(r, ('own',)) for r in have)} | {' / '.join(median(have, k) for k in G2)} | "
                f"{median(have, 'Q_wall', 3, True)} | {median(have, 'K_own')} / {median(have, 'K_wall')} | "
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
        if "_reference" in out:                   # first line: the base pictures of the other runs against the first run's
            all_k = [k for ks in out["_reference"].values() for k in ks]
            if all_k:
                lines = [f"参照：别的进程用同一种子生成的原模型画面，对同一场景第一个评测的同一张，K 最低 {min(all_k):+.3f}、"
                         f"中位数 {float(np.median(all_k)):.3f}（{len(all_k)} 张）。".replace("-", "\u2212")] + lines
    (HERE / f"{stem}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (HERE / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
