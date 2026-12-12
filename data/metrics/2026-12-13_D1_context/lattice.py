#!/usr/bin/env python3
"""What the pictures that follow the map look like. The follow is read from the depth an estimator sees in the
picture; a picture can carry the map's layout and still be no picture: the adapter gets the depth in by a
lattice of dots one 2x2 patch wide (16 px), as the first alpha runs showed (2026-12-12_D1_g3/images/g3_alpha.jpg).
Measured here as roughness: the mean absolute second difference of the luminance along x and along y, as a share
of the luminance's spread, of the adapter's picture over that of the base's picture of the same row (the same
noise, no condition: 1.00 is as smooth as the base). Clean pictures are 0.9 to 1.2; a lattice 2 and more.

    python3 lattice.py <frames>     # writes lattice.md and lattice.json next to itself

<frames> holds the frames of the runs below as the pod keeps them (g3_revisit.py --save-frames):
<run>/<set>/<si>_<rollout>_c<chunk>_<context>/ with zero.jpg, map.jpg and oracle.jpg. The evaluations they
belong to are in this folder and in ../2026-12-12_D1_g3/eval. The frames are not in git (a run's are 12 to
43 MB): the sheets in images/ and lattice.json are.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2026-12-12_D1_g3" / "eval"
GATE = 0.05
LATTICE = 1.5                      # a picture at least half again as rough as the base's
RUNS = (                           # (run under <frames>, evaluation, what it is)
    ("pilot4_a2_{s}", OLD / "g3_pilot4_a2_{s}.json", "试超参第 4 组，强度乘 2（12 日）"),
    ("stageA_a2_{s}", OLD / "g3_stageA_009600_a2_{s}.json", "阶段 A，强度乘 2（12 日）"),
    ("wrong1_1200_{s}", HERE / "g3curve" / "g3_wrong1_001200_{s}.json", "第 1 组（P = 0.15），1200 步"),
    ("wrong2_1200_{s}", HERE / "g3curve" / "g3_wrong2_001200_{s}.json", "第 2 组（P = 0.3），1200 步"),
    ("wrong3_1200_{s}", HERE / "g3curve" / "g3_wrong3_001200_{s}.json", "第 3 组（P = 0.6），1200 步"),
    ("wrong4_1200_{s}", HERE / "g3curve" / "g3_wrong4_001200_{s}.json", "第 4 组（P = 1.0），1200 步"),
    ("wrong3_a2_{s}", HERE / "g3alpha" / "g3_wrong3_a2_{s}.json", "第 3 组，强度乘 2"),
    ("wrong4_a2_{s}", HERE / "g3alpha" / "g3_wrong4_a2_{s}.json", "第 4 组，强度乘 2"),
    ("stageA_s1_{s}", HERE / "g3scalefr" / "g3_stageA_009600_{s}.json", "阶段 A，系数 1"),
    ("stageA_s0.5_{s}", HERE / "g3scalefr" / "g3_stageA_009600_s0.5_{s}.json", "阶段 A，系数 0.5"),
    ("wrong4_s1_{s}", HERE / "g3scalefr" / "g3_wrong4_{s}.json", "第 4 组，系数 1（重评）"),
    ("wrong4_s0.5_{s}", HERE / "g3scalefr" / "g3_wrong4_s0.5_{s}.json", "第 4 组，系数 0.5"),
)
SETS = (("wall_lookaway_all", "长城"), ("stonehenge_lookaway", "巨石阵"))


def roughness(jpg):
    im = np.asarray(Image.open(jpg).convert("L"), dtype=np.float64)[8:-8, 8:-8]
    sd = im.std() + 1e-9
    return (float(np.abs(im[:, 2:] - 2 * im[:, 1:-1] + im[:, :-2]).mean() / sd),
            float(np.abs(im[2:, :] - 2 * im[1:-1, :] + im[:-2, :]).mean() / sd))


def ratio(a, b):
    return max(a[i] / b[i] for i in (0, 1))


def rows_of(folder):
    """One entry per folder of frames: the row's number in its evaluation and the roughness of the adapter's
    pictures over the base's."""
    out = []
    for f in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "zero.jpg").is_file()):
        base = roughness(f / "zero.jpg")
        out.append(dict(folder=f.name, si=int(f.name[:3]), context=f.name.rsplit("_", 1)[1],
                        map=ratio(roughness(f / "map.jpg"), base), oracle=ratio(roughness(f / "oracle.jpg"), base)))
    return out


def main(argv=None):
    frames_root = Path(argv[1] if argv and len(argv) > 1 else HERE / "frames").expanduser()
    out, lines = {}, ["| 评测 | 集合 | 有帧的行（上下文满） | 对完美图过 +0.05 的行 | 其中盖着点阵的 | 点阵比的中位数：带图 / 带完美图 |",
                      "|---|---|---|---|---|---|"]
    for run, evaluation, label in RUNS:
        for s, scene in SETS:
            folder, path = frames_root / run.format(s=s), Path(str(evaluation).format(s=s))
            if not folder.is_dir() or not path.is_file():
                continue
            frames = [r for r in rows_of(folder) if r["context"] == "full"]
            rows = json.loads(path.read_text())["rows"]
            full = [r for r in rows if r["context"] == "full"]            # in the order they were made, a row a revisit
            follow = {i: r.get("follow_oracle") for i, r in enumerate(full)}
            for f in frames:
                f["follow_oracle"] = follow.get(f["si"])
            have = [f for f in frames if f["follow_oracle"] is not None]
            over = [f for f in have if f["follow_oracle"] >= GATE]
            latt = [f for f in over if f["oracle"] >= LATTICE or f["map"] >= LATTICE]
            out[run.format(s=s)] = dict(label=label, set=s, frames=frames, rows_over=len(over), lattice=len(latt))
            med = lambda k: "—" if not have else f"{np.median([f[k] for f in have]):.2f}"
            lines.append(f"| {label} | {scene} | {len(have)} | {len(over)} | {len(latt)} | {med('map')} / {med('oracle')} |")
    (HERE / "lattice.md").write_text("\n".join(lines) + "\n")
    (HERE / "lattice.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv)
