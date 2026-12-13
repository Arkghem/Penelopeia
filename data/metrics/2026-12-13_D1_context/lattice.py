#!/usr/bin/env python3
"""What the pictures an adapter draws from a map look like. The follow is read from the depth an estimator
sees in the picture; a picture can carry the map's layout and still be no picture. The adapter never draws
the map: over the picture it lays a texture, whose look depends on how hard it pushes: a lattice of dots one
2x2 patch wide (16 px, a token: patch_embedding's patch), a weave of 2 to 4 px, now and then small cyan
patches. The depth estimator reads that texture; now and then what it reads goes with the map ("follows").

Two measures on the luminance, over the picture without its 8-pixel border:

- roughness, which decides: the mean absolute second difference along x and along y, as a share of the
  luminance's spread, of the adapter's picture over that of the base's picture of the same row (the same
  noise, no condition: 1.00 is as smooth as the base). A row is covered when its picture with the map or
  with the oracle is ROUGH times the base's or more. Clean pictures are 0.9 to 1.2 (the base's, the first
  visit's, the engine's: no reference; the adapter's with its own labels: 1.0 to 1.3 in most rows). The
  measure does not know a texture from a picture that is only less hazy than the base's.
- period Q, a second reading that needs no reference: for a period p the autocorrelation averaged over the
  multiples of p up to 32 pixels, less that over the lags half a period off, over the variance, along x and
  along y summed (the mean taken out of each row, and of each column); the largest over p = 2, 4, 8, 16. A
  natural picture's autocorrelation falls smoothly with the lag, so Q is below 0; a regular lattice comes
  back at its period. It catches the soft 16-pixel lattice of 12 December's G2 at strength 1, which the
  roughness misses (bumps, not dots: 0.83), and misses weaves and grains that are not regular.

    python3 lattice.py <frames> [--elsewhere <json>]     # writes lattice.md and lattice.json next to itself

<frames> holds the frames of the runs below as the pod keeps them (g3_revisit.py --save-frames):
<run>/<set>/<si>_<rollout>_c<chunk>_<context>/ with zero.jpg, map.jpg, oracle.jpg, own.jpg. The evaluations
they belong to are in this folder and in ../2026-12-12_D1_g3/eval. The frames are not in git (a run's are
11 to 43 MB): the sheets in images/ and lattice.json are.

--elsewhere <json> is this script's own lattice.json, written where other frames lie: the runs it has and
<frames> has not are taken from it (the same code over the same kind of frames; experiment 0's were measured
on the pod, from where their 150 MB came over at 0.16 MB/s).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2026-12-12_D1_g3" / "eval"
GATE = 0.05                      # from this follow on, a row follows
ROUGH = 1.5                      # from this roughness on, a picture is covered
Q_LATTICE = 0.0                  # Q above this: a regular lattice
PERIODS = (2, 4, 8, 16)          # px: the token's width and its divisors
ADAPTERS = ("map", "oracle", "own")                  # the adapter's pictures
CLEAN = ("visit", "recorded", "prev", "zero")        # pictures no adapter is in
RUNS = (                         # (run under <frames>, evaluation, what it is; a third item marks a re-evaluation)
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


def luminance(jpg):
    return np.asarray(Image.open(jpg).convert("L"), dtype=np.float64)[8:-8, 8:-8]


def roughness(im):
    sd = im.std() + 1e-9
    return (float(np.abs(im[:, 2:] - 2 * im[:, 1:-1] + im[:, :-2]).mean() / sd),
            float(np.abs(im[2:, :] - 2 * im[1:-1, :] + im[:-2, :]).mean() / sd))


def ratio(a, b):
    return max(a[i] / b[i] for i in (0, 1))


def autocorrelation(im):
    """Along x and along y, the lags 1 to 32, over the variance."""
    v = im.var() + 1e-9
    out = []
    for axis in (1, 0):
        d = im - im.mean(axis=axis, keepdims=True)
        if axis:
            out.append(np.array([float((d[:, :-lag] * d[:, lag:]).mean()) for lag in range(1, 33)]) / v)
        else:
            out.append(np.array([float((d[:-lag, :] * d[lag:, :]).mean()) for lag in range(1, 33)]) / v)
    return out


def prominence(a, p):
    """Of one axis's autocorrelation: at the multiples of p, less at the lags half a period off."""
    on = [a[m * p - 1] for m in range(1, 32 // p + 1)]
    off = [a[lag - 1] for m in range(1, 32 // p + 1) for lag in (m * p - p // 2, m * p + p // 2) if 1 <= lag <= 32]
    return float(np.mean(on) - np.mean(off))


def period(im):
    """(Q, the period that gave it)."""
    x, y = autocorrelation(im)
    q = {p: prominence(x, p) + prominence(y, p) for p in PERIODS}
    p = max(q, key=q.get)
    return q[p], p


def rough_of(f, k):
    return f.get(k, 0.0) >= ROUGH


def rough_map_oracle(f):
    return rough_of(f, "map") or rough_of(f, "oracle")


def periodic(f):
    return max(f.get("Q_map", -1.0), f.get("Q_oracle", -1.0)) > Q_LATTICE


def rows_of(folder):
    """One entry per folder of frames: the row's number in its evaluation, the roughness of the adapter's
    pictures over the base's, Q of each picture there is."""
    out = []
    for f in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "zero.jpg").is_file()):
        base = roughness(luminance(f / "zero.jpg"))
        r = dict(folder=f.name, si=int(f.name[:3]), context=f.name.rsplit("_", 1)[1])
        for k in ADAPTERS + CLEAN:
            if (f / f"{k}.jpg").is_file():
                im = luminance(f / f"{k}.jpg")
                r[f"Q_{k}"], r[f"period_{k}"] = period(im)
                if k in ADAPTERS:
                    r[k] = ratio(roughness(im), base)
        out.append(r)
    return out


def frames_root_has(folder):
    return folder.is_dir() and any(p.is_dir() for p in folder.iterdir())


def tally(have):
    over = [f for f in have if f["follow_oracle"] >= GATE]
    under = [f for f in have if f["follow_oracle"] < GATE]
    return dict(rows=len(have), rows_over=len(over), lattice_over=int(sum(rough_map_oracle(f) for f in over)),
                periodic_over=int(sum(periodic(f) for f in over)), rows_under=len(under),
                lattice_under=int(sum(rough_map_oracle(f) for f in under)), own_lattice=int(sum(rough_of(f, "own") for f in have)))


def main(argv=None):
    argv = argv or []
    frames_root = Path(argv[1] if argv and not argv[1].startswith("--") else HERE / "frames").expanduser()
    elsewhere = Path(argv[argv.index("--elsewhere") + 1]).expanduser() if "--elsewhere" in argv else None
    elsewhere_json = json.loads(elsewhere.read_text()) if elsewhere and elsewhere.is_file() else {}
    other = elsewhere_json.get("runs", {})
    out = {}
    for run, evaluation, label in RUNS:
        for s, _ in SETS:
            folder, path = frames_root / run.format(s=s), Path(str(evaluation).format(s=s))
            if frames_root_has(folder) and path.is_file():
                frames = rows_of(folder)
                full = [r for r in json.loads(path.read_text())["rows"] if r["context"] == "full"]   # as made, a row a revisit
                for f in frames:
                    f["follow_oracle"] = full[f["si"]].get("follow_oracle") if f["context"] == "full" and f["si"] < len(full) else None
            elif run.format(s=s) in other:
                frames = other[run.format(s=s)]["frames"]
            else:
                continue
            out[run.format(s=s)] = dict(label=label, set=s, frames=frames, **tally([f for f in frames if f["follow_oracle"] is not None]))
    clean = [f[f"Q_{k}"] for d in out.values() for f in d["frames"] for k in CLEAN if f"Q_{k}" in f]
    every = [f for d in out.values() if "重评" not in d["label"] for f in d["frames"] if f["follow_oracle"] is not None]
    total = tally(every)
    head = [(f"参照：{len(clean)} 张没有适配器的画面（首访那一帧、引擎自己的回访、原模型的、前一帧的）里 Q 最大是 {max(clean):+.4f}，都在 0 以下。"
             if clean else "").replace("-", "\u2212"),
            f"合计（除开重评）：{total['rows']} 行，过线的 {total['rows_over']} 行里 {total['lattice_over']} 行盖着纹理、{total['periodic_over']} 行带周期；"
            f"没过线的 {total['rows_under']} 行里 {total['lattice_under']} 行盖着纹理；条件是自己标签的图里 {total['own_lattice']} 行盖着纹理。", ""]
    lines = head + ["| 评测 | 集合 | 有帧的行（上下文满） | 对完美图过 +0.05 的行 | 其中盖着纹理的 | 其中带周期的 | 没过线的行 | 其中盖着纹理的"
                    " | 粗糙比的中位数：带图 / 带完美图 | 条件是自己标签的图里盖着纹理的 |",
                    "|---|---|---|---|---|---|---|---|---|---|"]
    for run, evaluation, label in RUNS:
        for s, scene in SETS:
            d = out.get(run.format(s=s))
            if d is None:
                continue
            have = [f for f in d["frames"] if f["follow_oracle"] is not None]
            med = lambda k, digits=2: "—" if not have or k not in have[0] else f"{np.median([f[k] for f in have]):.{digits}f}".replace("-", "\u2212")
            lines.append(f"| {label} | {scene} | {d['rows']} | {d['rows_over']} | {d['lattice_over']} | {d['periodic_over']} | {d['rows_under']} | "
                         f"{d['lattice_under']} | {med('map')} / {med('oracle')} | {d['own_lattice']} |")
    (HERE / "lattice.md").write_text("\n".join(lines) + "\n")
    (HERE / "lattice.json").write_text(json.dumps(dict(runs=out, total=total, clean_q_max=max(clean) if clean else None), indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv)
