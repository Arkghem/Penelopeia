#!/usr/bin/env python3
"""G3 before any model: is the map the first visit's labels make worth conditioning on, and what is there
to get back? Labels only, no model, CPU (train/g3_runs.sh with MAPS=1 runs it for every set):

    python train/g3_maps.py --recording '~/d1/recordings/stonehenge_lookaway_*' --tag _metric \\
        --gate-score 0.6 --holdout-every 2 --out ~/d1/eval/g3maps_stonehenge_lookaway.json

The revisit chunks are G3's (train/g3_revisit.py: the same plan, the same drawing of the map), and over
the ones the map reaches:

    cover          the share of the cells the map reaches, as G3 counts them
    own_vs_map     rho(the engine's own labels at the revisit, the map): what the engine remembered,
                   against the map. G3's base_revisit
    map_vs_oracle  rho(the map, the oracle: the first visit's labels at a camera looking the way the
                   revisit's does, from within ORACLE_DU of it): how good the pseudo-label map is
    own_vs_oracle  rho(the engine's own labels at the revisit, the oracle): what the engine remembered
                   against the first visit's own labels, without the map's errors in it

The first drawing of the map is read as well, under _single: one point a label, the nearest one wins.
On stonehenge's lookaway its map_vs_oracle was -0.08 (G3's first run, 2026-12-12): speckle, which the
adapter drew. --save DIR keeps the first --save-rows revisits as a strip (the oracle, the engine's own
labels, the first drawing, the map), each to its own range, black where there is nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dataset  # noqa: E402
import eval_adapter as ev  # noqa: E402
import revisit_map as rm  # noqa: E402
from g0_revisit import read  # noqa: E402
from g3_revisit import MIN_CELLS, MIN_VIEWS, REDUCE, SPLAT, oracle_latent, pose_gap, revisit_chunks  # noqa: E402

FIELDS = ("cover", "own_vs_map", "map_vs_oracle", "own_vs_oracle", "oracle_gap_u", "cover_single",
          "own_vs_map_single", "map_vs_oracle_single")


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())) if a.size > 1 and a.std() > 0 and b.std() > 0 \
        else float("nan")


def tile(t: np.ndarray, factor: int = 4) -> np.ndarray:
    """An inverse-depth map to its own range (black: nothing there), nearest-neighbour upscaled."""
    pos = t > 0
    lo = t[pos].min() if pos.any() else 0.0
    g = np.where(pos, (t - lo) / max(float(t.max() - lo), 1e-12), 0.0)
    return np.repeat(np.repeat((g * 255).round().astype(np.uint8), factor, 0), factor, 1)


def strip(maps, factor: int = 4) -> np.ndarray:
    tiles = [tile(m, factor) for m in maps]
    gap = np.full((tiles[0].shape[0], 6), 255, np.uint8)
    out = tiles[0]
    for t in tiles[1:]:
        out = np.concatenate([out, gap, t], axis=1)
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--recording", nargs="+", required=True, help="recordings of a revisit route")
    p.add_argument("--tag", default="", help="the label set and gauge (as g3_revisit.py)")
    p.add_argument("--gate-score", type=float, default=None, help="as train_adapter.py")
    p.add_argument("--holdout-every", type=int, default=1, help="evaluate only every n-th rollout, as the trainer holds out")
    p.add_argument("--every", type=int, default=2, help="every n-th chunk of the revisit (as g3_revisit.py)")
    p.add_argument("--max-chunks", type=int, default=4, help="chunks read per rollout")
    p.add_argument("--out", required=True, help="the JSON to write")
    p.add_argument("--save", default=None, help="directory for the first revisits as strips (PNG)")
    p.add_argument("--save-rows", type=int, default=3, help="how many revisits --save keeps")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    entries, _ = dataset.scan(args.recording, "gauge", args.tag, args.gate_score)
    entries = entries[::args.holdout_every] if args.holdout_every > 1 else entries
    rows, refused = [], {}
    for e in entries:
        rec = e["recording"]
        name = f"{rec.dir.name}/r{e['rollout']}"
        q, A, rel = read(rec, e, rec.gauge[str(e["rollout"])]["a"])
        plan = revisit_chunks(rel, len(e["chunks"]), args.every)
        if plan is None:
            refused[name] = "the camera neither turns around nor comes back"
            continue
        t0, t1, chunks = plan[:3]
        K = rec.ks("cpu")[0].tolist()
        ray = rm.rays(rec.lat_h, rec.lat_w, K)
        parts = [rm.world_points(q[k], A[k], ray) for k in range(t0)]
        points = np.concatenate(parts)
        sources = np.concatenate([np.full(len(p), k) for k, p in enumerate(parts)])
        made = 0
        for c in chunks[:args.max_chunks]:
            m = 4 * c + 3
            v = rm.map_view(points, A[m], rec.lat_h, rec.lat_w, K, splat=SPLAT, reduce=REDUCE, sources=sources,
                            min_views=MIN_VIEWS)
            known = v > 0
            if int(known.sum()) < MIN_CELLS:
                continue
            made += 1
            single = rm.map_view(points, A[m], rec.lat_h, rec.lat_w, K)          # the first drawing
            sk = single > 0
            row = dict(item=name, chunk=c, seconds_after_visit=round(float(4 * c + 3 - t0) * 0.25, 2),
                       cover=round(float(known.mean()), 4), own_vs_map=round(corr(q[m][known], v[known]), 4),
                       cover_single=round(float(sk.mean()), 4),
                       own_vs_map_single=round(corr(q[m][sk], single[sk]), 4) if int(sk.sum()) >= MIN_CELLS else None)
            k = oracle_latent(A, t0, A[m])
            if k is not None:
                seen, both = q[k] > 0, known & (q[k] > 0)
                sb = sk & seen
                row.update(oracle_latent=k, oracle_gap_u=round(pose_gap(A[k], A[m])[0], 3),
                           map_vs_oracle=round(corr(v[both], q[k][both]), 4),
                           own_vs_oracle=round(corr(q[m][seen], q[k][seen]), 4),
                           map_vs_oracle_single=round(corr(single[sb], q[k][sb]), 4) if int(sb.sum()) >= MIN_CELLS else None)
            rows.append(row)
            if args.save and len(rows) <= args.save_rows and k is not None:
                folder = Path(args.save).expanduser()
                folder.mkdir(parents=True, exist_ok=True)
                Image.fromarray(strip([q[k], q[m], single, v])).save(folder / f"{rec.dir.name}_r{e['rollout']}_c{c}.png")
        if not made:
            refused[name] = "the map reaches too little of the revisit"
    summary = dict(rollouts=len({r["item"] for r in rows}),
                   **{key: ev.stats(r.get(key) for r in rows) for key in FIELDS})
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(args), summary=summary, refused=refused, rows=rows), indent=1))
    print("G3MAPS " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
