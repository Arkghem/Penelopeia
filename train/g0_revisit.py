#!/usr/bin/env python3
"""Does the model's own look back show the ground it just walked over? The baseline of G3 (docs/深度条件
训练方案.md), and it needs no adapter and no GPU: the recordings of the lookback route (W for 8 s, a
standing turn of 180 degrees, then standing and looking back), the labels of the walk kept as a map
(train/revisit_map.py) and drawn into the cameras of the look back, compared cell by cell with the labels
of what the engine itself drew when it looked back:

    rho     Pearson correlation, over the cells the map reaches, of the map's inverse depth and the
            engine's own labels at the look back. 1 is "it drew what it walked through"; 0 is a new scene
    cover   the share of the frame's cells the map reaches (the walk saw the ground ahead of it; the look
            back sees the same ground from the other end, as far as the labels went)
    control the same map against the labels of another rollout's look back (another seed, the same
            route): what rho is for two pictures that have nothing to do with each other

Labels: the metric outdoor estimator's, each rollout on its own scale (gauge_flow_metric.json), so both
sides are in 1/u.

    python train/g0_revisit.py --recording '~/d1/recordings/*_lookback_*' --out ~/d1/revisit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dataset  # noqa: E402
import revisit_map as rm  # noqa: E402
from depth_units import chain  # noqa: E402

MIN_TURN_DEG = 2.0        # a latent of the turn: it rotates at least this much and does not translate


def turn_deg(R):
    """The rotation angle of a 3x3 matrix, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
SETTLE = 4                # latents after the turn before the look back is read
EVERY = 4                 # ... then every n-th latent to the end of the rollout


def phases(rel):
    """(first latents of the walk, first latent of the look back) of a rollout's relative poses [n, 4, 4]."""
    turns = [k for k in range(1, len(rel)) if turn_deg(rel[k][:3, :3]) >= MIN_TURN_DEG
             and float(np.linalg.norm(rel[k][:3, 3])) < 0.025]
    if not turns:
        return None
    return turns[0], turns[-1] + 1 + SETTLE


def read(rec, entry, a):
    """(q [n, lat_h, lat_w] in 1/u, absolute poses [n, 4, 4], the relative poses [n, 4, 4]) of a rollout."""
    rel = np.concatenate([rec.poses[c] for c in entry["chunks"]])
    d = np.concatenate([np.load(rec._depth(c)) for c in entry["chunks"]], axis=0)
    return a * d, chain(torch.from_numpy(rel)).numpy(), rel


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())) if x.size > 1 and x.std() > 0 and y.std() > 0 \
        else float("nan")


def revisit_rho(rec, entry, other=None):
    """{rollout, walk_latents, look_latents, cover, rho, control_rho}: rho of the map of the walk with the
    engine's own labels at the look back (median over the latents read), the control against `other`
    (another rollout's (q, A) of the same recording) read at its own look-back latents."""
    g = rec.gauge[str(entry["rollout"])]
    q, A, rel = read(rec, entry, g["a"])
    ph = phases(rel)
    if ph is None or ph[1] >= len(q):
        return dict(rollout=entry["rollout"], error="no standing turn in this rollout")
    t0, t1 = ph
    K = rec.ks("cpu")[0].tolist()
    ray = rm.rays(rec.lat_h, rec.lat_w, K)
    points = np.concatenate([rm.world_points(q[k], A[k], ray) for k in range(t0)])
    rows = []
    for m in range(t1, len(q), EVERY):
        view = rm.map_view(points, A[m], rec.lat_h, rec.lat_w, K)
        known = view > 0
        if known.sum() < 200 or not np.isfinite(q[m][known]).all():
            continue
        row = dict(latent=m, seconds_after=float(m - t0) * 0.25, cover=float(known.mean()),
                   rho=round(corr(view[known], q[m][known]), 4))
        if other is not None:
            qo, Ao = other[0], other[1]
            mo = min(m, len(qo) - 1)
            view_o = rm.map_view(points, Ao[mo], rec.lat_h, rec.lat_w, K)      # the map drawn into the other's camera
            ko = view_o > 0
            row["control_rho"] = round(corr(view_o[ko], qo[mo][ko]), 4) if ko.sum() >= 200 else None
        rows.append(row)
    if not rows:
        return dict(rollout=entry["rollout"], error="the map reaches too little of the look back")
    med = lambda key: float(np.median([r[key] for r in rows])) if all(r.get(key) is not None for r in rows) else None
    return dict(rollout=entry["rollout"], walk_latents=t0, look_back_from=t1, n_latents=len(rows),
                cover=round(med("cover"), 4), rho=round(med("rho"), 4),
                control_rho=None if med("control_rho") is None else round(med("control_rho"), 4), latents=rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--recording", nargs="+", required=True)
    p.add_argument("--tag", default="_metric")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = {}
    for path in dataset.recording_paths(args.recording):
        rec = dataset.Recording(path, depth_tag=args.tag)
        entries = [e for e in rec.rollouts("raw") if str(e["rollout"]) in rec.gauge and "a" in rec.gauge[str(e["rollout"])]]
        others = [(e, read(rec, e, rec.gauge[str(e["rollout"])]["a"])) for e in entries]
        res = []
        for i, entry in enumerate(entries):
            other = others[(i + 1) % len(others)][1] if len(others) > 1 else None
            r = revisit_rho(rec, entry, other)
            res.append(r)
            print(f"{rec.dir.name} rollout {r['rollout']}: " + ("refused: " + r["error"] if "error" in r else
                  f"walk {r['walk_latents']} latents, look back from latent {r['look_back_from']}: cover {r['cover']:.3f}, "
                  f"rho {r['rho']:.3f}" + (f", control {r['control_rho']:.3f}" if r.get("control_rho") is not None else "")),
                  flush=True)
        ok = [r for r in res if "rho" in r]
        out[rec.dir.name] = dict(rollouts=res, a_of_recording=float(np.median([rec.gauge[str(e["rollout"])]["a"] for e in entries]))
                                 if entries else None,
                                 cover=float(np.median([r["cover"] for r in ok])) if ok else None,
                                 rho=float(np.median([r["rho"] for r in ok])) if ok else None,
                                 control_rho=float(np.median([r["control_rho"] for r in ok if r.get("control_rho") is not None]))
                                 if any(r.get("control_rho") is not None for r in ok) else None)
        if ok:
            s = out[rec.dir.name]
            print(f"== {rec.dir.name}: cover {s['cover']:.3f}, rho {s['rho']:.3f}"
                  + (f", control {s['control_rho']:.3f}" if s["control_rho"] is not None else ""), flush=True)
    o = Path(args.out).expanduser()
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(dict(what="the labels of the walk, kept as a map, against the engine's own labels at the look back",
                                 min_turn_deg=MIN_TURN_DEG, settle=SETTLE, every=EVERY, recordings=out), indent=1))
    print(f"REVISIT written to {o}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
