#!/usr/bin/env python3
"""The G0 gauges that train/flow_units.py wrote: a block per recording and a line per rollout, then the
pooled numbers per scene and route.

    python train/gauge_print.py '~/d1/recordings/*'              # both label sets, metric first
    python train/gauge_print.py '~/d1/recordings/*' _metric      # one
"""
from __future__ import annotations

import glob
import json
import os
import sys


def q(values, p):
    """The p-quantile of a list, the nearest-rank way."""
    v = sorted(values)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def show(rec: str, tag: str) -> list:
    try:
        g = json.load(open(f"{rec}/gauge_flow{tag}.json"))
    except FileNotFoundError:
        return []
    name = rec.rstrip("/").split("/")[-1]
    rollouts = g["rollouts"]
    fitted = {r: v for r, v in rollouts.items() if "a" in v}
    ok = {r: v for r, v in fitted.items() if v.get("ok")}
    a = [v["a"] for v in ok.values()] if ok else [v["a"] for v in fitted.values()]
    print(f"== {name} tag {tag!r}: {len(ok)} of {len(rollouts)} pass the gate; a median {q(a, 0.5):.3g} "
          f"(p10 {q(a, 0.1):.3g}, p90 {q(a, 0.9):.3g}){'' if ok else ', over the fitted ones'}", flush=True)
    for r, v in rollouts.items():
        if "a" not in v:
            print(f"  r{r}: refused: {v['error']}")
            continue
        turn = (f"turn x{v['rot_scale']} (unexplained {v['rot_score']:.3f} of {v['turn_deg']:.1f} deg, "
                f"{v['n_turn_pairs']} pairs)") if v.get("rot_scale") is not None else ""
        print(f"  r{r}: a {v['a']:.4g} score {v['score']:.3f} control {v['control']:.3f} motion {v['motion_px']:.1f} px "
              f"rise {v['scale_rise']:.3f} height {v['camera_height_u']:.4g} u ok {int(v['ok'])} {turn}")
    scene, route = name.split("_")[0], name.split("_")[1]
    return [dict(scene=scene, route=route, ok=len(ok), n=len(rollouts), a_ok=[v["a"] for v in ok.values()],
                 scores=[v["score"] for v in fitted.values()],
                 turns=[(v["rot_scale"], v["rot_score"]) for v in fitted.values() if v.get("rot_scale") is not None])]


def pooled(rows: list, tag: str) -> None:
    print(f"== pooled, tag {tag!r}")
    for scene in sorted({r["scene"] for r in rows}):
        for route in sorted({r["route"] for r in rows if r["scene"] == scene}):
            group = [r for r in rows if r["scene"] == scene and r["route"] == route]
            scores = [s for r in group for s in r["scores"]]
            a = [x for r in group for x in r["a_ok"]]
            turns = [t for r in group for t in r["turns"]]
            line = (f"  {scene:11s} {route:8s}: {sum(r['ok'] for r in group):3d} of {sum(r['n'] for r in group):3d} pass; "
                    f"score median {q(scores, 0.5):.3f} (p10 {q(scores, 0.1):.3f}, p90 {q(scores, 0.9):.3f})")
            if a:
                line += f"; a of the passing median {q(a, 0.5):.3g} (p10 {q(a, 0.1):.3g}, p90 {q(a, 0.9):.3g})"
            if turns:
                good = [t for t in turns if t[1] < 0.3]
                line += (f"; turn x{q([t[0] for t in good], 0.5):.2f} median over {len(good)} of {len(turns)} rollouts "
                         "with under 0.3 unexplained") if good else "; no turn under 0.3 unexplained"
            print(line)


if __name__ == "__main__":
    tags = sys.argv[2:] or ["_metric", ""]
    for tag in tags:
        rows = []
        for pattern in sys.argv[1].split():
            for rec in sorted(glob.glob(os.path.expanduser(pattern) + "/")):      # directories only
                rows += show(rec, tag)
        pooled(rows, tag)
