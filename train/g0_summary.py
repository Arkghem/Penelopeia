#!/usr/bin/env python3
"""The G0 gauges of train/flow_units.py, aggregated: per recording and per scene and route, for both label
sets. Reads the gauge JSONs where they were put next to the recordings, or where they were pulled to
(data/metrics/<date>_D1_g0/gauges/<recording>/):

    python train/g0_summary.py data/metrics/2026-12-12_D1_g0/gauges/*/ \\
        --out data/metrics/2026-12-12_D1_g0/summary.json --table data/metrics/2026-12-12_D1_g0/table.md

a is metres per u with the metric labels (_metric) and the relative estimator's units otherwise; the
score is the fraction of the near content's motion that "pose x depth" leaves unexplained at the best a;
turn is the video's rotation over the commanded one on the pairs that only turn (where less than 0.3 of
that motion is left unexplained).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def q(values, p):
    v = sorted(x for x in values if x is not None and math.isfinite(x))
    return round(v[min(len(v) - 1, int(p * len(v)))], 4) if v else None


def spread(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return dict(n=len(v), median=q(v, 0.5), p10=q(v, 0.1), p90=q(v, 0.9)) if v else dict(n=0)


def aggregate(rollouts: dict) -> dict:
    """One recording's or one group's rollouts: {"0": {...}}."""
    fitted = [v for v in rollouts.values() if "a" in v]
    good_turns = [v["rot_scale"] for v in fitted if v.get("rot_scale") is not None and v["rot_score"] < 0.3]
    turns = [v for v in fitted if v.get("rot_scale") is not None]
    return dict(rollouts=len(rollouts), fitted=len(fitted), ok=sum(1 for v in fitted if v.get("ok")),
                refused=sum(1 for v in rollouts.values() if "a" not in v),
                score=spread(v["score"] for v in fitted), control=spread(v["control"] for v in fitted),
                a=spread(v["a"] for v in fitted), a_ok=spread(v["a"] for v in fitted if v.get("ok")),
                camera_height_u=spread(v["camera_height_u"] for v in fitted),
                motion_px=spread(v["motion_px"] for v in fitted),
                turn=dict(n_rollouts=len(turns), n_good=len(good_turns), scale=spread(good_turns)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("gauges", nargs="+", help="recording directories (each holds gauge_flow*.json)")
    p.add_argument("--out", default=None, help="the JSON to write")
    p.add_argument("--table", default=None, help="the markdown table to write")
    args = p.parse_args(argv)

    raw, per, meta = {}, {}, {}
    for d in args.gauges:
        d = Path(d)
        for f in sorted(d.glob("gauge_flow*.json")):
            g = json.loads(f.read_text())
            tag = f.stem[len("gauge_flow"):]
            raw.setdefault(tag, {})[d.name] = g["rollouts"]
            per.setdefault(tag, {})[d.name] = dict(aggregate(g["rollouts"]), method=g.get("method"),
                                                  scale=g.get("scale"), b_fixed=g.get("b_fixed"))
            meta[tag] = dict(unit=g.get("unit"), flow=g.get("flow"), gate_score=g.get("gate_score"),
                             control_ratio=g.get("control_ratio"), turn_scale=g.get("turn_scale"))
    groups = {}
    for tag, recs in raw.items():
        for name in recs:
            scene, route = name.split("_")[0], name.split("_")[1]
            groups.setdefault(tag, {}).setdefault(f"{scene} {route}", []).append(name)
    pooled = {}
    for tag, group in groups.items():
        pooled[tag] = {}
        for key, names in sorted(group.items()):
            merged = {f"{name}/r{r}": v for name in names for r, v in raw[tag][name].items()}
            pooled[tag][key] = dict(aggregate(merged), recordings=len(names))
    if args.out:
        Path(args.out).write_text(json.dumps(dict(meta=meta, recordings=per, pooled=pooled), indent=1))
    if args.table:
        lines = ["| 标签 | 场景 路线 | 段数 | 过门槛 | 残差 中位（p10 到 p90） | a 中位（p10 到 p90） | 相机高度 中位（u） | 转速比 中位（段数） |",
                 "|---|---|---|---|---|---|---|---|"]
        for tag in sorted(pooled):
            for key, row in pooled[tag].items():
                sc, a, h, t = row["score"], row["a"], row["camera_height_u"], row["turn"]
                lines.append(f"| {tag or '相对'} | {key} | {row['rollouts']} | {row['ok']} | "
                             f"{sc['median']}（{sc['p10']} 到 {sc['p90']}） | {a['median']}（{a['p10']} 到 {a['p90']}） | "
                             f"{h['median']} | "
                             + (f"{t['scale']['median']}（{t['n_good']}/{t['n_rollouts']}）" if t["n_rollouts"] else "没有只转向的段"))
        Path(args.table).write_text("\n".join(lines) + "\n")
    for tag in sorted(pooled):
        for key, row in pooled[tag].items():
            print(f"{tag or 'relative':9s} {key:18s} rollouts {row['rollouts']:3d} ok {row['ok']:3d} "
                  f"score {row['score']['median']} a {row['a']['median']} height {row['camera_height_u']['median']} "
                  f"turn {row['turn']['scale'].get('median')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
