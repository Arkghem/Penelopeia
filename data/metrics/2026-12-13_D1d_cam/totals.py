#!/usr/bin/env python3
"""D1-d's totals and its jobs, for the prose of RESULTS.md.

    python3 totals.py            # writes totals.json, totals.md, jobs.json and jobs.md next to itself

The pictures' totals come from pictures.json (the camera entry: 12 evaluations on the wall, 12 on
stonehenge) and pictures_patch.json (the patch entry's pilot 4, 12 December): per scene and strength, how
many wall pictures, how many the two measures written down beforehand cover (roughness or period), how
many carry a period, and how many have the base's structure replaced (K). The reference is what K reads
between the base pictures of two processes (zero.jpg of the same sample in two evaluations: the same noise).
The jobs are jobs/*.cmd with the pod's .start and .done beside them.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROUGH, Q_LATTICE, KEPT = 1.5, 0.0, 0.5
ROUNDS = (1, 2, 4)


def covered_two(r):
    return r.get("wall", 0.0) >= ROUGH or r.get("Q_wall", -1.0) > Q_LATTICE


def gone(r):
    return r.get("K_wall", 1.0) < KEPT


def wall(pictures, prefix):
    """Every wall picture of the evaluations whose name starts with prefix."""
    return [dict(run=name, **r) for name, rows in pictures.items() if name.startswith(prefix) and not name.startswith("_") for r in rows]


def tally(rows):
    return dict(pictures=len(rows), covered_two=sum(covered_two(r) for r in rows), periodic=sum(r.get("Q_wall", -1.0) > Q_LATTICE for r in rows),
                gone=sum(gone(r) for r in rows), rough=sum(r.get("wall", 0.0) >= ROUGH for r in rows),
                kept_median=round(float(np.median([r["K_wall"] for r in rows])), 4) if rows else None,
                periods=sorted({r.get("period_wall") for r in rows if r.get("Q_wall", -1.0) > Q_LATTICE}))


def main():
    cam, patch = (HERE / "pictures.json"), (HERE / "pictures_patch.json")
    cam = json.loads(cam.read_text()) if cam.is_file() else {}
    patch = json.loads(patch.read_text()) if patch.is_file() else {}
    out = dict(camera={}, patch={}, reference={})
    for scene in ("heldout", "stonehenge"):
        out["camera"][scene] = {f"强度 {a}": tally([r for r in wall(cam, "") if r["run"].endswith(f"_{scene}")
                                                     and (f"_a{a}_" in r["run"] or (a == 1 and "_a" not in r["run"]))]) for a in ROUNDS}
        out["camera"][scene]["三个强度合计"] = tally([r for r in wall(cam, "") if r["run"].endswith(f"_{scene}")])
    for scene in ("heldout", "stonehenge"):
        rows = [r for r in wall(patch, "pilot4_") if r["run"] == f"pilot4_{scene}"]
        if rows:
            out["patch"][scene] = {"强度 1": tally(rows)}
    ref = [k for ks in cam.get("_reference", {}).values() for k in ks]
    by_scene = {key: dict(pairs=len(ks), under=sum(k < KEPT for k in ks)) for key, ks in cam.get("_reference", {}).items()}
    if ref:
        out["reference"] = dict(pairs=len(ref), under=sum(k < KEPT for k in ref), median=round(float(np.median(ref)), 4),
                                minimum=round(min(ref), 4), by_scene=by_scene)

    lines = ["| 评测 | 强度 | 墙的画面 | 事先的两个量盖着 | 其中糙 | 其中带周期 | 结构没了（K） | K 的中位数 | 带周期的周期（像素） |",
             "|---|---|---|---|---|---|---|---|---|"]
    WHAT = {"heldout": "长城（留出）", "stonehenge": "巨石阵"}
    for entry, source in (("相机", out["camera"]), ("第 0 层（D1 第 4 组）", out["patch"])):
        for scene, strengths in source.items():
            for strength, t in strengths.items():
                lines.append(f"| {entry} | {WHAT[scene]}，{strength} | {t['pictures']} | {t['covered_two']} | {t['rough']} | {t['periodic']} | "
                             f"{t['gone']} | {t['kept_median']:+.3f} | {'、'.join(str(p) for p in t['periods']) or '—'} |".replace("-", "\u2212"))
    (HERE / "totals.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (HERE / "totals.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    jobs = {}
    for cmd in sorted((HERE / "jobs").glob("*.cmd")):
        name = cmd.stem
        start = (HERE / "jobs" / f"{name}.start")
        done = (HERE / "jobs" / f"{name}.done")
        jobs[name] = dict(command=cmd.read_text().strip().splitlines()[-1], start=start.read_text().strip() if start.is_file() else None,
                          exit=int(done.read_text().strip()) if done.is_file() and done.read_text().strip().lstrip("-").isdigit() else None)
    (HERE / "jobs.json").write_text(json.dumps(jobs, indent=1, ensure_ascii=False))
    lines = ["| 任务 | 开始（UTC） | 退出码 | 命令 |", "|---|---|---|---|"]
    WHAT = {"d1dsmoke": "烟测，相机入口", "d1dsmokepatch": "烟测，第 0 层的入口（对照）", "d1cam": "四组训练 + 第一遍 G2（作废）",
            "d1camwait": "等第一遍 G2 的文件（文件没有生成，一直在等；手动结束）", "d1camg2": "第二遍 G2（用的那一遍）",
            "d1dframes": "整幅的量（frames.py，对着全部帧；13 日补的）"}
    for name, j in jobs.items():
        lines.append(f"| {name}：{WHAT.get(name, '')} | {j['start']} | {j['exit']} | `{j['command']}` |")
    (HERE / "jobs.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
