#!/usr/bin/env python3
"""G2 of the camera entry's pilot (D1-d) as one table, with the picture beside it. The numbers are what
train/eval_adapter.py wrote (eval/cam<N>[_a<alpha>]_{heldout,stonehenge}.json, pulled from the pod's
~/d1/eval); the last columns are pictures.json (pictures.py, run on the pod where the frames are).

    python3 g2_table.py          # writes g2_table.md and g2_table.json next to itself

A row is a configuration, a strength, a scene and a context length. The follow is rho of the picture's
depth against the condition's own inverse depth, less the base's picture's rho against the same target
(median over the samples); "keep" is the picture with the chunk's own labels against the base's picture
(the same noise): rho of the estimator's depth and PSNR of the frame. The picture's columns: covered, by
the two measures that were written down before the run (roughness ROUGH times the base's or more, or a
period Q above 0: lattice.py's measures); periodic, by Q alone; gone, by the measure that came after the
first pictures (K under KEPT: the base's band-pass structure is replaced in the wall's rectangle).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = (1, 2, 3, 4)
ALPHAS = (1, 2, 4)
SCENES = (("heldout", "长城（留出）"), ("stonehenge", "巨石阵（没训练过）"))
KINDS = ("wall", "floor", "mirror", "layout")
ROUGH, Q_LATTICE, KEPT = 1.5, 0.0, 0.5   # as lattice.py, and pictures.py's K


def name(n, alpha, scene):
    return f"cam{n}{'' if alpha == 1 else f'_a{alpha}'}_{scene}"


def covered(r, k):
    """By the two measures that were written down before the run: roughness and period."""
    return r.get(k, 0.0) >= ROUGH or r.get(f"Q_{k}", -1.0) > Q_LATTICE


def gone(r, k):
    """The base's band-pass structure is replaced in the wall's rectangle (pictures.py: K under KEPT)."""
    return r.get(f"K_{k}", 1.0) < KEPT


def minus(s):
    return s.replace("-", "\u2212")


def fmt(x, digits=2, sign=False):
    return "—" if x is None else minus(f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}")


def pictures_of(path, run):
    """pictures.json's rows of one evaluation, by context length: {"0": [...], "full": [...]}."""
    if not path.is_file():
        return {}
    by = {}
    for r in json.loads(path.read_text()).get(run, []):
        by.setdefault(str(r["context"]), []).append(r)
    return by


def rows():
    out = []
    for n in ARMS:
        for alpha in ALPHAS:
            for scene, _ in SCENES:
                path = HERE / "eval" / f"{name(n, alpha, scene)}.json"
                if not path.is_file():
                    continue
                summary = json.loads(path.read_text())["summary"]
                pictures = pictures_of(HERE / "pictures.json", name(n, alpha, scene))   # written on the pod, the same names
                for context in sorted(summary, key=str):
                    s, have = summary[context], pictures.get(str(context), [])
                    out.append(dict(
                        arm=n, alpha=alpha, scene=scene, context=str(context),
                        samples=(s["base"] or {}).get("n"),
                        follow={k: (s["follow"].get(k) or {}).get("median") for k in KINDS},
                        base=(s["base"] or {}).get("median"), own=(s["own"] or {}).get("median"),
                        keep_rho=(s.get("keep_rho") or {}).get("median"), keep_psnr=(s.get("keep_psnr_db") or {}).get("median"),
                        wall_pictures=len(have), wall_covered=sum(covered(r, "wall") for r in have),
                        wall_periodic=sum(r.get("Q_wall", -1.0) > Q_LATTICE for r in have),
                        wall_gone=sum(gone(r, "wall") for r in have),
                        own_covered=sum(covered(r, "own") for r in have), own_gone=sum(gone(r, "own") for r in have),
                        base_q_max=max((r["Q_zero"] for r in have), default=None)))
    return out


def table(rs):
    lines = ["| 组 | 强度 | 场景 | 上下文 | 样本 | 跟随：墙 / 地面 / 镜像 / 布局 | 原模型的 ρ | 自己的标签的 ρ | 不破坏：ρ / PSNR | "
             "墙的画面：盖着 / 带周期 / 结构没了（张数） | 自己的标签的画面：盖着 / 结构没了 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        scene = dict(SCENES)[r["scene"]]
        lines.append(
            f"| cam{r['arm']} | {r['alpha']} | {scene} | {r['context']} | {r['samples']} | "
            f"{' / '.join(fmt(r['follow'][k], 2, True) for k in KINDS)} | {fmt(r['base'], 2)} | {fmt(r['own'], 2)} | "
            f"{fmt(r['keep_rho'])} / {fmt(r['keep_psnr'], 1)} dB | "
            f"{r['wall_covered']} / {r['wall_periodic']} / {r['wall_gone']}（{r['wall_pictures']}） | {r['own_covered']} / {r['own_gone']} |")
    return lines


def main():
    rs = rows()
    (HERE / "g2_table.json").write_text(json.dumps(rs, indent=1, ensure_ascii=False))
    lines = table(rs)
    (HERE / "g2_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
