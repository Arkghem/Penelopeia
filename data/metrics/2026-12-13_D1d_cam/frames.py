#!/usr/bin/env python3
"""Whole frames: where does the picture change when the map asks for a wall. The sheets at 1:1 crop the
wall's rectangle; seen whole, the texture fills exactly that rectangle, and the question is whether the rest
of the picture is left alone. Per sample, from the frames an evaluation saved (the last latent's last frame,
832x464):

    own - zero     PSNR of the picture under its own labels against the base, whole frame: the G2's "keep"
    wall - own     inside / outside the rectangle: the condition differs from "own" only inside it, so
                   outside it any change is the model's (attention reaches every token), not the adapter's
    wall - zero    inside / outside
    edge           of |wall - own|: a band 16 pixels wide just inside the rectangle's three edges against the
                   band just outside them. Well above 1: the change stops at the rectangle's edge

Medians over the samples of one evaluation and context length, as G2 takes them. Under "_reference": the base
(zero) of one sample as two evaluations made it, the same seed in two processes, paired with the first
evaluation of its scene: how far apart two pictures of the base are when nothing differs but the process.

    python3 frames.py <frames root> [--out DIR]     # writes frames.json and frames.md into DIR (default: here)

<frames root>/<evaluation>/<sample>/{zero,own,wall}.jpg as train/pilot_cam.sh keeps them on the pod
(~/d1/eval/frames). Runs where the frames are (the pod); pull the two files. The rectangle is
train/eval_adapter.py's wall: rows from 17 of 58 on the latent grid, columns 26 to 78, so 136 to 464 and 208
to 624 on the frame.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ASKED = (208, 136, 624, 464)            # x0, y0, x1, y1
SCENES = {"heldout": "长城（留出）", "stonehenge": "巨石阵"}
ARMS = {"cam1": "cam1", "cam2": "cam2", "cam3": "cam3", "cam4": "cam4"}


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def psnr(a, b, mask=None):
    d = ((a - b) ** 2).mean(axis=2)
    if mask is not None:
        d = d[mask]
    return float(10 * np.log10(255 ** 2 / max(d.mean(), 1e-12)))


def sample_rows(folder, zeros):
    """One row per sample of an evaluation that kept zero, own and wall; the base frames go into zeros."""
    mask = np.zeros((464, 832), bool)
    mask[ASKED[1]:ASKED[3], ASKED[0]:ASKED[2]] = True
    rows = []
    for sample in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = [sample / f"{k}.jpg" for k in ("zero", "own", "wall")]
        if not all(f.is_file() for f in files):
            continue
        zero, own, wall = (load(f) for f in files)
        rows.append(dict(sample=sample.name, context=sample.name.rsplit("_", 1)[1], own_zero=psnr(own, zero),
                         wall_own_in=psnr(wall, own, mask), wall_own_out=psnr(wall, own, ~mask),
                         wall_zero_in=psnr(wall, zero, mask), wall_zero_out=psnr(wall, zero, ~mask),
                         edge=edge(np.abs(wall - own).mean(axis=2))))
        zeros[(folder.name, sample.name)] = zero
    return rows


KEYS = ("own_zero", "wall_own_in", "wall_own_out", "wall_zero_in", "wall_zero_out", "edge")
BAND = 16


def edge(d):
    """|wall - own| per pixel (d): the mean just inside the top, left and right edges over just outside."""
    x0, y0, x1, y1 = ASKED
    inside = (d[y0:y0 + BAND, x0:x1], d[y0:y1, x0:x0 + BAND], d[y0:y1, x1 - BAND:x1])
    outside = (d[y0 - BAND:y0, x0:x1], d[y0:y1, x0 - BAND:x0], d[y0:y1, x1:x1 + BAND])
    return float(np.mean([a.mean() / max(b.mean(), 1e-9) for a, b in zip(inside, outside)]))


def reference(zeros):
    """zeros: {(evaluation, sample): frame}. PSNR of each evaluation's base against the first evaluation's of
    the same sample, by scene and context: pairs, median, tenth percentile, count under 20 dB."""
    out = {}
    for scene in sorted({k[0].rsplit("_", 1)[1] for k in zeros}):
        names = sorted({n for n, _ in zeros if n.endswith("_" + scene)})
        mine = [s for n, s in zeros if n == names[0]]
        for context in sorted({s.rsplit("_", 1)[1] for s in mine}, key=str):
            values = [psnr(zeros[(n, s)], zeros[(names[0], s)]) for n in names[1:] for s in mine
                      if s.endswith("_" + context) and (n, s) in zeros]
            if values:
                out[f"{scene}:{context}"] = dict(evaluations=len(names), pairs=len(values), median=round(float(np.median(values)), 3),
                                                  p10=round(float(np.percentile(values, 10)), 3), under_20=sum(v < 20 for v in values))
    return out


def summarize(rows):
    out = {}
    for context in sorted({r["context"] for r in rows}, key=str):
        mine = [r for r in rows if r["context"] == context]
        out[context] = dict(n=len(mine), **{k: round(float(np.median([r[k] for r in mine])), 3) for k in KEYS})
    return out


def label(name):
    """cam2_a4_heldout -> (cam2, 强度 4, 长城（留出))."""
    run, scene = name.rsplit("_", 1)
    arm, _, strength = run.partition("_a")
    what = {"pilot1": "试超参第 1 组", "pilot2": "试超参第 2 组", "pilot3": "试超参第 3 组", "pilot4": "第 0 层的入口（试超参第 4 组）",
            "cam1": "相机，学习率 1e-3", "cam2": "相机，学习率 1e-2", "cam3": "相机，错上下文", "cam4": "相机，1e-3 换种子"}.get(arm, arm)
    return what, f"强度 {strength or 1}", SCENES.get(scene, scene)


def order(name):
    """cam1, cam1_a2, cam1_a4, cam2, ... then pilot4, pilot4_a2, pilot4_a4; the wall before stonehenge."""
    run, scene = name.rsplit("_", 1)
    arm, _, strength = run.partition("_a")
    number = int(arm[3:] or 1) if arm.startswith("cam") and (arm[3:] == "" or arm[3:].isdigit()) else 9
    return (0 if arm.startswith("cam") else 1, number, int(strength or 1), scene != "heldout")


def table(out):
    """The camera entry's evaluations and the patch entry's fourth arm, which D1-d compares with."""
    names = sorted((n for n in out if not n.startswith("_") and n.startswith(("cam", "pilot4"))), key=order)
    lines = ["| 评测 | 场景 | 上下文 | 样本 | 自己的标签对原模型（整幅） | 墙对自己的标签：矩形里 / 矩形外 | 墙对原模型：矩形里 / 矩形外 | 边界：里侧 16 像素 / 外侧 16 像素的平均差 |",
             "|---|---|---|---|---|---|---|"]
    for name in names:
        what, strength, scene = label(name)
        for context, s in out[name].items():
            lines.append(f"| {what}，{strength} | {scene} | {context} | {s['n']} | {s['own_zero']:.1f} dB | "
                         f"{s['wall_own_in']:.1f} / {s['wall_own_out']:.1f} dB | {s['wall_zero_in']:.1f} / {s['wall_zero_out']:.1f} dB | "
                         f"{s['edge']:.1f} |")
    lines += ["", "| 同一个样本的原模型画面，两个评测（同一种子、两个进程） | 评测数 | 对数 | PSNR 中位数 | 第 10 百分位 | 20 dB 以下 |",
              "|---|---|---|---|---|---|"]
    for key, r in out["_reference"].items():
        scene, context = key.split(":")
        lines.append(f"| {SCENES.get(scene, scene)}，上下文 {context} | {r['evaluations']} | {r['pairs']} | {r['median']:.1f} dB | {r['p10']:.1f} dB | {r['under_20']} |")
    return lines


def main(argv):
    root = Path(argv[0]).expanduser()
    out_dir = Path(argv[argv.index("--out") + 1]).expanduser() if "--out" in argv else HERE
    out, zeros = {}, {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        rows = sample_rows(folder, zeros)
        if rows:
            out[folder.name] = summarize(rows)
    out["_reference"] = reference(zeros)
    (out_dir / "frames.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    lines = table(out)
    (out_dir / "frames.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
