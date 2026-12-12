#!/usr/bin/env python3
"""The learning curve of a training (D1's stage A, or any run whose checkpoints were evaluated with
train/eval_adapter.py): follow and keep against the samples seen, as a table and as a figure.

    python train/g2_curve.py data/metrics/2026-12-12_D1_stageA/eval --processes 3 \\
        --pilot "试超参第 4 组=<...>/pilot4_heldout.json:<...>/pilot4_stonehenge.json:1200" \\
        --out table.md --plot curve.jpg

The evaluations are named stageA_<step>_<scene>.json (train/g2_stage_a.sh): the step is the optimiser
steps, the samples are step x --processes. A --pilot point is "label=<wall json>:<stonehenge json>:<samples>"
and lands in the table and the figure as the reference. The wall is the held-out split of the scene
trained on, stonehenge the scene nothing was trained on. Follow is eval_adapter.py's (rho of the
picture's depth with the target, minus the base model's), medians over the rows.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCENES = ("wall", "stonehenge")
KINDS = ("wall", "layout")
CONTEXTS = ("0", "full")


def load(path: Path):
    g = json.loads(path.read_text())
    if "error" in g.get("summary", {}):
        print(f"{path.name}: its summary failed, left out", file=sys.stderr)
        return None
    return g["summary"]


def points(folder: Path, processes: int, scene: str) -> list:
    """(samples, step, summary) of the evaluations of one scene, by step."""
    out = []
    for path in folder.glob(f"stageA_*_{scene}.json"):
        m = re.search(r"stageA_(\d+)_", path.name)
        if not m:
            continue
        summary = load(path)
        if summary:
            step = int(m.group(1))
            out.append((step * processes, step, summary))
    return sorted(out)


def med(summary, context, *keys):
    """The median under summary[context][keys...], or None."""
    node = summary.get(context)
    for key in keys:
        node = (node or {}).get(key)
    return None if not node else node["median"]


def fmt(value, signed=False):
    return "—" if value is None else (f"{value:+.3f}" if signed else f"{value:.3f}")


def columns(summary) -> list:
    """The table's numbers for one evaluation: per context, follow wall, follow layout, keep rho."""
    out = []
    for ctx in CONTEXTS:
        out += [fmt(med(summary, ctx, "follow", "wall"), True), fmt(med(summary, ctx, "follow", "layout"), True),
                fmt(med(summary, ctx, "keep_rho"))]
    return out


def table(series: dict, pilots: list) -> str:
    head = ["组", "样本数", "步数"]
    for scene in SCENES:
        for ctx in CONTEXTS:
            head += [f"跟随 墙（{scene}，{ctx}）", f"跟随 布局（{scene}，{ctx}）", f"不破坏 ρ（{scene}，{ctx}）"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, samples, step, wall, stone in sorted(pilots + [(f"阶段 A", s, step, w, st) for (s, step, w, st) in rows(series)]):
        line = [label, str(samples), str(step) if step is not None else "—"]
        for summary in (wall, stone):
            line += columns(summary) if summary else ["—"] * (3 * len(CONTEXTS))
        lines.append("| " + " | ".join(line) + " |")
    return "\n".join(lines) + "\n"


def rows(series: dict) -> list:
    """(samples, step, wall summary, stonehenge summary) joined on the step."""
    stone = {step: s for _, step, s in series["stonehenge"]}
    return [(samples, step, summary, stone.get(step)) for samples, step, summary in series["wall"]]


def plot(series: dict, pilots: list, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True)
    joined = rows(series)
    for col, (scene, index) in enumerate((("wall", 2), ("stonehenge", 3))):
        ax_f, ax_k = axes[0][col], axes[1][col]
        x = [s for s, *_ in joined]
        for kind, colour in (("wall", "tab:blue"), ("layout", "tab:orange")):
            for ctx, style in (("full", "-"), ("0", "--")):
                y = [med(row[index], ctx, "follow", kind) for row in joined]
                ax_f.plot(x, y, style, color=colour, marker=".", label=f"follow {kind}, context {ctx}")
        ax_f.axhline(0.10, color="grey", lw=0.8, ls=":")
        ax_f.set_ylabel("follow")
        ax_k.plot(x, [med(row[index], "full", "keep_rho") for row in joined], "-", color="tab:green", marker=".", label="keep rho, context full")
        ax_k.plot(x, [med(row[index], "0", "keep_rho") for row in joined], "--", color="tab:green", marker=".", label="keep rho, context 0")
        ax_k.axhline(0.9, color="grey", lw=0.8, ls=":")
        ax_k.set_ylabel("keep rho")
        for label, samples, _, wall, stone in pilots:
            summary = wall if scene == "wall" else stone
            if summary:
                ax_f.axvline(samples, color="grey", lw=0.8, ls="--")
        ax_f.set_title("held-out wall (trained on this scene)" if scene == "wall" else "stonehenge (unseen)")
        ax_k.set_xlabel("samples seen (steps x processes)")
        ax_f.legend(fontsize=7)
        ax_k.legend(fontsize=7)
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f"plot written to {out}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="where the stageA_<step>_<scene>.json are")
    p.add_argument("--processes", type=int, default=3, help="processes the training ran (samples = steps x this)")
    p.add_argument("--pilot", action="append", default=[], help="label=<wall json>:<stonehenge json>:<samples>")
    p.add_argument("--out", default=None, help="the table, as markdown")
    p.add_argument("--plot", default=None, help="the figure")
    args = p.parse_args(argv)
    folder = Path(args.folder).expanduser()
    series = {scene: points(folder, args.processes, scene) for scene in SCENES}
    if not any(series.values()):
        sys.exit(f"no stageA_*_<scene>.json under {folder}")
    pilots = []
    for spec in args.pilot:
        label, rest = spec.split("=", 1)
        wall, stone, samples = rest.rsplit(":", 2)
        pilots.append((label, int(samples), None, load(Path(wall).expanduser()), load(Path(stone).expanduser())))
    text = table(series, pilots)
    print(text)
    if args.out:
        Path(args.out).expanduser().write_text(text)
    if args.plot:
        plot(series, pilots, Path(args.plot).expanduser())
    return 0


if __name__ == "__main__":
    sys.exit(main())
