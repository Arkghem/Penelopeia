#!/usr/bin/env python3
"""The learning curve of the wrong-context pilot: G3 of the 400-, 800- and 1200-step checkpoints of each
configuration on the two lookaway sets (g3curve/g3_wrong<N>_<step>_<set>.json, train/g3_runs.sh), the follow
against the oracle with no rolling context and with all of it, as a table and as a plot.

    python3 curve.py            # writes curve.md, curve.json and curve.jpg next to itself
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SETS = (("stonehenge_lookaway", "stonehenge (never trained on)", "#2a6fdb"), ("wall_lookaway_all", "the Great Wall", "#c8641a"))
STEPS = (400, 800, 1200)
P = {1: 0.15, 2: 0.3, 3: 0.6, 4: 1.0}
STYLE = {0.15: ("#9fb8d9", "o"), 0.3: ("#5f8fd0", "s"), 0.6: ("#2a6fdb", "^"), 1.0: ("#122f6b", "D")}


def load(n, step, s):
    path = HERE / "g3curve" / f"g3_wrong{n}_{step:06d}_{s}.json"
    if not path.is_file():
        return None
    by = json.loads(path.read_text())["summary"]["by_context"]
    return {ctx: dict(follow=by[ctx]["follow"]["median"], follow_oracle=by[ctx]["follow_oracle"]["median"],
                      rows=by[ctx]["follow_oracle"]["n"], over=by[ctx]["n_follow_oracle_above_gate"],
                      keep_rho=by[ctx]["keep_rho"]["median"], keep_psnr=by[ctx]["keep_psnr_db"]["median"]) for ctx in ("0", "full")}


def main():
    data = {(n, t, s): load(n, t, s) for n in P for t in STEPS for s, *_ in SETS}
    sgn = lambda v: "—" if v is None else f"{v:+.3f}".replace("-", "−")
    text = ""
    for s, title, _ in SETS:
        head = ["P", "步数", "跟随，对完美图（上下文 0 / 满）", "跟随，对图（上下文 0 / 满）", "过 +0.05 的行，对完美图（0 / 满）", "不破坏 ρ / PSNR（满）"]
        lines = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for n, p in P.items():
            for t in STEPS:
                d = data[(n, t, s)]
                if d is None:
                    continue
                z, f = d["0"], d["full"]
                lines.append(f"| {p} | {t} | {sgn(z['follow_oracle'])} / {sgn(f['follow_oracle'])} | {sgn(z['follow'])} / {sgn(f['follow'])} | "
                             f"{z['over']} / {z['rows']}，{f['over']} / {f['rows']} | {f['keep_rho']:.3f} / {f['keep_psnr']:.1f} |")
        text += "\n".join(lines) + "\n\n"
    (HERE / "curve.md").write_text(text)
    (HERE / "curve.json").write_text(json.dumps({f"wrong{n}_{t}_{s}": v for (n, t, s), v in data.items()}, indent=1))
    print(text, end="")

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.2), dpi=200, sharex=True, sharey=True)
    for i, (s, title, _) in enumerate(SETS):
        for j, (ctx, context) in enumerate((("0", "no rolling context"), ("full", "context full"))):
            ax = axes[i][j]
            for n, p in P.items():
                points = [(t, data[(n, t, s)][ctx]["follow_oracle"]) for t in STEPS if data[(n, t, s)]]
                if points:
                    ax.plot([t for t, _ in points], [v for _, v in points], color=STYLE[p][0], marker=STYLE[p][1], markersize=3.5,
                            linewidth=1.2, label=f"P = {p}")
            ax.axhline(0.05, color="grey", linewidth=0.6, linestyle="--")
            ax.set_title(f"{title}: {context}", fontsize=8)
            ax.tick_params(labelsize=7)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if i == 1:
                ax.set_xlabel("optimiser steps (one sample a step)", fontsize=8)
            if j == 0:
                ax.set_ylabel("depth correlation with the first visit's:\nadapter's gain over the base", fontsize=7)
    axes[0][0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "curve.jpg")
    print("curve.jpg")


if __name__ == "__main__":
    main()
