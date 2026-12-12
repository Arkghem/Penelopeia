#!/usr/bin/env python3
"""g3_persist.jpg: how long the latent map holds, and what the switch looks like. The revisit chunk with the
first visit's latents in the window (0), then the chunks the model generates on from its own output (1 to
3; the window rolls as the engine rolls it, so the first visit's latents are out of it after three): each
one's depth against the oracle's. The engine by itself: its recorded revisit chunk and what it drew after.
Medians over the rows of the lookaway sets, context full; the bands are the 10th to the 90th percentile.

    python3 make_persist.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "eval"
SETS = (("g3_pilot4_stonehenge_lookaway.json", "stonehenge (never trained on)", "#2a6fdb"),
        ("g3_pilot4_wall_lookaway_all.json", "the Great Wall", "#c8641a"))
N = 3                                                   # chunks after the revisit: every row but the last chunk of a rollout has three


def medians(rows, keys):
    out = []
    for key in keys:
        v = [r[key] for r in rows if r.get(key) is not None]
        out.append((np.median(v), np.percentile(v, 10), np.percentile(v, 90), len(v)) if v else None)
    return out


fig, ax = plt.subplots(figsize=(5.6, 4.1), dpi=200)
for name, label, colour in SETS:
    g = json.loads((EVAL / name).read_text())
    rows = [r for r in g["rows"] if r["context"] == "full" and r.get("follow_latent_oracle") is not None]
    x = np.arange(N + 1)
    mine = medians(rows, ["rho_latent_oracle"] + [f"rho_persist_{n}" for n in range(1, N + 1)])
    engine = medians(rows, ["base_revisit_oracle"] + [f"rho_recorded_{n}" for n in range(1, N + 1)])
    have = [i for i, m in enumerate(mine) if m]
    ax.fill_between(have, [mine[i][1] for i in have], [mine[i][2] for i in have], color=colour, alpha=0.12, linewidth=0)
    ax.plot(have, [mine[i][0] for i in have], color=colour, marker="o", markersize=4, label=f"{label}: first visit's latents in the window")
    have_e = [i for i, m in enumerate(engine) if m]
    ax.plot(have_e, [engine[i][0] for i in have_e], color=colour, linestyle="--", marker="s", markersize=3.5,
            label=f"{label}: the engine by itself")
    print(name, "rows at 0:", mine[0][3], "latent:", [round(m[0], 3) if m else None for m in mine],
          "engine:", [round(m[0], 3) if m else None for m in engine])
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(np.arange(N + 1))
ax.set_xlabel("chunks after the revisit begins (about a second each)")
ax.set_ylabel("depth correlation with the first visit's")
ax.set_ylim(-0.3, 1.0)
ax.set_title("The latent map: the ground comes back and stays", fontsize=10)
ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
ax.tick_params(labelsize=8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "g3_persist.jpg")
print("g3_persist.jpg")
