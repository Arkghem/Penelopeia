#!/usr/bin/env python3
"""The revisit where the view left the attention window (the two lookaway sets, context full and none), the
wrong-context adapters against the two that came before: the follow against the pseudo-label map and against
the oracle, how many rows are over the gate, the picture's depth against the oracle (the base's, with the map,
with the oracle), keep. Medians over the rows of an evaluation.

    python3 g3_summary.py            # writes g3_summary.md and g3_summary.json next to itself
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
G3 = HERE.parent / "2026-12-12_D1_g3" / "eval"
SETS = (("wall_lookaway_all", "长城（训练过的场景）"), ("stonehenge_lookaway", "巨石阵（没见过的场景）"))
ADAPTERS = ((G3, "pilot4", "试超参第 4 组（1200 步，P = 0）"), (G3, "stageA_009600", "阶段 A（9600 步，P = 0）"),
            (HERE / "g3", "wrong1", "第 1 组（1200 步，P = 0.15）"), (HERE / "g3", "wrong2", "第 2 组（1200 步，P = 0.3）"),
            (HERE / "g3", "wrong3", "第 3 组（1200 步，P = 0.6）"), (HERE / "g3", "wrong4", "第 4 组（1200 步，P = 1.0）"))


def read(folder, weight, s):
    node = json.loads((folder / f"g3_{weight}_{s}.json").read_text())["summary"]["by_context"]
    return {ctx: {k: node[ctx][k]["median"] for k in ("follow", "follow_oracle", "rho_oracle_zero", "rho_oracle_map", "rho_oracle_oracle",
                                                       "keep_rho", "keep_psnr_db", "base_revisit_oracle")} |
            dict(rows=node[ctx]["follow_oracle"]["n"], over=node[ctx]["n_follow_oracle_above_gate"]) for ctx in ("0", "full")}


def sgn(v):
    return f"{v:+.3f}".replace("-", "−")


def main():
    head = ["适配器", "长城：跟随，对图 / 对完美图（上下文满）", "过 +0.05 的行，对完美图", "长城：对完美图的 ρ，原模型 → 带图 → 带完美图",
            "长城：不破坏 ρ / PSNR", "长城：对完美图的跟随（上下文 0）",
            "巨石阵：跟随，对图 / 对完美图（上下文满）", "过 +0.05 的行，对完美图", "巨石阵：对完美图的 ρ，原模型 → 带图 → 带完美图",
            "巨石阵：不破坏 ρ / PSNR", "巨石阵：对完美图的跟随（上下文 0）"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out = {}
    for folder, weight, label in ADAPTERS:
        d = {s: read(folder, weight, s) for s, _ in SETS}
        cells = [label]
        for s, _ in SETS:
            f, z = d[s]["full"], d[s]["0"]
            cells += [f"{sgn(f['follow'])} / {sgn(f['follow_oracle'])}", f"{f['over']} / {f['rows']}",
                      f"{sgn(f['rho_oracle_zero'])} → {sgn(f['rho_oracle_map'])} → {sgn(f['rho_oracle_oracle'])}",
                      f"{f['keep_rho']:.3f} / {f['keep_psnr_db']:.1f}", sgn(z["follow_oracle"])]
        lines.append("| " + " | ".join(cells) + " |")
        out[weight] = d
    (HERE / "g3_summary.md").write_text("\n".join(lines) + "\n")
    (HERE / "g3_summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
