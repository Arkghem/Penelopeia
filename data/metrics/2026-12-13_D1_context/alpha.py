#!/usr/bin/env python3
"""The wrong-context adapters with the condition's strength doubled (g3_runs.sh ALPHA=2, g3alpha/), against the
same adapters at the strength they were trained with (g3curve/, their 1200-step checkpoints): does the
direction these adapters learned take more strength without the picture going? The evaluations are alike (no
latent-map pictures, the same rows), context full. Medians over the rows of an evaluation.

    python3 alpha.py            # writes alpha.md and alpha.json next to itself
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = (("wall_lookaway_all", "长城（训练过的场景）"), ("stonehenge_lookaway", "巨石阵（没见过的场景）"))
ADAPTERS = ((4, "第 4 组（P = 1.0）"), (3, "第 3 组（P = 0.6）"))
FIELDS = (("follow", "跟随，对图"), ("follow_oracle", "跟随，对完美图"), ("rho_oracle_oracle", "带完美图的画面对完美图的 ρ"), ("keep_rho", "不破坏 ρ"),
          ("keep_psnr_db", "不破坏 PSNR"), ("psnr_prev_zero", "原模型的画面对前一帧的 PSNR"), ("psnr_prev_map", "带图的画面对前一帧的 PSNR"),
          ("psnr_prev_oracle", "带完美图的画面对前一帧的 PSNR"), ("psnr_visit_zero", "原模型的画面对首访那一帧的 PSNR"),
          ("psnr_visit_map", "带图的画面对首访那一帧的 PSNR"), ("psnr_visit_oracle", "带完美图的画面对首访那一帧的 PSNR"))


def load(path):
    if not path.is_file():
        return None
    g = json.loads(path.read_text())
    node = g["summary"]["by_context"]["full"]
    return {k: (node.get(k) or {}).get("median") for k, _ in FIELDS} | dict(rows=node["follow_oracle"]["n"], over=node["n_follow_oracle_above_gate"])


def main():
    out, lines = {}, ["| 适配器 | α | 集合 | 过 +0.05 的行，对完美图 | " + " | ".join(label for _, label in FIELDS) + " |",
                      "|" + "---|" * (5 + len(FIELDS))]
    for n, label in ADAPTERS:
        for s, scene in SETS:
            a1 = load(HERE / "g3curve" / f"g3_wrong{n}_001200_{s}.json")
            a2 = load(HERE / "g3alpha" / f"g3_wrong{n}_a2_{s}.json")
            for alpha, d in ((1, a1), (2, a2)):
                if d is None:
                    continue
                cells = []
                for key, _ in FIELDS:
                    v = d[key]
                    signed = key.startswith("follow")
                    cells.append("—" if v is None else (f"{v:+.3f}" if signed else f"{v:.3f}" if v <= 1.5 else f"{v:.1f}").replace("-", "−"))
                lines.append(f"| {label} | {alpha} | {scene} | {d['over']} / {d['rows']} | " + " | ".join(cells) + " |")
                out[f"wrong{n}_a{alpha}_{s}"] = d
    (HERE / "alpha.md").write_text("\n".join(lines) + "\n")
    (HERE / "alpha.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
