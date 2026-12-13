#!/usr/bin/env python3
"""What the wrong-context adapters did not change: the control revisits (the view stayed in the attention
window: backing away from the wall, or from the stones) and the arm of the latent map (the first visit's
latents written back into the rolling window; nothing trained). Context full; medians over the rows of an
evaluation, against the two adapters that came before.

    python3 controls.py           # writes controls.md and controls.json next to itself
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
G3 = HERE.parent / "2026-12-12_D1_g3" / "eval"
ADAPTERS = ((G3, "pilot4", "试超参第 4 组（1200 步，P = 0）"), (G3, "stageA_009600", "阶段 A（9600 步，P = 0）"),
            (HERE / "g3", "wrong1", "第 1 组（1200 步，P = 0.15）"), (HERE / "g3", "wrong2", "第 2 组（1200 步，P = 0.3）"),
            (HERE / "g3", "wrong3", "第 3 组（1200 步，P = 0.6）"), (HERE / "g3", "wrong4", "第 4 组（1200 步，P = 1.0）"))
CONTROLS = (("wall_return", "长城，倒着退回来"), ("stonehenge_return", "巨石阵，倒着退回来"))
LOOKAWAY = (("wall_lookaway_all", "长城，看开再回头"), ("stonehenge_lookaway", "巨石阵，看开再回头"))


def med(folder, weight, s, *keys):
    node = json.loads((folder / f"g3_{weight}_{s}.json").read_text())["summary"]["by_context"]["full"]
    out = {k: node[k]["median"] for k in keys}
    out["rows"] = node["follow_oracle"]["n"]
    out["over_latent"] = node["n_follow_latent_above_gate"]
    return out


def sgn(v):
    return f"{v:+.3f}".replace("-", "\u2212")


def main():
    out = {}
    lines = ["| 适配器 | 长城，倒着退回来：跟随，对图 / 对完美图 | 不破坏 ρ / PSNR | 行 | 巨石阵，倒着退回来：跟随，对图 / 对完美图 | 不破坏 ρ / PSNR | 行 |",
             "|---|---|---|---|---|---|---|"]
    for folder, weight, label in ADAPTERS:
        d = {s: med(folder, weight, s, "follow", "follow_oracle", "keep_rho", "keep_psnr_db") for s, _ in CONTROLS}
        w, st = d["wall_return"], d["stonehenge_return"]
        lines.append(f"| {label} | {sgn(w['follow'])} / {sgn(w['follow_oracle'])} | {w['keep_rho']:.3f} / {w['keep_psnr_db']:.1f} | {w['rows']}"
                     f" | {sgn(st['follow'])} / {sgn(st['follow_oracle'])} | {st['keep_rho']:.3f} / {st['keep_psnr_db']:.1f} | {st['rows']} |")
        out[weight] = dict(controls=d)
    lines += ["", "| 适配器 | 集合 | 跟随，隐码地图那一臂（对完美图） | 过 +0.05 的行 | 对完美图的 ρ：隐码地图 → 再加完美图"
                  " | 对首访那一帧的 PSNR：原模型 → 隐码地图 | 对前一帧的 PSNR：原模型 → 隐码地图 |",
              "|---|---|---|---|---|---|---|"]
    keys = ("follow_latent_oracle", "rho_latent_oracle", "rho_latent_oracle_oracle", "psnr_visit_zero", "psnr_visit_latent",
            "psnr_prev_zero", "psnr_prev_latent")
    for folder, weight, label in ADAPTERS:
        for s, scene in LOOKAWAY:
            d = med(folder, weight, s, *keys)
            lines.append(f"| {label} | {scene} | {sgn(d['follow_latent_oracle'])} | {d['over_latent']} / {d['rows']}"
                         f" | {d['rho_latent_oracle']:.3f} → {d['rho_latent_oracle_oracle']:.3f}"
                         f" | {d['psnr_visit_zero']:.1f} → {d['psnr_visit_latent']:.1f} | {d['psnr_prev_zero']:.1f} → {d['psnr_prev_latent']:.1f} |")
            out[weight]["latent_map"] = {**out[weight].get("latent_map", {}), s: d}
    (HERE / "controls.md").write_text("\n".join(lines) + "\n")
    (HERE / "controls.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
