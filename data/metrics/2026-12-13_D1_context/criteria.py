#!/usr/bin/env python3
"""The pass criteria of experiment 1 (docs/sessions/D1-c-上下文.md, written before the run) read off the
evaluations, one line per adapter. All three must hold for the best of the four:

  1. context full, the follow against the oracle: median at least +0.20 on the Great Wall (wall_lookaway_all,
     18 rows) and on stonehenge (stonehenge_lookaway, 8 rows), and in each at least two thirds of the rows
     over +0.05;
  2. with its own labels as the condition the picture is still the base's: keep rho at least 0.90 and PSNR at
     least 20 dB (context full, both sets);
  3. G2's wall follow (the held-out wall rollouts, context full) at least +0.40.

    python3 criteria.py            # writes criteria.md and criteria.json next to itself
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = (("wall_lookaway_all", "长城"), ("stonehenge_lookaway", "巨石阵"))
ADAPTERS = [(f"wrong{n}", f"第 {n} 组") for n in (1, 2, 3, 4)]
THIRD = 2 / 3


def g3(name, s):
    path = HERE / "g3" / f"g3_{name}_{s}.json"
    if not path.is_file():
        return None
    node = json.loads(path.read_text())["summary"]["by_context"]["full"]
    return dict(follow=node["follow_oracle"]["median"], rows=node["follow_oracle"]["n"], over=node["n_follow_oracle_above_gate"],
                keep_rho=node["keep_rho"]["median"], keep_psnr=node["keep_psnr_db"]["median"])


def main():
    g2 = json.loads((HERE / "g2.json").read_text())
    out, lines = {}, ["| 适配器 | 1. 跟随（满，对完美图）：长城 / 巨石阵；各过 +0.05 的行 | 2. 不破坏：ρ / PSNR（长城、巨石阵） | 3. G2 墙（满） | 三条都过 |",
                      "|---|---|---|---|---|"]
    for name, label in ADAPTERS:
        r = {s: g3(name, s) for s, _ in SETS}
        if any(v is None for v in r.values()):
            lines.append(f"| {label} | 没有评测 | | | |")
            continue
        wall, stone = (r[s] for s, _ in SETS)
        c1 = wall["follow"] >= 0.20 and stone["follow"] >= 0.20 and wall["over"] >= THIRD * wall["rows"] and stone["over"] >= THIRD * stone["rows"]
        c2 = all(v["keep_rho"] >= 0.90 and v["keep_psnr"] >= 20.0 for v in r.values())
        wall_g2 = g2[f"{name}_heldout"]["follow"]["wall"]["full"]
        c3 = wall_g2 >= 0.40
        sgn = lambda v: f"{v:+.3f}".replace("-", "−")
        lines.append(f"| {label} | {sgn(wall['follow'])}（{wall['over']} / {wall['rows']}）/ {sgn(stone['follow'])}（{stone['over']} / {stone['rows']}）"
                     f"{'，过' if c1 else '，不过'} | {wall['keep_rho']:.3f} / {wall['keep_psnr']:.1f}，{stone['keep_rho']:.3f} / {stone['keep_psnr']:.1f}"
                     f"{'，过' if c2 else '，不过'} | {sgn(wall_g2)}{'，过' if c3 else '，不过'} | {'过' if c1 and c2 and c3 else '不过'} |")
        out[name] = dict(criterion_1=c1, criterion_2=c2, criterion_3=c3, g3=r, g2_wall_full=wall_g2)
    (HERE / "criteria.md").write_text("\n".join(lines) + "\n")
    (HERE / "criteria.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
