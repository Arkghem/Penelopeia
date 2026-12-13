#!/usr/bin/env python3
"""G3's evaluations (train/g3_runs.sh -> train/g3_revisit.py) as two tables, an evaluation a row.

    python train/g3_table.py data/metrics/2026-12-12_D1_g3/eval --out table.md

Every g3_<weight>_<set>.json under the folder is a row. The first table reads the pictures against the map
the pseudo-labels make; the second against the oracle, the first visit's own labels at the revisit's
camera, where there is one (train/g3_revisit.py). What share of the frame the map reaches, what the
engine remembered by itself (base_revisit), how well the picture's depth agrees with the map without and
with it (rho, context full), the follow (G3's number, gate +0.05) with and without rolling context, how
many rows are over the gate, and keep (the picture with its own labels against the base's). Medians over
the rows of an evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# The revisit recordings of the lookaway and return routes are not in the training data at all (the trainer
# saw the wall walked forward and looked back), so "every sixth rollout" of them is a subset, not more
# held out than the rest; the lookback and walkback ones are cut as the trainer's split cuts its own.
SETS = dict(stonehenge_lookaway="巨石阵，看开 7 秒再回头看", wall_lookaway="长城，看开再回头看（子集，每 6 段取 1 段）", wall_lookaway_all="长城，看开再回头看（全部段）",
            wall_return_all="长城，倒着退回来（全部段）", wall_return="长城，倒着退回来（子集，每 6 段取 1 段）", wall_lookback="长城，站着回头（留出）",
            wall_walkback="长城，走回去（留出）", stonehenge_return="巨石阵，倒着退回来", stonehenge_lookback="巨石阵，站着回头",
            stonehenge_walkback="巨石阵，走回去")
REASONS = {"the map reaches too little of the revisit": "图够到的太少", "the camera neither turns around nor comes back": "既不回头也不往回走"}
HEAD = (["适配器", "集合", "评了的段", "没评的段", "图够到的比例", "引擎自己回访的 ρ", "对图的 ρ：原模型 → 带图（上下文满）",
         "跟随（上下文 0 / 满）", "过 +0.05 的行（0 / 满）", "不破坏 ρ（0 / 满）", "图够不到的地方 ρ（满）"],
        ["适配器", "集合", "有完美图的行", "图和完美图的 ρ", "引擎自己回访的 ρ", "对完美图的 ρ：原模型 → 带图 → 带完美图（上下文满）",
         "跟随（上下文 0）：带图 / 带完美图", "跟随（上下文满）：带图 / 带完美图", "过 +0.05 的行（0 / 满），对完美图"],
        ["适配器", "集合", "行数", "对完美图的 ρ：原模型 → 隐码地图 → 隐码地图加完美图", "跟随：隐码地图 / 再加完美图（对完美图）",
         "过 +0.05 的行，隐码地图", "对图的跟随：隐码地图",
         "PSNR 对首访的帧：引擎录下的回访 / 原模型 / 隐码地图 / 隐码地图加完美图"],
        ["适配器", "集合", "行数", "对前一帧的 PSNR：引擎录下的回访 / 原模型 / 隐码地图 / 隐码地图加完美图",
         "对完美图的 ρ，放回以后第几块：0 / 1 / 2 / 3 / 4（隐码地图）", "同上，引擎自己（它录下的那几块）"])
TITLES = ("对伪标签建的图", "对完美图（首访在同一台相机上的标签）", "隐码地图（首访的隐码放回上下文；上下文满）",
          "隐码地图的切换和维持（上下文满）")
COUNTS = (("n_follow_above_gate", "follow"), ("n_follow_oracle_above_gate", "follow_oracle"),
          ("n_follow_latent_above_gate", "follow_latent_oracle"))


def med(evaluation, context, key):
    """The median of `key` under one context length of an evaluation's summary (None when it has no rows)."""
    node = (evaluation.get("by_context") or {}).get(context)
    return None if not node else (node.get(key) or {}).get("median")


def allmed(evaluation, key):
    """The same over all the rows of an evaluation's summary."""
    node = evaluation.get("all")
    return None if not node else (node.get(key) or {}).get("median")


def count(evaluation, key):
    node = evaluation.get("all") or {}
    return (node.get(key) or {}).get("n", 0)


def fmt(value, signed=False, digits=3):
    return "—" if value is None else (f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}")


def gate(node, key="follow"):
    """'over the gate / rows' of a context node: against the map, the oracle or with the latent map."""
    f = node.get(key) or {}
    over = next((node.get(name, 0) for name, k in COUNTS if k == key), 0)
    return f"{over} / {f.get('n', 0)}" if f else "—"


def row_of(path: Path, weight: str, set_name: str, g: dict) -> list:
    s = g.get("summary") or {}
    name = SETS.get(set_name, set_name)
    if "error" in s:
        return [weight, name, f"汇总出错：{s['error'][:60]}"] * 4 + [""] * 30
    refused = g.get("refused", {})
    n0, nf = s["by_context"].get("0") or {}, s["by_context"].get("full") or {}
    rows = g.get("rows", [])
    why = "；".join(sorted({REASONS.get(r, r) for r in refused.values()}))
    lost = str(len(refused)) + (f"（{why}）" if refused else "")
    n_oracle = count(s, "follow_oracle")
    n_latent = count(s, "follow_latent_oracle")
    first = [weight, name, str(s.get("rollouts", len({r["item"] for r in rows}))), lost,
             fmt(allmed(s, "cover")), fmt(allmed(s, "base_revisit"), True),
             f"{fmt(med(s, 'full', 'rho_map_zero'), True)} → {fmt(med(s, 'full', 'rho_map_map'), True)}",
             f"{fmt(med(s, '0', 'follow'), True)} / {fmt(med(s, 'full', 'follow'), True)}",
             f"{gate(n0)}，{gate(nf)}",
             f"{fmt(med(s, '0', 'keep_rho'))} / {fmt(med(s, 'full', 'keep_rho'))}",
             fmt(med(s, "full", "keep_unknown_rho"))]
    second = [weight, name, str(n_oracle) if n_oracle else "没有（回访的视角首访没到过）",
              fmt(allmed(s, "map_vs_oracle"), True), fmt(allmed(s, "base_revisit_oracle"), True),
              " → ".join(fmt(med(s, "full", k), True) for k in ("rho_oracle_zero", "rho_oracle_map", "rho_oracle_oracle")),
              " / ".join(fmt(med(s, "0", k), True) for k in ("follow_map_vs_oracle", "follow_oracle")),
              " / ".join(fmt(med(s, "full", k), True) for k in ("follow_map_vs_oracle", "follow_oracle")),
              f"{gate(n0, 'follow_oracle')}，{gate(nf, 'follow_oracle')}"]
    third = [weight, name, str(n_latent) if n_latent else "没有"]
    if n_latent:                                   # only the evaluations with the latent map have these
        third += [" → ".join(fmt(med(s, "full", k), True) for k in ("rho_oracle_zero", "rho_latent_oracle", "rho_latent_oracle_oracle")),
                  " / ".join(fmt(med(s, "full", k), True) for k in ("follow_latent_oracle", "follow_latent_oracle_oracle")),
                  gate(nf, "follow_latent_oracle"), fmt(med(s, "full", "follow_latent_map"), True),
                  " / ".join(fmt(med(s, "full", f"psnr_visit_{k}"), False, 1) for k in ("recorded", "zero", "latent", "latent_oracle"))]
    else:
        third += [""] * 5
    fourth = [weight, name, str(n_latent) if n_latent else "没有"]
    if n_latent:
        def db(key):
            return fmt(med(s, "full", key), False, 1)

        def rhos(first, prefix):
            """Against the oracle: the revisit chunk, then the chunks generated on (the medians)."""
            return " / ".join(fmt(v, True) for v in [med(s, "full", first)] + [med(s, "full", f"{prefix}{n}") for n in range(1, 5)])
        fourth += [" / ".join(db(f"psnr_prev_{k}") for k in ("recorded", "zero", "latent", "latent_oracle")),
                   rhos("rho_latent_oracle", "rho_persist_"), rhos("base_revisit_oracle", "rho_recorded_")]
    else:
        fourth += [""] * 3
    return first + second + third + fourth


def maps_row(g: dict, set_name: str) -> list:
    """A row of the third table, from a g3maps_<set>.json (train/g3_maps.py)."""
    s = g.get("summary") or {}

    def m(key, signed=False):
        return fmt((s.get(key) or {}).get("median"), signed)
    n = lambda key: str((s.get(key) or {}).get("n", 0))
    single = (s.get("map_vs_oracle_single") or {}).get("median")
    return [SETS.get(set_name, set_name), str(s.get("rollouts", 0)), n("own_vs_map"), n("own_vs_oracle"), m("cover"),
            f"{fmt(single, True)} → {m('map_vs_oracle', True)}", m("own_vs_oracle", True), m("oracle_gap_u")]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="where the g3_<weight>_<set>.json are")
    p.add_argument("--out", default=None, help="the tables, as markdown")
    args = p.parse_args(argv)
    folder = Path(args.folder).expanduser()
    paths = sorted(p for p in folder.glob("g3_*_*.json") if not p.name.startswith("g3maps_"))
    maps = sorted(folder.glob("g3maps_*.json"))
    if not paths and not maps:
        sys.exit(f"no g3_<weight>_<set>.json and no g3maps_<set>.json under {args.folder}")
    rows = []
    for path in paths:                       # g3_<weight>_<set>: the weight may carry a step or an alpha, so the set is matched at the end
        set_name = next(n for n in SETS if path.stem.endswith("_" + n))
        weight = path.stem[len("g3_"):-len(set_name) - 1]
        rows.append(row_of(path, weight, set_name, json.loads(path.read_text())))
    text = ""
    for i, (a, b) in enumerate(((0, 11), (11, 20), (20, 28), (28, 34))):
        if not rows or (i >= 2 and all(r[22] in ("没有", "") for r in rows)):
            continue
        lines = ["| " + " | ".join(HEAD[i]) + " |", "|" + "---|" * len(HEAD[i])]
        lines += ["| " + " | ".join(r[a:b]) + " |" for r in rows]
        text += f"**{TITLES[i]}**\n\n" + "\n".join(lines) + "\n\n"
    if maps:                                   # the maps themselves, labels only (train/g3_maps.py)
        head = ["集合", "读到的段", "行数", "有完美图的行", "图够到的比例", "图和完美图的 ρ：单点最近者胜 → 摊开取中位数",
                "引擎回访的深度对完美图的 ρ", "完美图离回访相机（u）"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for path in maps:
            lines.append("| " + " | ".join(maps_row(json.loads(path.read_text()), path.stem[len("g3maps_"):])) + " |")
        text += "**图本身有多好（只有标签，不出图）**\n\n" + "\n".join(lines) + "\n\n"
    print(text, end="")
    if args.out:
        Path(args.out).expanduser().write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
