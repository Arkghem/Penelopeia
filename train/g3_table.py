#!/usr/bin/env python3
"""G3's evaluations (train/g3_runs.sh -> train/g3_revisit.py) as one table, an evaluation a row.

    python train/g3_table.py data/metrics/2026-12-12_D1_g3/eval --out table.md

Every g3_<weight>_<set>.json under the folder is a row: what share of the frame the map reaches, what
the engine remembered by itself (base_revisit), how well the picture's depth agrees with the map without
and with it (rho, context full), the follow (G3's number, gate +0.05) with and without rolling context,
how many rows are over the gate, and keep (the picture with its own labels against the base's). Medians
over the rows of an evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SETS = dict(stonehenge_lookaway="巨石阵，看开 7 秒再回头看", wall_lookaway="长城，看开再回头看（留出）", wall_lookaway_all="长城，看开再回头看（全部段）",
            wall_return_all="长城，倒着退回来（全部段）", wall_return="长城，倒着退回来（留出）", wall_lookback="长城，站着回头（留出）",
            wall_walkback="长城，走回去（留出）", stonehenge_return="巨石阵，倒着退回来", stonehenge_lookback="巨石阵，站着回头",
            stonehenge_walkback="巨石阵，走回去")
CONTEXTS = ("0", "full")


def med(evaluation, context, key):
    """The median of `key` under one context length of an evaluation's summary (None when it has no rows)."""
    node = (evaluation.get("by_context") or {}).get(context)
    return None if not node else (node.get(key) or {}).get("median")


def allmed(evaluation, key):
    """The same over all the rows of an evaluation's summary."""
    node = evaluation.get("all")
    return None if not node else (node.get(key) or {}).get("median")


def fmt(value, signed=False, digits=3):
    return "—" if value is None else (f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="where the g3_<weight>_<set>.json are")
    p.add_argument("--out", default=None, help="the table, as markdown")
    args = p.parse_args(argv)
    paths = sorted(Path(args.folder).expanduser().glob("g3_*_*.json"))
    if not paths:
        sys.exit(f"no g3_<weight>_<set>.json under {args.folder}")
    head = ["适配器", "集合", "评了的段", "没评的段", "图够到的比例", "引擎自己回访的 ρ", "对图的 ρ：原模型 → 带图（上下文满）",
            "跟随（上下文 0 / 满）", "过 +0.05 的行（0 / 满）", "不破坏 ρ（0 / 满）", "图够不到的地方 ρ（满）"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for path in paths:
        g = json.loads(path.read_text())
        _, weight, set_name = path.stem.split("_", 2)
        s = g.get("summary") or {}
        if "error" in s:
            lines.append(f"| {weight} | {SETS.get(set_name, set_name)} | 汇总出错：{s['error'][:60]} |" + " |" * 9)
            continue
        refused = g.get("refused", {})
        n0 = s["by_context"].get("0") or {}
        nf = s["by_context"].get("full") or {}
        rows = g.get("rows", [])
        def gate(ctx):
            node = s["by_context"].get(ctx) or {}
            f = node.get("follow") or {}
            return f"{node.get('n_follow_above_gate', 0)} / {f.get('n', 0)}" if f else "—"
        lines.append("| " + " | ".join([
            weight, SETS.get(set_name, set_name), str(s.get("rollouts", len({r["item"] for r in rows}))),
            str(len(refused)) + (f"（{'; '.join(sorted(set(refused.values())))[:40]}）" if refused else ""),
            fmt(allmed(s, "cover")), fmt(allmed(s, "base_revisit"), True),
            f"{fmt(med(s, 'full', 'rho_map_zero'), True)} → {fmt(med(s, 'full', 'rho_map_map'), True)}",
            f"{fmt(med(s, '0', 'follow'), True)} / {fmt(med(s, 'full', 'follow'), True)}",
            f"{gate('0')}，{gate('full')}",
            f"{fmt(med(s, '0', 'keep_rho'))} / {fmt(med(s, 'full', 'keep_rho'))}",
            fmt(med(s, "full", "keep_unknown_rho"))]) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).expanduser().write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
