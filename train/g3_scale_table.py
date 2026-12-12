#!/usr/bin/env python3
"""Experiment 0 of docs/深度条件训练方案.md as one table: the depth adapter against a quieter context.
Each evaluation (train/g3_runs.sh SCALE=... -> train/g3_revisit.py --context-scale) is a row.

    python train/g3_scale_table.py data/metrics/2026-12-13_D1_context/g3scale --out table.md

The rolling context's values in the cache are multiplied by the scale before each picture is generated: the
context is still attended to where it was and only says less. Columns: the follow the adapter gives (against
the map and against the oracle) with no rolling context and with all of it, how many rows are over the gate,
the picture's depth against the oracle (the base's, with the map, with the oracle), what the engine remembered
by itself, keep (the picture with its own labels against the base's), and what the pictures lose as the context
gets quieter: PSNR against the first visit's frame, and against the frame before. Medians over the rows of an
evaluation, context full unless it says otherwise.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from g3_table import SETS, allmed, count, fmt, gate, med

HEAD = ["适配器", "系数", "集合", "有完美图的行", "引擎自己回访的 ρ", "跟随，对图（上下文 0 / 满）", "跟随，对完美图（上下文 0 / 满）",
        "过 +0.05 的行，对完美图（0 / 满）", "对完美图的 ρ：原模型 → 带图 → 带完美图（满）",
        "不破坏（满）：ρ / PSNR", "对首访那一帧的 PSNR（满）：原模型 / 带图 / 带完美图", "对前一帧的 PSNR（满）：原模型 / 带图 / 带完美图"]


def split_name(path: Path):
    """g3_<weight>[_s<scale>]_<set>.json -> (weight without the scale, scale, set)."""
    set_name = next(n for n in SETS if path.stem.endswith("_" + n))
    weight = path.stem[len("g3_"):-len(set_name) - 1]
    if "_s" in weight and weight.rsplit("_s", 1)[1].replace(".", "", 1).isdigit():
        weight, scale = weight.rsplit("_s", 1)
        return weight, float(scale), set_name
    return weight, 1.0, set_name


def row_of(path: Path) -> list:
    weight, scale, set_name = split_name(path)
    g = json.loads(path.read_text())
    s = g.get("summary") or {}
    if "error" in s:
        return [weight, f"{scale:g}", SETS.get(set_name, set_name), f"汇总出错：{s['error'][:60]}"] + [""] * 8
    n0, nf = s["by_context"].get("0") or {}, s["by_context"].get("full") or {}
    n_oracle = count(s, "follow_oracle")
    return [weight, f"{scale:g}", SETS.get(set_name, set_name), str(n_oracle) if n_oracle else "没有",
            fmt(allmed(s, "base_revisit_oracle"), True),
            f"{fmt(med(s, '0', 'follow'), True)} / {fmt(med(s, 'full', 'follow'), True)}",
            f"{fmt(med(s, '0', 'follow_oracle'), True)} / {fmt(med(s, 'full', 'follow_oracle'), True)}",
            f"{gate(n0, 'follow_oracle')}，{gate(nf, 'follow_oracle')}",
            " → ".join(fmt(med(s, "full", k), True) for k in ("rho_oracle_zero", "rho_oracle_map", "rho_oracle_oracle")),
            f"{fmt(med(s, 'full', 'keep_rho'))} / {fmt(med(s, 'full', 'keep_psnr_db'), False, 1)}",
            " / ".join(fmt(med(s, "full", f"psnr_visit_{k}"), False, 1) for k in ("zero", "map", "oracle")),
            " / ".join(fmt(med(s, "full", f"psnr_prev_{k}"), False, 1) for k in ("zero", "map", "oracle"))]


def table(paths: list) -> str:
    """Rows sorted by set, adapter and scale (1 first); scales across, as a column."""
    order = {name: i for i, name in enumerate(SETS)}
    rows = [row_of(p) for p in sorted(paths, key=lambda p: (order[split_name(p)[2]], split_name(p)[0], -split_name(p)[1]))]
    lines = ["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="where the g3_<weight>[_s<scale>]_<set>.json are")
    p.add_argument("--out", default=None, help="the table, as markdown")
    args = p.parse_args(argv)
    paths = sorted(Path(args.folder).expanduser().glob("g3_*_*.json"))
    if not paths:
        sys.exit(f"no g3_<weight>_<set>.json under {args.folder}")
    text = re.sub(r"-(?=\d)", "\u2212", table(paths))     # a minus sign before a digit, as the other tables in the results have it
    print(text, end="")
    if args.out:
        Path(args.out).expanduser().write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
