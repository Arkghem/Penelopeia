#!/usr/bin/env python3
"""The G2 evaluations of the hyper-parameter pilot (train/pilot.sh -> train/eval_adapter.py) as one table,
per context length. Read the JSONs where they were pulled to:

    python3 table.py eval/pilot1_heldout.json=lr1e-3_drop0.6 ... --out table.md

follow is rho of the picture's depth with the perturbed target minus the base model's rho with that
same target (rho_zero_on: the base model's picture has nothing of the target, so follow starts near
the distance to 1); keep is how much of the base model's picture is left when the condition agrees
with it. Medians over the rows; in brackets the 10th and 90th percentiles.
"""
import argparse
import json
import sys
from pathlib import Path

KINDS = (("wall", "墙"), ("floor", "地面"), ("mirror", "镜像"), ("layout", "布局"))


def cell(stats, signed=False):
    if not stats:
        return "—"
    return (f"{stats['median']:+.3f}（{stats['p10']:+.3f} 到 {stats['p90']:+.3f}）" if signed
            else f"{stats['median']:.3f}（{stats['p10']:.2f} 到 {stats['p90']:.2f}）")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("evaluations", nargs="+", help="file.json=label")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    rows, contexts = [], []
    for spec in args.evaluations:
        path, label = spec.split("=", 1)
        g = json.loads(Path(path).read_text())
        for context, s in g["summary"].items():
            if context not in contexts:
                contexts.append(context)
            rows.append((label, path, context, s))
    kinds = [k for k, _ in KINDS if any(k in s.get("follow", {}) for *_, s in rows)]
    head = ["配置", "文件", "上下文", "段数", "原模型 ρ", "带条件 ρ"]
    head += [f"跟随 {name}" for k, name in KINDS if k in kinds]
    head += [f"原模型对{name}目标的 ρ" for k, name in KINDS if k in kinds]
    head += ["不破坏 ρ", "不破坏 dB"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, path, context, s in rows:
        f, b = s.get("follow", {}), s.get("base_on_target", {})
        line = [label, Path(path).name, context, str(s["base"]["n"] if s.get("base") else 0),
                cell(s.get("base")), cell(s.get("own"))]
        line += [cell(f.get(k), True) for k in kinds]
        line += [cell(b.get(k)) for k in kinds]
        line += [cell(s.get("keep_rho")), cell(s.get("keep_psnr_db"))]
        lines.append("| " + " | ".join(line) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
