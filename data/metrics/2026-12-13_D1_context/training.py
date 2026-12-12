#!/usr/bin/env python3
"""The wrong-context runs (train/pilot_wrong.sh -> train/train_adapter.py; wrong0 is the control) in two
tables: what they trained on and how fast, and the held-out losses every 400 steps, with no rolling context
and under a whole but wrong context (with the chunk's own condition and with NO_INFORMATION; the ratio is with
/ without, as in the stage A results). Every evaluation draws the next held-out samples, so the losses of one
step are not on the samples of another: compare the ratios.

    python3 training.py            # writes training.md and training.json next to itself
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OWN = ("eval_loss", "eval_loss_no_information")                     # no context
WRONG = ("eval_loss_wrong_context", "eval_loss_wrong_context_no_information")
LABEL = {0: "对照（试超参第 4 组，P = 0）", 1: "第 1 组", 2: "第 2 组", 3: "第 3 组", 4: "第 4 组"}
ORDER = (0, 1, 2, 3, 4)


def ratio(row, pair):
    """with / without, when the evaluation read both"""
    a, b = (row.get(k) or "" for k in pair)
    return float(a) / float(b) if a and b and float(b) > 0 else None


def one(n):
    folder = RUNS / f"wrong{n}"
    config = json.loads((folder / "config.json").read_text())["args"]
    log = list(csv.DictReader((folder / "train_log_rank0.csv").open()))
    samples = list(csv.DictReader((folder / "samples_rank0.csv").open()))
    loss = [float(r["loss"]) for r in log]
    wrong = [r["wrong_context"] == "1" for r in samples]
    out = dict(n=n, p=config["wrong_context"], distance=config["wrong_distance"], lr=config["lr"], drop=config["context_drop"],
               steps=int(log[-1]["step"]), samples=len(samples), wrong=int(sum(wrong)), wrong_share=sum(wrong) / len(wrong),
               samples_per_s=float(np.median([float(r["samples_per_s"]) for r in log])),
               peak_gb=max(float(r["peak_mem_gb"]) for r in log),
               loss_first=float(np.mean(loss[:3])), loss_last=float(np.mean(loss[-3:])), evals=[])
    for r in log:
        if r[OWN[0]]:
            out["evals"].append(dict(step=int(r["step"]), own=float(r[OWN[0]]), blind=float(r[OWN[1]]), ratio=ratio(r, OWN),
                                     wrong_own=float(r[WRONG[0]]), wrong_blind=float(r[WRONG[1]]), wrong_ratio=ratio(r, WRONG)))
    return out


def main():
    runs = [one(n) for n in ORDER if (RUNS / f"wrong{n}" / "config.json").is_file()]
    head = ["组", "P", "距离（块）", "步数", "样本", "错上下文的样本", "每进程样本每秒", "显存峰值（GB）", "训练损失：前 300 步 → 末 300 步"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        if r["n"] == 0:
            continue                                   # the control trained nothing: it is only read
        lines.append(f"| {LABEL[r['n']]} | {r['p']} | {r['distance']} | {r['steps']} | {r['samples']} | {r['wrong']}（{r['wrong_share'] * 100:.0f}%）"
                     f" | {r['samples_per_s']:.3f} | {r['peak_gb']:.1f} | {r['loss_first']:.4f} → {r['loss_last']:.4f} |")
    head = ["组", "P", "步数", "上下文 0：带条件 / 不带 / 比", "错上下文（满）：带条件 / 不带 / 比"]     # 比：带条件除以不带
    lines += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        for e in r["evals"]:
            cell = lambda a, b, c: f"{a:.4f} / {b:.4f} / {c:.2f}" if c is not None else f"{a:.4f} / {b:.4f} / —"
            lines.append(f"| {LABEL[r['n']]} | {'0' if r['n'] == 0 else r['p']} | {'只读一次' if r['n'] == 0 else e['step']} | {cell(e['own'], e['blind'], e['ratio'])} | "
                         f"{cell(e['wrong_own'], e['wrong_blind'], e['wrong_ratio'])} |")
    (HERE / "training.md").write_text("\n".join(lines) + "\n")
    (HERE / "training.json").write_text(json.dumps(runs, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
