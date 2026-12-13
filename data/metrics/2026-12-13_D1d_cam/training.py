#!/usr/bin/env python3
"""The camera entry's four runs (train/pilot_cam.sh -> train/train_adapter.py --entry cam) next to the two
runs of the patch entry they answer (the pilot's fourth configuration and the wrong-context pilot's fourth):
how they trained, the held-out losses every 400 steps with no rolling context (with the chunk's own condition
and with NO_INFORMATION; the ratio is with / without), and for the wrong-context runs the same under a whole
but wrong context. Every evaluation draws the next held-out samples, so the losses of one step are not on the
samples of another: compare the ratios. The weights are weights.json (weights.py, run on the pod).

    python3 training.py            # writes training.md and training.json next to itself
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = HERE.parent
RUNS = {
    "cam1": HERE / "runs" / "cam1", "cam2": HERE / "runs" / "cam2", "cam3": HERE / "runs" / "cam3", "cam4": HERE / "runs" / "cam4",
    "pilot4": METRICS / "2026-12-12_D1_pilot" / "runs" / "pilot4",        # the patch entry, learning rate 1e-3, drop 0.9
    "wrong4": METRICS / "2026-12-13_D1_context" / "runs" / "wrong4",      # the patch entry, wrong context P = 1.0
}
LABEL = {"cam1": "cam1", "cam2": "cam2", "cam3": "cam3", "cam4": "cam4", "pilot4": "对照：试超参第 4 组", "wrong4": "对照：错上下文第 4 组"}
OWN = ("eval_loss", "eval_loss_no_information")
WRONG = ("eval_loss_wrong_context", "eval_loss_wrong_context_no_information")
STEPS = (400, 800, 1200)


def ratio(row, pair):
    """with / without, when the evaluation read both"""
    a, b = (row.get(k) or "" for k in pair)
    return float(a) / float(b) if a and b and float(b) > 0 else None


def one(name):
    folder = RUNS[name]
    config = json.loads((folder / "config.json").read_text())["args"]
    log = list(csv.DictReader((folder / "train_log_rank0.csv").open()))
    samples = list(csv.DictReader((folder / "samples_rank0.csv").open()))
    loss = [float(r["loss"]) for r in log]
    wrong = [r.get("wrong_context", "0") == "1" for r in samples]      # the pilot of 12 December has no such column
    out = dict(name=name, entry=config.get("entry", "patch"), lr=config["lr"], drop=config["context_drop"], p=config.get("wrong_context", 0.0),
               seed=config.get("seed", 0), steps=int(log[-1]["step"]), samples=len(samples), wrong=int(sum(wrong)),
               samples_per_s=float(np.median([float(r["samples_per_s"]) for r in log])), peak_gb=max(float(r["peak_mem_gb"]) for r in log),
               loss_first=float(np.mean(loss[:3])), loss_last=float(np.mean(loss[-3:])), evals=[])
    for r in log:
        if r[OWN[0]]:
            out["evals"].append(dict(step=int(r["step"]), own=float(r[OWN[0]]), blind=float(r[OWN[1]]), ratio=ratio(r, OWN),
                                     wrong_own=float(r[WRONG[0]]) if r.get(WRONG[0]) else None,
                                     wrong_blind=float(r[WRONG[1]]) if r.get(WRONG[1]) else None, wrong_ratio=ratio(r, WRONG)))
    return out


def main():
    runs = [one(name) for name in RUNS if (RUNS[name] / "config.json").is_file()]
    weights = json.loads((HERE / "weights.json").read_text())["weights"] if (HERE / "weights.json").is_file() else {}
    smoke = json.loads((HERE / "smoke_cam.json").read_text()) if (HERE / "smoke_cam.json").is_file() else {}

    head = ["组", "入口", "学习率", "错上下文 P", "种子", "步数", "错上下文的样本", "每进程样本每秒", "显存峰值（GB）", "训练损失：前 300 步 → 末 300 步",
            "权重的范数", "加给相机嵌入的量（α = 1，占相机嵌入的份额）"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        w = weights.get(r["name"], {})
        added = "—"
        if "added_rms" in w and smoke:
            added = f"{w['added_rms']:.4f}（{100 * w['added_rms'] / smoke['embedding_rms']:.1f}%）"
        lines.append(f"| {LABEL[r['name']]} | {r['entry']} | {r['lr']:g} | {r['p']:g} | {r['seed']} | {r['steps']} | {r['wrong']}（{100 * r['wrong'] / r['samples']:.0f}%）"
                     f" | {r['samples_per_s']:.3f} | {r['peak_gb']:.1f} | {r['loss_first']:.4f} → {r['loss_last']:.4f} | "
                     f"{w.get('norm', '—')} | {added} |")

    head = ["组", "入口"] + [f"第 {s} 步：带条件 / 不带 / 比" for s in STEPS]             # 比：带条件除以不带；没有上下文
    lines += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        cells = []
        for s in STEPS:
            e = [x for x in r["evals"] if x["step"] == s]
            cells.append(f"{e[0]['own']:.4f} / {e[0]['blind']:.4f} / {e[0]['ratio']:.2f}" if e and e[0]["ratio"] else "—")
        lines.append(f"| {LABEL[r['name']]} | {r['entry']} | " + " | ".join(cells) + " |")

    wrong_rows = [r for r in runs if any(e["wrong_ratio"] for e in r["evals"])]
    if wrong_rows:                                                         # 上下文满而是错的
        lines += ["", "| " + " | ".join(["组", "入口"] + [f"第 {s} 步：带条件 / 不带 / 比" for s in STEPS]) + " |",
                  "|" + "---|" * (len(STEPS) + 2)]
    for r in wrong_rows:
        cells = []
        for s in STEPS:
            e = [x for x in r["evals"] if x["step"] == s]
            cells.append(f"{e[0]['wrong_own']:.4f} / {e[0]['wrong_blind']:.4f} / {e[0]['wrong_ratio']:.2f}" if e and e[0]["wrong_ratio"] else "—")
        lines.append(f"| {LABEL[r['name']]} | {r['entry']} | " + " | ".join(cells) + " |")
    (HERE / "training.md").write_text("\n".join(lines) + "\n")
    (HERE / "training.json").write_text(json.dumps(runs, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
