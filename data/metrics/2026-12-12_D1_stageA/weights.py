#!/usr/bin/env python3
"""Stage A's adapters (runs/stageA/adapter_<step>.npz, the depth columns of the patch embedding,
[1536, 4, 1, 2, 2] float32, 24,576 parameters) as vectors over the run: how far each got from zero (the
norm) and whether they keep pointing the same way (the cosine between neighbours, and with the pilot's
fourth adapter, the 1200 steps stage A starts from again). Writes eval/weight_norms.json.

    python3 weights.py
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "stageA"
PILOT4 = HERE.parent / "2026-12-12_D1_pilot" / "runs" / "pilot4" / "adapter.npy"

w4 = np.load(PILOT4).astype(np.float64).ravel()
steps, out = [], []
prev = None
for path in sorted(RUN.glob("adapter_0*.npz")):
    w = np.load(path)["weight"].astype(np.float64).ravel()
    step = int(path.stem.split("_")[1])
    steps.append(step)
    out.append(dict(step=step, norm=round(float(np.linalg.norm(w)), 4), abs_mean=round(float(np.abs(w).mean()), 5),
                    cosine_pilot4=round(float((w * w4).sum() / (np.linalg.norm(w) * np.linalg.norm(w4))), 4),
                    cosine_previous=None if prev is None else round(float((w * prev).sum() / (np.linalg.norm(w) * np.linalg.norm(prev))), 4)))
    prev = w

log = list(csv.DictReader(open(RUN / "train_log_rank0.csv")))
evals = [dict(step=int(r["step"]), held_out_loss=float(r["eval_loss"]), no_information=float(r["eval_loss_no_information"]),
              ratio=round(float(r["eval_loss"]) / float(r["eval_loss_no_information"]), 4))
         for r in log if r["eval_loss"]]
rates = [float(r["samples_per_s"]) for r in log if r["samples_per_s"]]
summary = dict(pilot4_final_norm=round(float(np.linalg.norm(w4)), 4), adapters=out, held_out_eval=evals,
               samples_per_s_per_process=dict(min=round(min(rates), 3), median=round(float(np.median(rates)), 3), max=round(max(rates), 3)),
               peak_mem_gb=sorted({r["peak_mem_gb"] for r in log}),
               train_loss=dict(first_1000=round(float(np.mean([float(r["loss"]) for r in log if int(r["step"]) <= 1000])), 5),
                               last_600=round(float(np.mean([float(r["loss"]) for r in log if int(r["step"]) >= steps[-1] - 600])), 5)))
(HERE / "eval").mkdir(exist_ok=True)
(HERE / "eval" / "weight_norms.json").write_text(json.dumps(summary, indent=1))
for a in out:
    print(f"{a['step']:5d}: norm {a['norm']:6.2f}, cosine with pilot4 {a['cosine_pilot4']:+.3f}, with the one before {a['cosine_previous']}")
for e in evals:
    print(f"{e['step']:5d}: held-out loss {e['held_out_loss']:.4f}, without information {e['no_information']:.4f}, ratio {e['ratio']:.3f}")
print("samples/s per process", summary["samples_per_s_per_process"], "peak", summary["peak_mem_gb"], "train loss", summary["train_loss"])
