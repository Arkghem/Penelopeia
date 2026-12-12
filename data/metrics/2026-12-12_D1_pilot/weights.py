#!/usr/bin/env python3
"""The four pilot adapters (runs/pilot<N>/adapter.npy, [1536, 4, 1, 2, 2] float32: the depth columns of
the patch embedding) compared as vectors: how far each got from zero (the norm) and whether they point
the same way (the cosine). After 1200 steps at a constant learning rate AdamW without weight decay moves
every coordinate by about lr a step, so the norm follows the learning rate unless the direction matters.

    python3 weights.py            # writes eval/weight_norms.json
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PILOTS = {1: (1e-3, 0.6), 2: (3e-4, 0.6), 3: (3e-3, 0.6), 4: (1e-3, 0.9)}

w = {n: np.load(HERE / f"runs/pilot{n}/adapter.npy").astype(np.float64).ravel() for n in PILOTS}
out = dict(pilots={str(n): dict(lr=PILOTS[n][0], context_drop=PILOTS[n][1], parameters=int(w[n].size),
                                norm=round(float(np.linalg.norm(w[n])), 4),
                                abs_mean=round(float(np.abs(w[n]).mean()), 5),
                                nonzero=int((w[n] != 0).sum())) for n in PILOTS},
           cosine={f"pilot{a} vs pilot{b}": round(float((w[a] * w[b]).sum() / (np.linalg.norm(w[a]) * np.linalg.norm(w[b]))), 4)
                   for a in PILOTS for b in PILOTS if a < b})
(HERE / "eval/weight_norms.json").write_text(json.dumps(out, indent=1))
for n in PILOTS:
    p = out["pilots"][str(n)]
    print(f"pilot{n} (lr {p['lr']:g}, drop {p['context_drop']}): norm {p['norm']}, abs mean {p['abs_mean']}")
for k, v in out["cosine"].items():
    print(f"cosine {k}: {v}")
