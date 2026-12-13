#!/usr/bin/env python3
"""The pilot's adapters as weights, and for the camera entry what they add to the camera embedding (D1-d).
Run on the pod, where the adapters and the recordings are:

    cd ~/Penelopeia && . ~/lingbot-world-v2-realtime/.venv/bin/activate && python /tmp/d1d/weights.py \
        --out /tmp/d1d/weights.json            # writes weights.json; pull it back next to this file

For every run under --runs (cam1 to cam4: the camera entry; pilot4 and wrong4: the patch entry, for scale):
the shape, the norm and the RMS of the 24,576 weights; and for chunk 8 of wall_forward_s102's first rollout
(smoke_cam.py's chunk) what the camera entry's Linear adds to the embedding of a token, as an RMS, at the
strengths 1, 2 and 4. It is linear in the weights: the depth numbers of the chunk's own labels through the
Linear. The camera embedding's own RMS on this chunk is smoke_cam.json's embedding_rms, 0.419; the patch
entry adds to another embedding (the patch embedding's), so for it only the weights are read.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--runs", default="~/d1/runs")
    p.add_argument("--names", nargs="*", default=["cam1", "cam2", "cam3", "cam4", "pilot4", "wrong4"])
    p.add_argument("--recording", default="~/d1/recordings/wall_forward_s102")
    p.add_argument("--rollout", type=int, default=0)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--repo", default="~/Penelopeia")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    sys.path.insert(0, str(Path(a.repo).expanduser() / "train"))
    import dataset

    entries, _ = dataset.scan([str(Path(a.recording).expanduser())], "gauge", "_metric", 0.6)
    entry = [e for e in entries if e["rollout"] == a.rollout][0]
    ro = entry["recording"].load(entry, torch.device("cpu"), torch.float32, "gauge")
    cond = ro.cond[a.chunk]                                      # [4, F, H, W]: the chunk's own labels
    c, f, h, w = cond.shape
    tokens = cond.reshape(c, f, h // 2, 2, w // 2, 2).permute(0, 3, 5, 1, 2, 4).reshape(c * 4, f, h // 2, w // 2)
    out = dict(recording=entry["recording"].dir.name, rollout=a.rollout, chunk=a.chunk,
               channels_rms=[round(float(x.pow(2).mean().sqrt()), 5) for x in cond], weights={})
    for name in a.names:
        path = Path(a.runs).expanduser() / name / "adapter.npy"
        if not path.is_file():
            continue
        w = torch.from_numpy(np.load(path)).float()
        d = dict(shape=list(w.shape), norm=round(float(w.norm()), 4), rms=round(float(w.pow(2).mean().sqrt()), 5))
        if w.ndim == 2:                                          # the camera entry: [dim, 16]
            added = float(torch.einsum("ok,kfhw->ofhw", w, tokens).pow(2).mean().sqrt())
            d.update(added_rms=round(added, 5), added_rms_scaled={str(s): round(added * s, 5) for s in (2, 4)})
        out["weights"][name] = d
    Path(a.out).expanduser().write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
