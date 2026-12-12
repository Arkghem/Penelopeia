#!/usr/bin/env python3
"""Where the adapter's condition comes from at play time, until the client has a map to send: a
recording's own labels, chunk by chunk (G4 of docs/深度条件训练方案.md). numpy and torch, no engine:

    python3 -m unittest discover -s train -p "test_depth_source.py" -v
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class ScriptDepth:
    """q = a * d of a recording's labels depth<tag>/chunk_NNNNNN.npy: [4, lat_h, lat_w] float32 in 1/u.
    a is the recording's gauge (the median over its rollouts that have one) unless given. A rollout
    starts again at the script's chunk 0; chunk ids beyond the script wrap around."""

    def __init__(self, recording, tag="_metric", scale=None):
        self.dir = Path(recording).expanduser()
        self.tag = tag
        gauge = self.dir / f"gauge_flow{tag}.json"
        a = [v["a"] for v in json.loads(gauge.read_text())["rollouts"].values() if "a" in v] if gauge.is_file() else []
        if scale is None and not a:
            raise FileNotFoundError(f"{gauge}: no calibrated rollout to take metres per u from (train/flow_units.py)")
        self.a = float(scale) if scale is not None else float(np.median(a))
        self.chunks = sorted((self.dir / f"depth{tag}").glob("chunk_*.npy"))
        if not self.chunks:
            raise FileNotFoundError(f"no labels in {self.dir / ('depth' + tag)}/ (train/pseudo_depth.py)")

    def __len__(self):
        return len(self.chunks)

    def __call__(self, chunk_id: int) -> np.ndarray:
        return (self.a * np.load(self.chunks[chunk_id % len(self.chunks)])).astype(np.float32)


def set_condition(model, source, chunk_id: int):
    """The condition of this chunk on the adapter: the source's labels, or nothing when there is no
    source (the adapter then keeps whatever it was given, zeros at the start)."""
    if source is not None:
        model.set_depth(torch.from_numpy(source(chunk_id)))
    return model
