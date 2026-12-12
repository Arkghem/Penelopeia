#!/usr/bin/env python3
"""Recordings as rollouts for the trainer: the real ones (protocol/PROTOCOL.md appendix A with the D1
extras that bridge/record_chunks.py saves) and synthetic ones for tests and --tiny.

A recording is complete for training when it has, for every chunk it keeps: the x0 latents and the four
relative poses (record_chunks.py), the inverse depth of its frames (train/pseudo_depth.py) and, per
rollout, the anchor and a calibration (train/depth_units.py: one affine per rollout that puts the
estimator's inverse depth into the model's length unit u). `depth` says what is required:

    gauge  depth and calibration: q = a * d + b in 1/u      (training)
    raw   depth without calibration, q = d                  (a smoke test of the loop)
    none  no depth at all: every condition is NO_INFORMATION

The synthetic rollouts have the same fields and the engine's shapes, with random contents: they exercise
the loop, they do not teach anything.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from depth_adapter import sequence_condition
from engine_lite import intrinsics, plucker
from trainer import Rollout


class Recording:
    def __init__(self, directory):
        self.dir = Path(directory).expanduser()
        self.session = json.loads((self.dir / "session.json").read_text())
        self.chunks = [json.loads(line) for line in (self.dir / "chunks.jsonl").read_text().splitlines() if line]
        self.poses = {}
        if (self.dir / "poses.jsonl").is_file():
            for line in (self.dir / "poses.jsonl").read_text().splitlines():
                if line:
                    row = json.loads(line)
                    if row["poses"]:               # None when the chunk closed before the engine consumed a control
                        self.poses[row["chunk"]] = np.asarray(row["poses"], dtype=np.float32).reshape(-1, 4, 4)
        gauge = self.dir / "gauge.json"
        self.gauge = json.loads(gauge.read_text())["rollouts"] if gauge.is_file() else {}
        self.width, self.height = self.session["width"], self.session["height"]
        self.lat_w, self.lat_h = self.width // 8, self.height // 8
        self.chunk = self.session.get("chunk_size", 4)
        self.prompt = self.session["prompt"]

    def _latents(self, chunk):
        return self.dir / "latents" / f"chunk_{chunk:06d}.npy"

    def _depth(self, chunk):
        return self.dir / "depth" / f"chunk_{chunk:06d}.npy"

    def _anchor(self, rollout):
        return self.dir / "anchor" / f"rollout_{rollout:04d}.npy"

    def rollout_chunks(self, rollout, depth):
        """The chunks of one rollout from its first, while each one has what `depth` asks for. The first
        chunk of a rollout has 4 * (chunk_size - 1) + 1 frames, the others 4 * chunk_size. The run stops
        at the first chunk that is not complete (the recording stopped inside it) or lacks a file: every
        later chunk's place in the rollout depends on the ones before, so a dropped chunk in the middle
        costs the rest of the rollout."""
        out = []
        for i, row in enumerate(r for r in self.chunks if r["rollout"] == rollout):
            c = row["chunk"]
            if row["frames"] != (4 * (self.chunk - 1) + 1 if i == 0 else 4 * self.chunk):
                break
            if c not in self.poses or not self._latents(c).is_file():
                break
            if depth != "none" and not self._depth(c).is_file():
                break
            out.append(c)
        return out

    def rollouts(self, depth="gauge"):
        """[{recording, rollout, chunks, calibrated}] for every rollout with at least two usable chunks."""
        if depth not in ("gauge", "raw", "none"):
            raise ValueError(f"depth must be gauge, raw or none, not {depth!r}")
        out = []
        for rollout in sorted({r["rollout"] for r in self.chunks}):
            chunks = self.rollout_chunks(rollout, depth)
            calibrated = str(rollout) in self.gauge
            if len(chunks) < 2 or not self._anchor(rollout).is_file():
                continue
            if depth == "gauge" and not calibrated:
                continue
            out.append(dict(recording=self, rollout=rollout, chunks=chunks, calibrated=calibrated))
        return out

    def ks(self, device):
        """[N, 4] fx fy cx cy in pixels of the generated frame, transformed the way the pipeline does."""
        return intrinsics(np.load(self.dir / "intrinsics.npy"), self.height, self.width).to(device)

    def load(self, entry, device, dtype=torch.float32, depth="gauge") -> Rollout:
        chunks, n = entry["chunks"], len(entry["chunks"])
        load = lambda path: torch.from_numpy(np.load(path))
        x0 = torch.stack([load(self._latents(c)) for c in chunks]).to(device=device, dtype=dtype)
        y0 = load(self._anchor(entry["rollout"])).to(device=device, dtype=dtype)
        ks = self.ks(device)
        cam = torch.stack([plucker(torch.from_numpy(self.poses[c]).to(device), ks, self.height, self.width,
                                   self.lat_h, self.lat_w)[0][0] for c in chunks]).to(dtype)
        if depth == "none":
            cond = torch.zeros(n, 4, self.chunk, self.lat_h, self.lat_w, dtype=dtype, device=device)
        else:
            d = torch.stack([load(self._depth(c)) for c in chunks]).to(device)
            q = d if depth == "raw" else self.gauge[str(entry["rollout"])]["a"] * d + self.gauge[str(entry["rollout"])]["b"]
            cond = torch.stack([sequence_condition(q[i]) for i in range(n)]).to(dtype)
        return Rollout(x0, y0, cam, cond, name=f"{self.dir.name}/r{entry['rollout']}")


def scan(paths, depth="gauge"):
    """Every usable rollout under the recordings at `paths`, each tagged with its prompt."""
    out = []
    for p in paths:
        rec = Recording(p)
        out += [dict(entry, prompt=rec.prompt) for entry in rec.rollouts(depth)]
    return out


def synthetic(n_rollouts=4, n_chunks=12, lat_h=4, lat_w=6, chunk=4, seed=0, device="cpu"):
    """Random rollouts with the engine's layout, for tests and --tiny."""
    g = torch.Generator().manual_seed(seed)
    rel = torch.eye(4).repeat(chunk, 1, 1)
    rel[1:, 2, 3] = 0.5
    ks = torch.tensor([[30.0, 30.0, 24.0, 16.0]]).repeat(chunk, 1)
    cam = plucker(rel, ks, lat_h * 8, lat_w * 8, lat_h, lat_w)[0][0]              # [384, chunk, H, W]
    out = []
    for r in range(n_rollouts):
        x0 = torch.randn(n_chunks, 16, chunk, lat_h, lat_w, generator=g)
        y0 = torch.randn(20, chunk, lat_h, lat_w, generator=g)
        q = torch.rand(n_chunks, chunk, lat_h, lat_w, generator=g) * 0.6
        out.append(Rollout(x0, y0, cam[None].expand(n_chunks, *cam.shape).clone(),
                           torch.stack([sequence_condition(q[i]) for i in range(n_chunks)]),
                           name=f"synthetic-{seed}-{r}"))
    return [r for r in out]
