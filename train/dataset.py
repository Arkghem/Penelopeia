#!/usr/bin/env python3
"""Recordings as rollouts for the trainer: the real ones (protocol/PROTOCOL.md appendix A with the D1
extras that bridge/record_chunks.py saves) and synthetic ones for tests and --tiny.

A recording is complete for training when it has, for every chunk it keeps: the x0 latents, the four
relative poses, and per rollout the y of every chunk (record_chunks.py), the inverse depth of its frames
(train/pseudo_depth.py) and a calibration (train/flow_units.py: one affine per rollout that puts the
estimator's inverse depth into the model's length unit u, with the G0 score of that rollout). A
`depth_tag` picks the label set and its gauge: depth/ with gauge_flow.json, or depth_metric/ with
gauge_flow_metric.json. `depth` says what is required:

    gauge   depth and calibration: q = a * d + b in 1/u    (training)
    raw     depth without calibration, q = d               (a smoke test of the loop)
    random  no depth either: a condition drawn per chunk, like --tiny (the gradient path on the real model)
    none    no depth at all: every condition is NO_INFORMATION (whose gradient is zero by construction)

The synthetic rollouts have the same fields and the engine's shapes, with random contents: they exercise
the loop, they do not teach anything.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from depth_adapter import sequence_condition
from engine_lite import intrinsics, plucker
from trainer import Rollout


DEPTHS = ("gauge", "raw", "random", "none")


class Recording:
    def __init__(self, directory, depth_tag=""):
        """depth_tag: which label set and gauge to use, "depth<tag>/" and "gauge_flow<tag>.json" (the metric
        estimator's are pseudo_depth.py --tag _metric)."""
        self.depth_tag, self.gate_score = depth_tag, None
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
        gauge = self.dir / f"gauge_flow{depth_tag}.json"
        self.gauge = json.loads(gauge.read_text())["rollouts"] if gauge.is_file() else {}
        self.width, self.height = self.session["width"], self.session["height"]
        self.lat_w, self.lat_h = self.width // 8, self.height // 8
        self.chunk = self.session.get("chunk_size", 4)
        self.prompt = self.session["prompt"]

    def _latents(self, chunk):
        return self.dir / "latents" / f"chunk_{chunk:06d}.npy"

    def _depth(self, chunk):
        return self.dir / f"depth{self.depth_tag}" / f"chunk_{chunk:06d}.npy"

    def _anchor(self, rollout):
        return self.dir / "anchor" / f"rollout_{rollout:04d}.npy"

    def y_file(self, rollout):
        """anchor/y_rollout_NNNN.npy: the y of every chunk of the rollout, float16 [20, latents, lat_h, lat_w].
        The pipeline concatenates the mask with the VAE's encoding of the start image followed by black
        frames and slices it per chunk: after the first chunk that is not zero."""
        return self.dir / "anchor" / f"y_rollout_{rollout:04d}.npy"

    def y(self, rollout, chunks):
        """[len(chunks), 20, chunk, lat_h, lat_w]: the y of each chunk of `chunks` (consecutive from the
        rollout's first), in order."""
        full = np.load(self.y_file(rollout))
        n = len(chunks)
        if full.ndim != 4 or full.shape[0] != 20 or full.shape[1] < self.chunk * n:
            raise ValueError(f"{self.y_file(rollout)} has shape {full.shape}; need [20, >= {self.chunk * n}, ...]")
        return torch.from_numpy(full[:, :self.chunk * n].reshape(20, n, self.chunk, *full.shape[2:])).permute(1, 0, 2, 3, 4)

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
            if depth in ("gauge", "raw") and not self._depth(c).is_file():
                break
            out.append(c)
        return out

    def rollouts(self, depth="gauge"):
        """[{recording, rollout, chunks, calibrated}] for every rollout with at least two usable chunks."""
        if depth not in DEPTHS:
            raise ValueError(f"depth must be one of {DEPTHS}, not {depth!r}")
        out = []
        for rollout in sorted({r["rollout"] for r in self.chunks}):
            chunks = self.rollout_chunks(rollout, depth)
            g = self.gauge.get(str(rollout), {})
            calibrated = "a" in g and (self.gate_score is None or g.get("score", float("inf")) <= self.gate_score)
            if len(chunks) < 2:
                continue
            if not self.y_file(rollout).is_file():
                raise FileNotFoundError(
                    f"{self.y_file(rollout)}: a recording without the y of every chunk (made before 2026-12-12 "
                    "with --save-latents) cannot be trained on; record it again")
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
        y = self.y(entry["rollout"], chunks).to(device=device, dtype=dtype)
        ks = self.ks(device)
        cam = torch.stack([plucker(torch.from_numpy(self.poses[c]).to(device), ks, self.height, self.width,
                                   self.lat_h, self.lat_w)[0][0] for c in chunks]).to(dtype)
        if depth == "none":
            cond = torch.zeros(n, 4, self.chunk, self.lat_h, self.lat_w, dtype=dtype, device=device)
        elif depth == "random":                    # the same draw every time, for the same chunk
            q = torch.stack([torch.rand(self.chunk, self.lat_h, self.lat_w,
                                        generator=torch.Generator().manual_seed(c)) * 0.6 for c in chunks])
            cond = torch.stack([sequence_condition(q[i]) for i in range(n)]).to(device=device, dtype=dtype)
        else:
            d = torch.stack([load(self._depth(c)) for c in chunks]).to(device)
            q = d if depth == "raw" else self.gauge[str(entry["rollout"])]["a"] * d + self.gauge[str(entry["rollout"])]["b"]
            cond = torch.stack([sequence_condition(q[i]) for i in range(n)]).to(dtype)
        return Rollout(x0, y, cam, cond, name=f"{self.dir.name}/r{entry['rollout']}")


def recording_paths(patterns):
    """The recordings under these globs, sorted: directories that have a session.json. A glob that
    matches other things (a results file next to the recordings) is not an error."""
    import glob
    return sorted({Path(p) for pattern in patterns for p in glob.glob(os.path.expanduser(pattern))
                   if (Path(p) / "session.json").is_file()})


def scan(patterns, depth="gauge", tag="", gate_score=None):
    """Every usable rollout under the recordings matched by `patterns`, each tagged with its prompt.
    The paths must share one latent grid: one trainer is built for all of them. With depth "gauge" a
    rollout counts when its gauge has an affine, and its G0 score is at most `gate_score` if given."""
    out, sizes = [], set()
    for path in recording_paths(patterns):
        rec = Recording(path, depth_tag=tag)
        rec.gate_score = gate_score
        sizes.add((rec.lat_h, rec.lat_w))
        out += [dict(entry, prompt=rec.prompt) for entry in rec.rollouts(depth)]
    if len(sizes) > 1:
        raise ValueError(f"the recordings do not share one frame size: {sorted(sizes)}")
    return out, (sizes.pop() if sizes else (0, 0))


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
        y = torch.randn(n_chunks, 20, chunk, lat_h, lat_w, generator=g)
        q = torch.rand(n_chunks, chunk, lat_h, lat_w, generator=g) * 0.6
        out.append(Rollout(x0, y, cam[None].expand(n_chunks, *cam.shape).clone(),
                           torch.stack([sequence_condition(q[i]) for i in range(n_chunks)]),
                           name=f"synthetic-{seed}-{r}"))
    return [r for r in out]
