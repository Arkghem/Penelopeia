#!/usr/bin/env python3
"""The recorder's taps on a stand-in model that makes the pipeline's five forwards per chunk: four
denoising steps and the cache write at t = 0 (bridge/record_chunks.py, X0Tap). The real model cannot
run on this machine, and the first run on the pod failed on a typo in this class, so the class is
driven here the way the pipeline drives it. CPU only:

    python3 -m unittest discover -s train -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bridge"))
import record_chunks  # noqa: E402

F, H, W = 4, 4, 6
SCHED = dict(t=[torch.tensor([t]) for t in (1000, 937, 833, 625)], t_zero=torch.tensor([0]),
             sigma_x0=torch.tensor([1.0, 0.9375, 0.8333, 0.625]).double().reshape(4, 1, 1, 1, 1))
FS = H * W // 4


class StandIn:
    """v-prediction of a fixed field, whatever the input: x0 = x - sigma * v is then known."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x, t, **kwargs):
        self.calls += 1
        return [torch.full_like(x[0], 0.25)]


def chunk_forwards(tap, model, chunk_id, y=None, sched=SCHED, last_is_cache_write=True):
    """What generate() does for one chunk: four denoising forwards on x_t, then x0 at t = 0."""
    y = torch.randn(20, F, H, W) if y is None else y
    kwargs = dict(current_start=chunk_id * 4 * FS, y=[y], kv_cache=[], crossattn_cache=[])
    xs = []
    for i in range(4):
        x = torch.randn(16, F, H, W)
        xs.append(x)
        tap([x], sched["t"][i], **kwargs)                       # the pipeline passes x as a list per sample
    x0 = (xs[-1].double() - sched["sigma_x0"][-1] * 0.25).to(torch.float32)   # .to(noise_pred.dtype)
    if last_is_cache_write:
        tap([x0], sched["t_zero"], **kwargs)
    return xs, y, x0


class TestX0Tap(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make(self):
        model = StandIn()
        tap = record_chunks.X0Tap(model, self.dir / "anchor")
        tap.set_schedule(SCHED)
        return model, tap

    def test_every_chunk_puts_its_x0_on_the_queue(self):
        _, tap = self.make()
        for c in range(3):
            _, _, x0 = chunk_forwards(tap, None, c)
            got = tap.queue.get_nowait()
            self.assertEqual(got.dtype, torch.float16)
            self.assertTrue(torch.equal(got, x0.to(torch.float16)))     # x_t - sigma * v, as the pipeline computes it
        self.assertTrue(tap.queue.empty())
        self.assertIsNone(tap.error)

    def test_the_anchor_is_chunk_zeros_y_once_per_rollout(self):
        _, tap = self.make()
        y0 = torch.randn(20, F, H, W)
        for c in range(3):
            chunk_forwards(tap, None, c, y=y0 if c == 0 else torch.zeros(20, F, H, W))
        for c in range(3):                                       # the next rollout starts at chunk 3
            chunk_forwards(tap, None, c, y=y0)
        while not tap.queue.empty():
            tap.queue.get()
        self.assertEqual(tap.rollouts, 1)
        for r in (0, 1):
            saved = np.load(self.dir / "anchor" / f"rollout_{r:04d}.npy")
            self.assertEqual(saved.shape, (20, F, H, W))
            self.assertEqual(saved.dtype, np.float16)
            self.assertTrue(np.allclose(saved, y0.to(torch.float16).numpy()))

    def test_the_y_of_every_chunk_is_written_once_per_rollout(self):
        _, tap = self.make()
        ys = []
        for c in range(3):
            y = torch.randn(20, F, H, W)
            ys.append(y)
            chunk_forwards(tap, None, c, y=y)
        self.assertEqual(sorted(p.name for p in (self.dir / "anchor").iterdir()), ["rollout_0000.npy"])
        for c in range(3):                                       # the next rollout, three chunks
            y = torch.randn(20, F, H, W)
            ys.append(y)
            chunk_forwards(tap, None, c, y=y)
        names = sorted(p.name for p in (self.dir / "anchor").iterdir())
        self.assertEqual(names, ["rollout_0000.npy", "rollout_0001.npy", "y_rollout_0000.npy"])
        full = np.load(self.dir / "anchor" / "y_rollout_0000.npy")
        self.assertEqual(full.shape, (20, 3 * F, H, W))
        self.assertTrue(np.array_equal(full[:, F:2 * F], ys[1].half().numpy()))     # float16, as saved
        tap.flush()                                              # the recording ends: the last rollout
        self.assertEqual(np.load(self.dir / "anchor" / "y_rollout_0001.npy").shape, (20, 3 * F, H, W))
        tap.flush()                                              # nothing new: no rewrite, no error
        self.assertTrue(np.array_equal(np.load(self.dir / "anchor" / "y_rollout_0001.npy")[:, :F], ys[3].half().numpy()))

    def test_a_schedule_that_is_not_the_engines_sets_the_error(self):
        _, tap = self.make()
        other = {**SCHED, "t": [torch.tensor([t]) for t in (1000, 900, 800, 700)]}
        chunk_forwards(tap, None, 0, sched=other)               # the tap was told SCHED
        self.assertIn("fourth forward", tap.error)
        self.assertTrue(tap.queue.empty())                      # nothing mislabelled was queued

    def test_a_cache_write_at_another_timestep_sets_the_error(self):
        _, tap = self.make()
        bad = dict(SCHED, t_zero=torch.tensor([1]))
        chunk_forwards(tap, None, 0, sched=bad)
        self.assertIn("fifth forward", tap.error)

    def test_without_a_schedule_nothing_is_recorded_and_the_error_says_so(self):
        model = StandIn()
        tap = record_chunks.X0Tap(model, self.dir / "anchor")   # set_schedule never called
        chunk_forwards(tap, model, 0)
        self.assertIn("no schedule", tap.error)
        self.assertTrue(tap.queue.empty())

    def test_attributes_are_looked_up_on_the_model(self):
        model = StandIn()
        model.config = "the model's config"
        tap = record_chunks.X0Tap(model, self.dir / "anchor")
        self.assertEqual(tap.config, "the model's config")


if __name__ == "__main__":
    unittest.main()
