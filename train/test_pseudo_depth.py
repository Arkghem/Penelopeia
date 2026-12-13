#!/usr/bin/env python3
"""The pseudo-label step on a recording made here, with an estimator that is a function of the frame (its
mean brightness, say): which frames are used, what is written, what is skipped. The real estimator needs
a GPU and a download; this needs neither.

    python3 -m unittest discover -s train -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import pseudo_depth
from test_dataset import F, LAT_H, LAT_W

W, H = LAT_W * 8, LAT_H * 8


def brightness(images) -> np.ndarray:
    """An 'estimator' whose inverse depth is the frame's brightness plus a ramp across the columns."""
    out = []
    for im in images:
        base = np.asarray(im).mean() / 255.0
        out.append(base + (np.arange(W) + 0.5)[None, :] / W * 0.5 + np.zeros((H, 1)))
    return np.stack(out).astype(np.float32)


def make_frames(root: Path, chunks):
    """JPEG frames whose brightness is the frame index. chunks: {chunk: [frame indices to write]}."""
    (root / "frames").mkdir(parents=True)
    for c, idxs in chunks.items():
        for idx in idxs:
            v = idx * 16
            Image.new("RGB", (W, H), (v, v, v)).save(root / "frames" / f"chunk_{c:06d}_f{idx:02d}.jpg")


class TestLabels(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "rec"
        self.root.mkdir()
        (self.root / "session.json").write_text(json.dumps(dict(width=W, height=H, chunk_size=4, prompt="p")))
        self.rows = [dict(chunk=0, rollout=0, frames=13), dict(chunk=1, rollout=0, frames=16),
                     dict(chunk=2, rollout=0, frames=16), dict(chunk=3, rollout=1, frames=13)]
        (self.root / "chunks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        make_frames(self.root, {0: range(13), 1: range(16), 2: range(5), 3: range(13)})   # chunk 2 is cut short

    def tearDown(self):
        self.tmp.cleanup()

    def test_latent_frames_are_the_ones_that_end_them(self):
        self.assertEqual([pseudo_depth.frame_of_latent(k) for k in range(4)], [0, 4, 8, 12])

    def test_one_file_per_complete_chunk_with_the_frames_that_were_asked_for(self):
        summary = pseudo_depth.label_recording(self.root, brightness)
        self.assertEqual(sorted(p.name for p in (self.root / "depth").iterdir()),
                         ["chunk_000000.npy", "chunk_000001.npy", "chunk_000003.npy"])    # 2 lacks frame 12
        self.assertEqual((summary["chunks_labelled"], summary["chunks_already_done"], summary["chunks_in_recording"]), (3, 0, 4))
        d = np.load(self.root / "depth" / "chunk_000001.npy")
        self.assertEqual((d.dtype, d.shape), (np.float32, (4, LAT_H, LAT_W)))
        for k in range(4):                               # frame 4k of chunk 1: brightness 16 * 4k / 255
            expected = 16 * 4 * k / 255.0 + (np.arange(LAT_W) + 0.5) / LAT_W * 0.5     # the ramp box-averages to this
            self.assertTrue(np.allclose(d[k], expected[None, :].repeat(LAT_H, 0), atol=2e-3), f"latent {k}")
        first = np.load(self.root / "depth" / "chunk_000000.npy")   # a rollout's first chunk: the same indices
        self.assertTrue(np.allclose(first[1], np.load(self.root / "depth" / "chunk_000003.npy")[1], atol=1e-6))

    def test_what_is_there_is_left_alone_unless_overwrite(self):
        pseudo_depth.label_recording(self.root, brightness)
        done = np.load(self.root / "depth" / "chunk_000001.npy").copy()
        (self.root / "depth" / "chunk_000001.npy").write_bytes(b"not a numpy file")
        self.assertEqual(pseudo_depth.label_recording(self.root, brightness)["chunks_already_done"], 3)
        with self.assertRaises(ValueError):
            np.load(self.root / "depth" / "chunk_000001.npy")
        summary = pseudo_depth.label_recording(self.root, brightness, overwrite=True)
        self.assertEqual((summary["chunks_labelled"], summary["chunks_already_done"]), (3, 0))
        self.assertTrue(np.array_equal(np.load(self.root / "depth" / "chunk_000001.npy"), done))

    def test_a_tag_writes_to_another_directory(self):
        pseudo_depth.label_recording(self.root, brightness, tag="_metric")
        self.assertFalse((self.root / "depth").exists())
        self.assertTrue((self.root / "depth_metric" / "chunk_000001.npy").is_file())


class FakeOutputs:
    def __init__(self, predicted_depth):
        self.predicted_depth = predicted_depth


class Inputs(dict):
    def to(self, device):
        return self


class FakeProcessor:
    def __call__(self, images, return_tensors):
        return Inputs(n=torch.tensor([len(images)]))


class FakeModel:
    """'Depth' 4 for the first frame, 8 for the second (what a metric model would predict)."""

    def __call__(self, n):
        return FakeOutputs(torch.full((int(n[0]), H, W), 4.0) if int(n[0]) == 1 else torch.tensor([4.0, 8.0])[:, None, None].expand(-1, H, W))


class SmallModel:
    """Answers at the processor's size (multiples of 14), as the real model does: 924x518 for 832x464."""

    def __call__(self, n):
        return FakeOutputs(torch.ones((int(n[0]), 518, 924)) * 4.0)


def estimator(units):
    e = pseudo_depth.DepthEstimator.__new__(pseudo_depth.DepthEstimator)
    e.device, e.processor, e.model, e.units, e.batch = torch.device("cpu"), FakeProcessor(), FakeModel(), units, 2
    return e


class TestUnits(unittest.TestCase):

    def test_disparity_is_kept_and_meters_are_inverted(self):
        images = [Image.new("RGB", (W, H)), Image.new("RGB", (W, H))]
        d = estimator("disparity")(images)
        self.assertEqual(d.shape, (2, H, W))
        self.assertTrue(np.allclose(d[0], 4.0) and np.allclose(d[1], 8.0))
        q = estimator("meters")(images)
        self.assertTrue(np.allclose(q[0], 0.25) and np.allclose(q[1], 0.125))

    def test_batches(self):
        images = [Image.new("RGB", (W, H))] * 4
        self.assertEqual(estimator("disparity")(images).shape, (4, H, W))

    def test_the_answer_is_resampled_to_the_frame_before_it_is_box_averaged(self):
        e = estimator("disparity")
        e.model = SmallModel()
        d = e([Image.new("RGB", (W, H)), Image.new("RGB", (W, H))])
        self.assertEqual(d.shape, (2, H, W))                    # 924x518 is not a multiple of 8: 832x464 it is
        self.assertTrue(np.allclose(d, 4.0))


if __name__ == "__main__":
    unittest.main()
