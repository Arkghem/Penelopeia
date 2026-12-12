#!/usr/bin/env python3
"""The adapter's condition from a recording's labels (train/depth_source.py): the scale, the wrapping,
what it refuses. CPU only:

    python3 -m unittest discover -s train -p "test_depth_source.py" -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import depth_source as ds
from depth_adapter import DepthAdapter
from engine_lite import tiny_model


class TestScriptDepth(unittest.TestCase):

    def recording(self, root, rollouts=(0.9, 1.1, 0.7), chunks=3, tag="_metric"):
        root = Path(root)
        (root / f"depth{tag}").mkdir(parents=True)
        for c in range(chunks):
            np.save(root / f"depth{tag}" / f"chunk_{c:06d}.npy", np.full((4, 2, 3), 0.5 * (c + 1), np.float32))
        gauge = dict(rollouts={str(i): dict(a=a, score=0.3) for i, a in enumerate(rollouts)})
        gauge["rollouts"]["9"] = dict(ok=False, error="refused")
        (root / f"gauge_flow{tag}.json").write_text(json.dumps(gauge))
        return root

    def test_the_scale_is_the_median_of_the_calibrated_rollouts_and_q_is_a_times_d(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = ds.ScriptDepth(self.recording(tmp))
            self.assertEqual(src.a, 0.9)                              # of 0.7, 0.9, 1.1
            self.assertEqual(len(src), 3)
            q = src(1)
            np.testing.assert_allclose(q, 0.9 * 1.0)                   # the labels are 0.5, 1.0, 1.5
            self.assertEqual((q.shape, q.dtype), ((4, 2, 3), np.float32))
            self.assertAlmostEqual(float(src.a), src.a)

    def test_a_given_scale_wins_and_the_script_wraps_with_the_rollout(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = ds.ScriptDepth(self.recording(tmp), scale=2.0)
            np.testing.assert_allclose(src(3), 2.0 * 0.5)              # chunk 3 is the script's chunk 0 again
            np.testing.assert_allclose(src(2), 2.0 * 1.5)

    def test_refuses_what_it_cannot_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self.recording(tmp)
            Path(rec / "gauge_flow_metric.json").unlink()
            with self.assertRaises(FileNotFoundError):
                ds.ScriptDepth(rec)                               # no gauge and no scale
            with self.assertRaises(FileNotFoundError):
                ds.ScriptDepth(rec, scale=1.0, tag="_nope")        # no labels under that tag


class TestSetCondition(unittest.TestCase):

    def test_the_source_goes_on_the_adapter_and_no_source_leaves_it(self):
        m = tiny_model().eval().requires_grad_(False)
        adapter = DepthAdapter(m)
        self.assertIsNone(adapter.depth)
        ds.set_condition(adapter, None, 0)
        self.assertIsNone(adapter.depth)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "depth").mkdir()
            np.save(Path(tmp) / "depth" / "chunk_000000.npy", np.full((4, 4, 6), 0.25, np.float32))
            (Path(tmp) / "gauge_flow.json").write_text(json.dumps(dict(rollouts={"0": dict(a=2.0)})))
            ds.set_condition(adapter, ds.ScriptDepth(tmp, tag=""), 0)
        self.assertEqual(tuple(adapter.depth.shape), (4, 4, 4, 6))     # [channels, F, H, W]
        self.assertTrue(torch.allclose(adapter.depth[0], torch.full((4, 4, 6), 0.5)))   # q = 2.0 * 0.25


if __name__ == "__main__":
    unittest.main()
