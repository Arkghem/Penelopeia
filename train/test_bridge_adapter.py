#!/usr/bin/env python3
"""The bridge's --depth-adapter (bridge/bridge.py: attach_depth_adapter, and the hook that reads the
source at every chunk) on a small model that stands in for the engine's, wrapped by torch.compile as the
fast preset wraps the DiT. Needs torch and numpy, no engine:

    python3 -m unittest discover -s train -p "test_bridge_adapter.py" -v
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from depth_adapter import DEPTH_CHANNELS, DepthAdapter, OuterDepthAdapter

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "protocol") not in sys.path:
    sys.path.insert(0, str(_ROOT / "protocol"))
_spec = importlib.util.spec_from_file_location("bridge_main", _ROOT / "bridge" / "bridge.py")
bridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bridge)

F, LAT_H, LAT_W = 4, 4, 6


class StandIn(nn.Module):
    """What DepthAdapter needs of the DiT: a patch_embedding convolution over 36 channels, y among the
    keywords."""

    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv3d(36, 8, kernel_size=(1, 2, 2))

    def forward(self, x, t, y=None, **kwargs):
        return torch.tanh(self.patch_embedding(torch.cat([x[0], y[0]], 0)[None]))


def recording(root: Path, a=0.9, chunks=3) -> Path:
    """A recording directory as far as ScriptDepth reads it: labels 0.5, 1.0, 1.5 ... and a gauge."""
    (root / "depth_metric").mkdir(parents=True, exist_ok=True)
    for c in range(chunks):
        np.save(root / "depth_metric" / f"chunk_{c:06d}.npy", np.full((F, LAT_H, LAT_W), 0.5 * (c + 1), np.float32))
    (root / "gauge_flow_metric.json").write_text(json.dumps(dict(rollouts={"0": dict(a=a)})))
    return root


def arguments(tmp: Path, **override):
    args = SimpleNamespace(depth_adapter=str(tmp / "adapter.npz"), depth_script=str(recording(tmp / "rec")),
                           depth_scale=None, depth_tag="_metric", alpha=1.0, no_empty_cache=True)
    for key, value in override.items():
        setattr(args, key, value)
    return args


def saved_adapter(tmp: Path) -> DepthAdapter:
    """A stand-in with random depth weights, saved where the bridge's argument points."""
    saved = DepthAdapter(StandIn().eval().requires_grad_(False))
    with torch.no_grad():
        saved.depth_weight.normal_(0, 0.05)
    saved.save(tmp / "adapter.npz")
    return saved


class TestAttach(unittest.TestCase):

    def test_around_the_compiled_model_with_the_script_as_the_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            saved = saved_adapter(tmp)
            pipe = SimpleNamespace(model=torch.compile(StandIn().eval().requires_grad_(False), backend="eager"))

            adapter = bridge.attach_depth_adapter(pipe, arguments(tmp, alpha=2.0))

            self.assertIs(pipe.model, adapter)
            self.assertIsInstance(adapter, OuterDepthAdapter)
            self.assertEqual(adapter.scale, 2.0)
            self.assertEqual(adapter.depth_source.a, 0.9)
            self.assertEqual(tuple(adapter.depth.shape), (DEPTH_CHANNELS, F, LAT_H, LAT_W))     # no information yet
            self.assertEqual(float(adapter.depth.abs().sum()), 0.0)
            self.assertTrue(torch.equal(adapter.depth_weight.detach().cpu(), saved.depth_weight.detach().cpu()))
            x = [torch.randn(16, F, LAT_H, LAT_W, generator=torch.Generator().manual_seed(1))]
            y = [torch.randn(20, F, LAT_H, LAT_W, generator=torch.Generator().manual_seed(2))]
            with torch.no_grad():
                plain = adapter.base                                      # called without depth channels: the base model
                base = plain(x, torch.tensor([500]), y=y)
                self.assertTrue(torch.allclose(adapter(x, torch.tensor([500]), y=y), base, atol=1e-6))
                adapter.set_depth(torch.full((F, LAT_H, LAT_W), 0.25))
                self.assertFalse(torch.allclose(adapter(x, torch.tensor([500]), y=y), base, atol=1e-3))

    def test_a_plain_model_gets_the_plain_adapter_and_a_missing_script_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            saved_adapter(tmp)
            pipe = SimpleNamespace(model=StandIn().eval().requires_grad_(False))
            with self.assertRaises(SystemExit):
                bridge.attach_depth_adapter(pipe, arguments(tmp, depth_script=None))      # no source: refused
            self.assertIsInstance(bridge.attach_depth_adapter(pipe, arguments(tmp)), DepthAdapter)

    def test_the_hook_sets_the_condition_of_every_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            saved_adapter(tmp)
            pipe = SimpleNamespace(model=torch.compile(StandIn().eval().requires_grad_(False), backend="eager"))
            args = arguments(tmp)
            bridge.attach_depth_adapter(pipe, args)
            pipe.chunk_gate = lambda chunk_id: True
            pipe.pose_provider = lambda chunk_id, n_latents: np.eye(4, dtype=np.float32)[None].repeat(n_latents, 0)
            src = SimpleNamespace(pipe=pipe, warm_chunks=1)
            server = SimpleNamespace(take_pose_control=lambda n: None, note_ack=lambda *a, **k: None)
            bridge.install_hooks(args, server, src, SimpleNamespace(consumed=[]), torch)
            pipe.pose_provider(1, 4)
            self.assertTrue(torch.allclose(pipe.model.depth[0], torch.full((F, LAT_H, LAT_W), 0.9 * 1.0)))
            pipe.pose_provider(3, 4)                                    # the script has three chunks: it wraps
            self.assertTrue(torch.allclose(pipe.model.depth[0], torch.full((F, LAT_H, LAT_W), 0.9 * 0.5)))


if __name__ == "__main__":
    unittest.main()
