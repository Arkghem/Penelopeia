#!/usr/bin/env python3
"""Small-model tests for the depth adapter: everything the design promises, checked on a random-init DiT of
about 100k parameters on the CPU (engine_lite.TINY). Nothing here needs a GPU or the real checkpoint:

    python3 -m unittest discover -s train -v
"""
from __future__ import annotations

import json
import random
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", message="CUDA is not available")   # the engine's autocast('cuda') on a CPU

from depth_adapter import (CAMERA_CONTROL_DIM, DEPTH_CHANNELS, Q_MAX, CamDepthAdapter, DepthAdapter, OuterDepthAdapter,
                           SplitPatchEmbedding, attach, cam_condition, depth_channels, sequence_condition,
                           to_latent_grid, zero_region)
from engine_lite import dit_forward, init_text, make_caches, plucker, tiny_model

LAT_H, LAT_W, F = 4, 6, 4          # latents per chunk; the grid is small so a forward takes milliseconds
IMG_H, IMG_W = LAT_H * 8, LAT_W * 8


class Rig:
    """One tiny model and three chunks of inputs, plus caches filled chunk by chunk the way the engine does."""

    def __init__(self, seed=0):
        self.m = tiny_model().eval().requires_grad_(False)
        g = torch.Generator().manual_seed(seed + 100)
        self.frame_seqlen = LAT_H * LAT_W // 4
        self.kv_size = self.frame_seqlen * self.m.local_attn_size
        self.context = torch.randn(self.m.text_len, self.m.text_dim, generator=g)
        rel = torch.eye(4).repeat(F, 1, 1)
        rel[1:, 2, 3] = 0.5                                   # the camera walks forward at half speed
        Ks = torch.tensor([[30.0, 30.0, 24.0, 16.0]]).repeat(F, 1)
        self.cond = {"c2ws_plucker_emb": plucker(rel, Ks, IMG_H, IMG_W, LAT_H, LAT_W)}
        self.x = [torch.randn(16, F, LAT_H, LAT_W, generator=g) for _ in range(3)]   # "clean" latents
        self.y = [torch.randn(20, F, LAT_H, LAT_W, generator=g) for _ in range(3)]
        self.t = torch.tensor([500])
        self.t_zero = torch.tensor([0])

    def caches(self):
        kv, cross = make_caches(self.m, self.kv_size)
        init_text(self.m, self.context, cross)
        return kv, cross

    def fill(self, model, kv, cross, upto):
        """Write the clean latents of chunks 0..upto-1 into the cache with the engine's t=0 forward, no grad."""
        with torch.no_grad():
            for c in range(upto):
                self.run(model, c, kv, cross, t=self.t_zero)

    def run(self, model, c, kv, cross, t=None):
        return dit_forward(model, self.x[c], self.t if t is None else t, self.context, self.y[c], self.cond, kv,
                           cross, c * F * self.frame_seqlen, self.kv_size)

    def base_output(self, c=1, upto=1):
        kv, cross = self.caches()
        self.fill(self.m, kv, cross, upto)
        with torch.no_grad():
            return self.run(self.m, c, kv, cross)


def random_depth_weights(adapter, seed=3):
    with torch.no_grad():
        adapter.depth_weight.copy_(
            torch.randn(adapter.depth_weight.shape, generator=torch.Generator().manual_seed(seed)) * 0.5)
    return adapter


def some_depth(seed=5):
    """Inverse depth at the latent grid for one chunk: sky in the top rows, ground below."""
    q = torch.rand(F, LAT_H, LAT_W, generator=torch.Generator().manual_seed(seed)) * 0.6
    q[:, :2] = 0.0
    return q


def conditioned(adapter, rg, q, c=1, upto=1, scale=1.0):
    """Chunk c predicted with chunks 0..upto-1 in its cache. The context chunks are written with no depth
    condition, the predicted chunk with q."""
    adapter.scale = scale
    kv, cross = rg.caches()
    adapter.set_condition(NO_INFORMATION)
    rg.fill(adapter, kv, cross, upto)
    adapter.set_depth(q)
    return rg.run(adapter, c, kv, cross)


NO_INFORMATION = torch.zeros(DEPTH_CHANNELS, F, LAT_H, LAT_W)   # all four channels zero: "nothing is known here"


class TestAdapter(unittest.TestCase):

    def setUp(self):
        self.rg = Rig()

    def test_starts_at_the_base_model(self):
        rg = self.rg
        adapter = DepthAdapter(rg.m)
        self.assertEqual(tuple(adapter.depth_weight.shape), (rg.m.dim, DEPTH_CHANNELS, 1, 2, 2))
        self.assertIsNone(adapter.base.patch_embedding.depth_conv.bias)
        self.assertEqual(adapter.depth_weight.count_nonzero().item(), 0)
        self.assertTrue(torch.equal(conditioned(adapter, rg, some_depth()), rg.base_output()))

    def test_the_depth_weights_are_float32_on_the_base_device_whatever_the_base_dtype(self):
        """On the GPU the base is bf16: the depth weights must be made on that device (autocast does not
        cast a CPU weight, and the first real-model run failed on that) and stay float32, so that the
        optimiser's small updates are not rounded away in bf16."""
        m = tiny_model().eval().requires_grad_(False).to(torch.float64)
        adapter = DepthAdapter(m)
        self.assertEqual(adapter.depth_weight.device, m.patch_embedding.base_conv.weight.device)
        self.assertEqual(adapter.depth_weight.dtype, torch.float32)
        self.assertEqual(m.patch_embedding.base_conv.weight.dtype, torch.float64)   # the base is left alone
        self.assertTrue(adapter.depth_weight.requires_grad)
        self.assertFalse(m.patch_embedding.base_conv.weight.requires_grad)

    def test_no_information_is_the_base_model_whatever_the_weights(self):
        rg = self.rg
        adapter = random_depth_weights(DepthAdapter(rg.m))
        adapter.set_condition(NO_INFORMATION)
        kv, cross = rg.caches()
        rg.fill(adapter, kv, cross, 1)
        expected = rg.base_output()
        self.assertEqual((rg.run(adapter, 1, kv, cross) - expected).abs().max().item(), 0.0)
        adapter.clear()                       # no condition set at all: the call goes straight through
        kv, cross = rg.caches()
        rg.fill(adapter, kv, cross, 1)
        self.assertTrue(torch.equal(rg.run(adapter, 1, kv, cross), expected))

    def test_zero_inverse_depth_is_not_no_information(self):
        """q = 0 everywhere says "everything is sky, infinitely far": the sky channel is 1. That is a
        statement, and with trained-looking weights it moves the output; a place the client's map has never
        reached must be sent as NO_INFORMATION instead."""
        rg = self.rg
        base = rg.base_output()
        adapter = random_depth_weights(DepthAdapter(rg.m))
        all_sky = sequence_condition(torch.zeros(F, LAT_H, LAT_W))
        self.assertTrue(torch.equal(all_sky[1], torch.ones(F, LAT_H, LAT_W)))
        self.assertFalse(torch.equal(conditioned(adapter, rg, torch.zeros(F, LAT_H, LAT_W)), base))

    def test_scale_zero_is_the_base_model(self):
        rg = self.rg
        base = rg.base_output()
        adapter = random_depth_weights(DepthAdapter(rg.m))
        self.assertTrue(torch.equal(conditioned(adapter, rg, some_depth(), scale=0.0), base))
        one = conditioned(adapter, rg, some_depth(), scale=1.0)
        two = conditioned(adapter, rg, some_depth(), scale=2.0)
        self.assertFalse(torch.equal(one, base))
        self.assertFalse(torch.equal(two, one))      # the network's response to the term is not linear in it

    def test_gradient_lands_on_the_depth_weights_only(self):
        rg = self.rg
        adapter = random_depth_weights(DepthAdapter(rg.m))
        out = conditioned(adapter, rg, some_depth(), c=2, upto=2)    # a cache that already rolled once
        out.square().mean().backward()
        grad = adapter.depth_weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(bool(torch.isfinite(grad).all()))
        self.assertGreater(grad.abs().sum().item(), 0.0)
        self.assertEqual(sum(p.grad is not None for p in adapter.parameters()), 1)
        self.assertEqual([p is adapter.depth_weight for p in adapter.trainable_parameters()], [True])

    def test_split_convolution_equals_one_widened_convolution(self):
        rg = self.rg
        adapter = random_depth_weights(DepthAdapter(rg.m))
        out = conditioned(adapter, rg, some_depth())
        weight, bias = adapter.widened_weights()
        self.assertEqual(tuple(weight.shape), (rg.m.dim, 36 + DEPTH_CHANNELS, 1, 2, 2))
        wide = nn.Conv3d(weight.shape[1], weight.shape[0], kernel_size=(1, 2, 2), stride=(1, 2, 2))
        with torch.no_grad():
            wide.weight.copy_(weight)
            wide.bias.copy_(bias)
        base = adapter.restore()
        base.patch_embedding = wide
        depth = sequence_condition(some_depth())
        kv, cross = rg.caches()
        with torch.no_grad():                 # the widened convolution takes 40 channels for every chunk
            dit_forward(base, rg.x[0], rg.t_zero, rg.context, torch.cat([rg.y[0], NO_INFORMATION], dim=0),
                        rg.cond, kv, cross, 0, rg.kv_size)
            expected = dit_forward(base, rg.x[1], rg.t, rg.context, torch.cat([rg.y[1], depth], dim=0), rg.cond,
                                   kv, cross, F * rg.frame_seqlen, rg.kv_size)
        self.assertTrue(torch.allclose(out, expected, rtol=1e-4, atol=1e-6))

    def test_save_and_load_round_trip(self):
        rg = self.rg
        adapter = random_depth_weights(DepthAdapter(rg.m))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "adapter.npz"
            adapter.save(path, source="unit test")
            with np.load(path) as data:
                self.assertEqual(set(data.files), {"weight", "meta"})
                self.assertEqual(data["weight"].dtype, np.float32)
                self.assertEqual(data["weight"].size, rg.m.dim * DEPTH_CHANNELS * 4)
                meta = json.loads(str(data["meta"]))
            self.assertEqual((meta["channels"], meta["q_max"]), (DEPTH_CHANNELS, Q_MAX))
            self.assertIn("CC BY-NC-SA", meta["licence"])
            other = DepthAdapter(Rig().m)    # same seed, so the same base weights; a fresh adapter is zero
            self.assertEqual(other.depth_weight.count_nonzero().item(), 0)
            self.assertEqual(other.load(path)["source"], "unit test")
            self.assertTrue(torch.equal(other.depth_weight, adapter.depth_weight))
            with self.assertRaises(ValueError):
                DepthAdapter(Rig().m, channels=2).load(path)

    def test_everything_else_is_looked_up_on_the_engine_model(self):
        rg = self.rg
        adapter = DepthAdapter(rg.m)
        self.assertEqual(adapter.num_layers, rg.m.num_layers)
        self.assertIs(adapter.init_crossattn_cache.__self__, rg.m)
        kv, cross = rg.caches()
        adapter.init_crossattn_cache([rg.context], cross)
        self.assertEqual(int(cross[0]["is_init"]), 1)
        self.assertIs(adapter.restore(), rg.m)
        self.assertIsInstance(rg.m.patch_embedding, nn.Conv3d)
        with self.assertRaises(AttributeError):
            adapter.no_such_attribute

    def test_y_is_accepted_by_keyword_and_as_the_fifth_argument(self):
        rg = self.rg
        adapter = random_depth_weights(DepthAdapter(rg.m)).set_depth(some_depth())

        def call(y_positional):
            kv, cross = rg.caches()
            rg.fill(adapter, kv, cross, 1)
            fs = rg.frame_seqlen
            rest = dict(dit_cond_dict=rg.cond, kv_cache=kv, crossattn_cache=cross, current_start=F * fs,
                        max_attention_size=rg.kv_size, frame_seqlen=fs, cross_attn_first_call=False, cam_cache=None)
            if y_positional:
                return adapter([rg.x[1]], rg.t, [rg.context], F * fs, [rg.y[1]], **rest)[0]
            return adapter(x=[rg.x[1]], t=rg.t, context=[rg.context], seq_len=F * fs, y=[rg.y[1]], **rest)[0]

        by_keyword = call(False)
        self.assertTrue(torch.equal(call(True), by_keyword))
        self.assertFalse(torch.equal(by_keyword, rg.base_output()))

    def test_learns_a_target_it_can_represent(self):
        """The base model with patch_embedding's bias moved. The condition is constant, so the depth weights
        only have to become that bias; it is the smallest end-to-end check of the training path: fill the
        cache, forward, backward through the in-place cache writes, Adam step."""
        rg = Rig(seed=1)
        with torch.no_grad():
            before = rg.base_output()
            bias = rg.m.patch_embedding.bias
            delta = torch.randn(bias.shape, generator=torch.Generator().manual_seed(7)) * 0.5
            bias.add_(delta)
            target = rg.base_output()
            bias.sub_(delta)
        adapter = DepthAdapter(rg.m)
        cond = torch.zeros(DEPTH_CHANNELS, F, LAT_H, LAT_W)
        cond[0] = 1.0
        adapter.set_condition(cond)
        opt = torch.optim.Adam(adapter.trainable_parameters(), lr=5e-2)
        losses = []
        for _ in range(300):
            kv, cross = rg.caches()
            rg.fill(adapter, kv, cross, 1)
            loss = (rg.run(adapter, 1, kv, cross) - target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        initial = (before - target).square().mean().item()
        self.assertLess(losses[-1], 0.01 * initial, f"loss {losses[0]:.4g} -> {losses[-1]:.4g}, "
                                                    f"distance before training {initial:.4g}")
        self.assertTrue(all(p.grad is None for n, p in adapter.named_parameters()
                            if n != "base.patch_embedding.depth_conv.weight"))


class TestDepthFunctions(unittest.TestCase):

    def test_latent_grid_is_the_box_average(self):
        tile = torch.arange(64.0).remainder(9.0).reshape(8, 8)
        q = tile.repeat(58, 104)                                        # the same 8x8 pattern in every cell
        grid = to_latent_grid(q)
        self.assertEqual(tuple(grid.shape), (58, 104))
        self.assertTrue(torch.allclose(grid, torch.full((58, 104), tile.mean().item()), atol=1e-5))
        ramp = torch.arange(16.0).reshape(4, 4) / 15.0
        self.assertTrue(torch.allclose(to_latent_grid(ramp, factor=4), torch.full((1, 1), 0.5)))
        with self.assertRaises(ValueError):
            to_latent_grid(torch.zeros(463, 832))

    def test_channels_from_inverse_depth(self):
        q = torch.zeros(2, 4)
        q[:, 2:] = 0.5                        # a vertical step: far (sky) on the left, near on the right
        ch = depth_channels(q)
        self.assertEqual(tuple(ch.shape), (4, 2, 4))
        self.assertTrue(torch.equal(ch[0], q))
        self.assertTrue(torch.equal(ch[1, 0], torch.tensor([1.0, 1.0, 0.0, 0.0])))
        self.assertTrue(torch.equal(ch[2, 0], torch.tensor([0.0, 0.5, 0.0, 0.0])))    # |dq/du|, edge replicated
        self.assertTrue(torch.equal(ch[3], torch.zeros(2, 4)))                        # |dq/dv|: nothing varies
        self.assertTrue(torch.equal(depth_channels(torch.full((2, 2), Q_MAX + 1.0))[0], torch.full((2, 2), Q_MAX)))
        self.assertTrue(torch.equal(depth_channels(torch.full((2, 2), -1.0))[0], torch.zeros(2, 2)))

    def test_sequence_condition_is_laid_out_like_y(self):
        cond = sequence_condition(torch.rand(F, LAT_H, LAT_W))
        self.assertEqual(tuple(cond.shape), (DEPTH_CHANNELS, F, LAT_H, LAT_W))
        self.assertEqual(tuple(depth_channels(torch.rand(2, LAT_H, LAT_W)).shape), (2, 4, LAT_H, LAT_W))

    def test_zero_region_zeroes_one_region_on_every_frame_and_nothing_else(self):
        cond = sequence_condition(torch.rand(F, LAT_H, LAT_W) + 0.1)     # nothing is zero going in
        before = cond.clone()
        out = zero_region(cond, random.Random(4))
        self.assertTrue(torch.equal(cond, before))                       # the input is not modified
        changed = (out != cond).any(dim=0).any(dim=0)                     # [H, W]: the same cells on every frame
        self.assertTrue(bool(changed.any()))
        self.assertLess(changed.sum().item(), LAT_H * LAT_W)
        self.assertTrue(bool((out == 0).all(dim=0).all(dim=0)[changed].all()))
        self.assertTrue(torch.equal(out[..., ~changed], cond[..., ~changed]))
        sizes = {(zero_region(cond, random.Random(s)) != cond).any(dim=0).any(dim=0).sum().item() for s in range(30)}
        self.assertGreater(len(sizes), 3)                                 # sectors and rectangles of many sizes

    def test_refuses_what_it_cannot_wrap(self):
        m = tiny_model()
        adapter = DepthAdapter(m)
        with self.assertRaises(TypeError):
            DepthAdapter(m)                    # already carrying an adapter
        with self.assertRaises(ValueError):
            adapter.set_condition(torch.zeros(DEPTH_CHANNELS + 1, F, LAT_H, LAT_W))
        with self.assertRaises(TypeError):
            OuterDepthAdapter(m)               # not wrapped by torch.compile

    def test_around_a_compiled_model(self):
        """What the bridge finds with the fast preset: pipe.model is torch.compile's wrapper."""
        rg = Rig(seed=5)
        top = torch.compile(rg.m, backend="eager")           # the wrapper, without a compiler
        outer = OuterDepthAdapter(top)

        def answer(model):
            kv, cross = rg.caches()
            with torch.no_grad():
                return rg.run(model, 0, kv, cross)

        self.assertIs(outer.base, rg.m)                      # everything else is looked up as on DepthAdapter
        outer.set_depth(torch.zeros(F, LAT_H, LAT_W))        # zero inverse depth, zero weights: the base model
        self.assertTrue(torch.equal(answer(outer), answer(rg.m)))
        with torch.no_grad():
            outer.depth_weight.normal_(0, 0.05)
        outer.set_depth(some_depth())
        self.assertFalse(torch.equal(answer(outer), answer(rg.m)))
        outer.scale = 0.0
        self.assertTrue(torch.equal(answer(outer), answer(rg.m)))

class TestCamAdapter(unittest.TestCase):
    """The same condition through the camera pathway (entry="cam"). The promises are DepthAdapter's; the new
    ones are that the condition travels beside the camera numbers in the order the DiT reads them, reaches
    every block's camera FiLM, and leaves y alone."""

    def setUp(self):
        self.rg = Rig()
        self.cam = self.rg.cond["c2ws_plucker_emb"][0]           # [1, 384, F, H, W]

    def predicted(self, adapter, rg, cond, c=1, upto=None, scale=1.0):
        """Chunk c predicted with chunks 0..upto-1 in its cache, written with no information; cond is the
        condition of the predicted chunk [4, F, H, W] (an adapter a step is taken on has its own Rig)."""
        adapter.scale = scale
        kv, cross = rg.caches()
        adapter.set_condition(NO_INFORMATION)
        rg.fill(adapter, kv, cross, c if upto is None else upto)
        adapter.set_condition(cond)
        return rg.run(adapter, c, kv, cross)

    def test_starts_at_the_base_model(self):
        rg = self.rg
        adapter = CamDepthAdapter(rg.m)
        self.assertEqual(tuple(adapter.depth_weight.shape), (rg.m.dim, DEPTH_CHANNELS * 4))
        self.assertEqual(adapter.depth_weight.count_nonzero().item(), 0)
        self.assertIsNone(adapter.base.patch_embedding_wancamctrl.depth_linear.bias)
        self.assertIsInstance(rg.m.patch_embedding, nn.Conv3d)   # the patch entry's place is not touched
        self.assertTrue(torch.equal(conditioned(adapter, rg, some_depth()), rg.base_output()))

    def test_the_weights_are_float32_on_the_base_device_whatever_the_base_dtype(self):
        m = tiny_model().eval().requires_grad_(False).to(torch.float64)
        adapter = CamDepthAdapter(m)
        frozen = m.patch_embedding_wancamctrl.base_linear.weight
        self.assertEqual((adapter.depth_weight.device, adapter.depth_weight.dtype), (frozen.device, torch.float32))
        self.assertTrue(adapter.depth_weight.requires_grad)
        self.assertEqual((frozen.dtype, frozen.requires_grad), (torch.float64, False))
        self.assertEqual(adapter.trainable_parameters(), [adapter.depth_weight])

    def test_the_numbers_sit_beside_the_camera_s_in_the_order_the_dit_reads_them(self):
        """Every number of the condition holds its own (channel, place). The DiT's own rearrange
        (transformer.py, forward) makes a token's vector: its 1536 camera numbers, then for each depth
        channel in turn its four cells, rows then columns."""
        from einops import rearrange
        cond = torch.arange(DEPTH_CHANNELS).view(-1, 1, 1, 1).float() * 100 \
            + torch.arange(F * LAT_H * LAT_W).reshape(1, F, LAT_H, LAT_W).float()      # 100 c + place: all distinct
        tokens = rearrange(cam_condition(self.cam, cond), "1 c (f c1) (h c2) (w c3) -> 1 (f h w) (c c1 c2 c3)",
                           c1=1, c2=2, c3=2)[0]
        n = CAMERA_CONTROL_DIM * 64 * 4
        self.assertEqual(tuple(tokens.shape), (F * LAT_H * LAT_W // 4, n + 16))
        self.assertTrue(torch.equal(tokens[:, :n], rearrange(self.cam, "1 c (f c1) (h c2) (w c3) -> 1 (f h w) (c c1 c2 c3)",
                                                             c1=1, c2=2, c3=2)[0]))             # the camera as it was
        for f in range(F):
            for h in range(LAT_H // 2):
                for w in range(LAT_W // 2):
                    want = [float(cond[c, f, 2 * h + r, 2 * w + k])
                            for c in range(DEPTH_CHANNELS) for r in range(2) for k in range(2)]
                    self.assertEqual(tokens[f * (LAT_H // 2) * (LAT_W // 2) + h * (LAT_W // 2) + w, n:].tolist(), want)

    def test_no_information_is_the_base_model_whatever_the_weights(self):
        rg = self.rg
        expected = rg.base_output()
        adapter = random_depth_weights(CamDepthAdapter(rg.m))
        self.assertTrue(torch.equal(self.predicted(adapter, rg, NO_INFORMATION), expected))
        adapter.clear()                       # no condition set at all: the camera tensor goes straight through
        kv, cross = rg.caches()
        rg.fill(adapter, kv, cross, 1)
        self.assertTrue(torch.equal(rg.run(adapter, 1, kv, cross), expected))
        all_sky = sequence_condition(torch.zeros(F, LAT_H, LAT_W))
        self.assertTrue(torch.equal(all_sky[1], torch.ones(F, LAT_H, LAT_W)))     # as in the patch entry:
        self.assertFalse(torch.equal(self.predicted(adapter, rg, all_sky), expected))   # q = 0 is a statement

    def test_scale_zero_is_the_base_model(self):
        rg = self.rg
        base = rg.base_output()
        adapter = random_depth_weights(CamDepthAdapter(rg.m))
        depth = sequence_condition(some_depth())
        self.assertTrue(torch.equal(self.predicted(adapter, rg, depth, scale=0.0), base))
        one = self.predicted(adapter, rg, depth, scale=1.0)
        self.assertFalse(torch.equal(one, base))
        self.assertFalse(torch.equal(self.predicted(adapter, rg, depth, scale=2.0), one))
        with self.assertRaises(ValueError):                 # a condition not laid out on the camera's grid
            self.predicted(adapter, rg, torch.zeros(DEPTH_CHANNELS, F + 1, LAT_W))

    def test_the_condition_reaches_every_block_and_leaves_y_alone(self):
        """Hooks on the frozen model, on three runs from the same base weights: what patch_embedding is
        given, and what every block's cam_scale_layer and cam_shift_layer answer (the context chunk and
        the predicted chunk, so twice each)."""

        def record(q, trained):
            rg = Rig()
            adapter = random_depth_weights(CamDepthAdapter(rg.m)) if trained else CamDepthAdapter(rg.m)
            seen = dict(y=[], cam=[])
            handles = [rg.m.patch_embedding.register_forward_pre_hook(lambda m, a: seen["y"].append(a[0].detach().clone()))]
            for block in rg.m.blocks:
                for name in ("cam_scale_layer", "cam_shift_layer"):
                    handles.append(getattr(block, name).register_forward_hook(lambda m, i, o: seen["cam"].append(o.detach().clone())))
            try:
                self.predicted(adapter, rg, q)
            finally:
                for h in handles:
                    h.remove()
            return seen

        depth = sequence_condition(some_depth())
        blind, zero, trained = record(NO_INFORMATION, False), record(depth, False), record(depth, True)
        self.assertEqual((len(blind["y"]), len(blind["cam"])), (2, 4 * Rig().m.num_layers))
        self.assertEqual(tuple(blind["y"][1].shape), (1, 16 + 20, F, LAT_H, LAT_W))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(zero["cam"], blind["cam"])))      # zero weights: the base, bit for bit
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(trained["y"], blind["y"])))       # y is not where it goes
        half = len(blind["cam"]) // 2                     # the context chunk's answers, then the predicted chunk's
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(trained["cam"][:half], blind["cam"][:half])))
        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(trained["cam"][half:], blind["cam"][half:])))

    def test_gradient_lands_on_the_depth_weights_only(self):
        rg = self.rg
        adapter = random_depth_weights(CamDepthAdapter(rg.m))
        out = conditioned(adapter, rg, some_depth(), c=2, upto=2)    # a cache that already rolled once
        out.square().mean().backward()
        grad = adapter.depth_weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(bool(torch.isfinite(grad).all()))
        self.assertGreater(grad.abs().sum().item(), 0.0)
        self.assertEqual(sum(p.grad is not None for p in adapter.parameters()), 1)

    def test_split_linear_equals_one_widened_linear(self):
        rg = self.rg
        adapter = random_depth_weights(CamDepthAdapter(rg.m))
        out = conditioned(adapter, rg, some_depth())
        weight, bias = adapter.widened_weights()
        self.assertEqual(tuple(weight.shape), (rg.m.dim, 1536 + 16))
        wide = nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            wide.weight.copy_(weight)
            wide.bias.copy_(bias)
        base = adapter.restore()
        base.patch_embedding_wancamctrl = wide
        with torch.no_grad():                 # the widened Linear takes the 16 numbers for every chunk
            kv, cross = rg.caches()
            dit_forward(base, rg.x[0], rg.t_zero, rg.context, rg.y[0],
                        {"c2ws_plucker_emb": [cam_condition(self.cam, NO_INFORMATION)]}, kv, cross, 0, rg.kv_size)
            expected = dit_forward(base, rg.x[1], rg.t, rg.context, rg.y[1],
                                   {"c2ws_plucker_emb": [cam_condition(self.cam, sequence_condition(some_depth()))]},
                                   kv, cross, F * rg.frame_seqlen, rg.kv_size)
        self.assertTrue(torch.allclose(out, expected, rtol=1e-4, atol=1e-6))

    def test_save_and_load_round_trip_and_the_two_entries_do_not_mix(self):
        rg = self.rg
        adapter = random_depth_weights(CamDepthAdapter(rg.m))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            adapter.save(d / "cam.npz", source="unit test")
            with np.load(d / "cam.npz") as data:
                self.assertEqual(data["weight"].shape, (rg.m.dim, DEPTH_CHANNELS * 4))
                meta = json.loads(str(data["meta"]))
            self.assertEqual((meta["entry"], meta["base_inputs"]), ("cam", 1536))
            other = CamDepthAdapter(Rig().m)                  # the same seed: the same base weights
            self.assertEqual(other.load(d / "cam.npz")["source"], "unit test")
            self.assertTrue(torch.equal(other.depth_weight, adapter.depth_weight))
            random_depth_weights(DepthAdapter(Rig().m)).save(d / "patch.npz")
            with self.assertRaises(ValueError):                # the other entry's file, either way round
                CamDepthAdapter(Rig().m).load(d / "patch.npz")
            with self.assertRaises(ValueError):
                DepthAdapter(Rig().m).load(d / "cam.npz")
            np.save(d / "cam.npy", adapter.depth_weight.detach().numpy())
            np.save(d / "patch.npy", np.zeros(rg.m.dim * DEPTH_CHANNELS * 4).reshape(rg.m.dim, DEPTH_CHANNELS, 1, 2, 2))
            self.assertEqual([DepthAdapter.read_entry(d / f"{e}.{s}") for e, s in
                              (("cam", "npz"), ("patch", "npz"), ("cam", "npy"), ("patch", "npy"))],
                             ["cam", "patch", "cam", "patch"])

    def test_the_entry_is_installed_once_and_the_other_one_still_fits_beside_it(self):
        m = tiny_model()
        CamDepthAdapter(m)
        with self.assertRaises(TypeError):
            CamDepthAdapter(m)
        self.assertIsInstance(DepthAdapter(m).base.patch_embedding, SplitPatchEmbedding)
        with self.assertRaises(ValueError):
            attach(m, "nope")
        self.assertEqual([attach(tiny_model(), e).ENTRY for e in ("patch", "cam")], ["patch", "cam"])

    def test_learns_a_target_it_can_represent(self):
        """The base model with the camera Linear's bias moved. The condition is constant, so the depth
        weights only have to become that bias: the smallest end-to-end check of the training path, the
        gradient coming back through every block's camera MLP (the trainer runs them on every forward:
        cam_cache=None)."""
        rg = Rig(seed=1)
        with torch.no_grad():
            before = rg.base_output()
            bias = rg.m.patch_embedding_wancamctrl.bias
            delta = torch.randn(bias.shape, generator=torch.Generator().manual_seed(7)) * 0.5
            bias.add_(delta)
            target = rg.base_output()
            bias.sub_(delta)
        adapter = CamDepthAdapter(rg.m)
        cond = torch.zeros(DEPTH_CHANNELS, F, LAT_H, LAT_W)
        cond[0] = 1.0
        opt = torch.optim.Adam(adapter.trainable_parameters(), lr=5e-2)
        losses = []
        for _ in range(300):
            kv, cross = rg.caches()
            adapter.set_condition(NO_INFORMATION)
            rg.fill(adapter, kv, cross, 1)
            adapter.set_condition(cond)
            loss = (rg.run(adapter, 1, kv, cross) - target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        initial = (before - target).square().mean().item()
        self.assertLess(losses[-1], 0.01 * initial, f"loss {losses[0]:.4g} -> {losses[-1]:.4g}, "
                                                    f"distance before training {initial:.4g}")
        self.assertTrue(all(p.grad is None for n, p in adapter.named_parameters()
                            if n != "base.patch_embedding_wancamctrl.depth_linear.weight"))

    def test_around_a_compiled_model(self):
        rg = Rig(seed=5)
        top = torch.compile(rg.m, backend="eager")           # the wrapper, without a compiler
        outer = OuterDepthAdapter(top, entry="cam")

        def answer(model):
            kv, cross = rg.caches()
            with torch.no_grad():
                return rg.run(model, 0, kv, cross)

        self.assertIs(outer.base, rg.m)
        outer.set_depth(torch.zeros(F, LAT_H, LAT_W))        # zero weights: the base model
        self.assertTrue(torch.equal(answer(outer), answer(rg.m)))
        with torch.no_grad():
            outer.depth_weight.normal_(0, 0.05)
        outer.set_depth(some_depth())
        self.assertFalse(torch.equal(answer(outer), answer(rg.m)))
        outer.scale = 0.0
        self.assertTrue(torch.equal(answer(outer), answer(rg.m)))

    def test_the_whole_training_loop_on_the_tiny_model(self):
        import contextlib
        import io
        import train_adapter
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            out, dump = d / "run", d / "weight.npy"
            with contextlib.redirect_stdout(io.StringIO()):
                code = train_adapter.main(["--tiny", "--entry", "cam", "--out", str(out), "--steps", "8", "--log-every", "4",
                                           "--eval-every", "4", "--eval-samples", "6", "--save-every", "0", "--dump-weight", str(dump)])
            self.assertEqual(code, 0)
            w = np.load(dump)
            self.assertEqual(w.shape, (tiny_model().dim, DEPTH_CHANNELS * 4))
            self.assertTrue(bool(np.isfinite(w).all()) and float(np.abs(w).sum()) > 0.0)
            self.assertEqual(json.loads((out / "config.json").read_text())["args"]["entry"], "cam")
            with np.load(out / "adapter_final.npz") as data:
                self.assertEqual(json.loads(str(data["meta"]))["entry"], "cam")
            log = (out / "train_log_rank0.csv").read_text().splitlines()
            self.assertEqual([line.split(",")[0] for line in log[1:]], ["4", "8"])


if __name__ == "__main__":
    unittest.main()
