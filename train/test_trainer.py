#!/usr/bin/env python3
"""The training step on the tiny model, against references that let the engine do the bookkeeping its
own way: chunks written in order on a fresh cache, the eviction inside the forward, no checkpointing.
What is left of the difference is the intended approximation (a truncated context), so the comparisons
are made where there is none. CPU only:

    python3 -m unittest discover -s train -v
"""
from __future__ import annotations

import unittest
import warnings

import torch

from depth_adapter import DEPTH_CHANNELS, DepthAdapter, sequence_condition
from engine_lite import dit_forward, plucker, tiny_model
from test_depth_adapter import random_depth_weights
from trainer import Rollout, Trainer

warnings.filterwarnings("ignore", message="CUDA is not available")

LAT_H, LAT_W, F, N = 4, 6, 4, 12
IMG_H, IMG_W = LAT_H * 8, LAT_W * 8
SCHED = dict(t=[torch.tensor([t]) for t in (999, 937, 833, 625)], t_zero=torch.tensor([0]),
             sigma_x0=torch.tensor([1.0, 0.9375, 0.8333, 0.625]).reshape(4, 1, 1, 1, 1),   # [i] gives [1, 1, 1, 1], as in the engine
             sigma_noise=torch.tensor([0.9375, 0.8333, 0.625]).reshape(3, 1, 1, 1, 1))


def noise(c):
    return torch.randn(16, F, LAT_H, LAT_W, generator=torch.Generator().manual_seed(100 + c))


def make_rollout(seed=0, n=N):
    g = torch.Generator().manual_seed(seed)
    rel = torch.eye(4).repeat(F, 1, 1)
    rel[1:, 2, 3] = 0.5
    Ks = torch.tensor([[30.0, 30.0, 24.0, 16.0]]).repeat(F, 1)
    cam = plucker(rel, Ks, IMG_H, IMG_W, LAT_H, LAT_W)[0][0]                    # [384, F, H, W]
    x0 = torch.randn(n, 16, F, LAT_H, LAT_W, generator=g)
    y = torch.randn(n, 20, F, LAT_H, LAT_W, generator=g)        # per chunk: after the first one it is not zero
    q = torch.rand(n, F, LAT_H, LAT_W, generator=g) * 0.6
    return Rollout(x0, y, cam[None].expand(n, *cam.shape).clone(),
                   torch.stack([sequence_condition(q[i]) for i in range(n)]), name=f"synthetic-{seed}")


def make_trainer(checkpoint=True, seed=3):
    m = tiny_model().eval().requires_grad_(False)
    adapter = random_depth_weights(DepthAdapter(m), seed=seed)
    ctx = torch.randn(m.text_len, m.text_dim, generator=torch.Generator().manual_seed(11))
    return Trainer(adapter, ctx, SCHED, LAT_H, LAT_W, checkpoint=checkpoint)


def chunk_j(tr, ro, j):
    """What chunk j brings: its own y, and no depth condition only for the first."""
    return ro.x0[j], ro.y[j], ro.plucker[j], tr.no_information if j == 0 else ro.cond[j]


def replay_from_the_start(tr, ro, upto):
    """Chunks 0..upto-1 written in order on a fresh cache, contiguously, the engine evicting by itself."""
    with torch.no_grad():
        tr._reset()
        for j in range(upto):
            tr._write(*chunk_j(tr, ro, j), j * tr.chunk, tr.chunk)


def raw_output(tr, ro, c, sigma_idx, eps, cond=None):
    """Chunk c denoised once on whatever the cache holds; the engine evicts by itself if it must."""
    sigma = SCHED["sigma_x0"][sigma_idx]
    tr.model.set_condition(ro.cond[c] if cond is None else cond)
    return dit_forward(tr.model, (1 - sigma) * ro.x0[c] + sigma * eps, tr.t[sigma_idx], tr.ctx, ro.y[c],
                       {"c2ws_plucker_emb": [ro.plucker[c:c + 1]]}, tr.kv, tr.cross, c * tr.chunk * tr.fs,
                       tr.window_tokens)


def query(tr, ro, c, sigma_idx, eps, cond=None):
    return (raw_output(tr, ro, c, sigma_idx, eps, cond).float() - (eps - ro.x0[c])).square().mean()


class TestCache(unittest.TestCase):

    def setUp(self):
        self.ro = make_rollout()
        self.tr = make_trainer()

    def test_layout_follows_the_model(self):
        tr = self.tr
        self.assertEqual(tr.full_context, 3)        # (18 latents of window - 6 of sink) / 4 per chunk
        self.assertEqual((tr.chunk_tokens, tr.sink_tokens, tr.window_tokens), (24, 36, 108))

    def test_the_sink_reaches_into_chunk_1_and_is_reused(self):
        ro, tr = self.ro, self.tr
        tr.fill(ro, c=7, context=3)
        self.assertIsNotNone(ro.sink)
        self.assertEqual(tuple(ro.sink[0][0].shape), (1, tr.sink_tokens, tr.model.num_heads, tr.model.dim // tr.model.num_heads))
        for c in tr.kv:                      # the window is full and room for the query chunk has been made
            self.assertEqual((c["global_end_int"], c["local_end_int"]), (7 * tr.chunk_tokens, tr.window_tokens - tr.chunk_tokens))
        first = tr.kv[0]["k"].clone()
        tr.fill(ro, c=9, context=3)                         # a later chunk of the same rollout
        self.assertTrue(torch.equal(tr.kv[0]["k"][:, :tr.sink_tokens], first[:, :tr.sink_tokens]))
        self.assertFalse(torch.equal(tr.kv[0]["k"][:, tr.sink_tokens:], first[:, tr.sink_tokens:]))

    def test_dropped_context_leaves_the_sink_alone_in_the_window(self):
        ro, tr = self.ro, self.tr
        tr.fill(ro, c=7, context=0)
        self.assertEqual(tr.kv[0]["local_end_int"], tr.sink_tokens)
        tr.fill(ro, c=7, context=2)
        self.assertEqual(tr.kv[0]["local_end_int"], tr.sink_tokens + 2 * tr.chunk_tokens)
        with self.assertRaises(ValueError):
            tr.fill(ro, c=7, context=4)

    def test_the_sink_does_not_depend_on_the_adapters_weights(self):
        ro = self.ro
        make_trainer(seed=3).fill(ro, c=7, context=3)
        sink_a = ro.sink
        ro.sink = None
        make_trainer(seed=9).fill(ro, c=7, context=3)
        for ka, kb in zip(sink_a[0], ro.sink[0]):
            self.assertTrue(torch.equal(ka, kb))

    def test_other_chunks_in_the_context_stand_where_the_chunks_before_c_would(self):
        """G3's latent map: the first visit's chunks as the context of a revisit. Written where the chunks
        before c stand, so the cache and the loss are those of a rollout in which they are those chunks."""
        ro, tr = self.ro, self.tr
        copy = Rollout(ro.x0.clone(), ro.y.clone(), ro.plucker.clone(), ro.cond.clone(), name="copy")
        for i, j in enumerate((2, 3, 4)):             # in the copy, chunks 6, 7 and 8 are chunks 2, 3 and 4
            copy.x0[6 + i], copy.y[6 + i], copy.plucker[6 + i], copy.cond[6 + i] = ro.x0[j], ro.y[j], ro.plucker[j], ro.cond[j]
        tr.fill(copy, c=9, context=3)
        keys = [c["k"].clone() for c in tr.kv]
        eps = noise(9)
        loss = tr.loss(copy, 9, 3, 1, eps=eps)
        tr.fill(ro, c=9, context=3, chunks=[2, 3, 4])
        for c, k in zip(tr.kv, keys):
            self.assertTrue(torch.equal(c["k"], k))
            self.assertEqual((c["global_end_int"], c["local_end_int"]), (9 * tr.chunk_tokens, tr.window_tokens - tr.chunk_tokens))
        self.assertTrue(torch.equal(tr.loss(ro, 9, 3, 1, eps=eps, chunks=[2, 3, 4]), loss))
        with self.assertRaises(ValueError):
            tr.fill(ro, c=9, context=3, chunks=[2, 3])
        with self.assertRaises(ValueError):
            tr.fill(ro, c=4, context=3, chunks=[2, 3, 4])      # they would stand in the sink

    def test_attenuating_the_context_scales_the_rolling_values_and_nothing_else(self):
        """Experiment 0: the context says less, where it was. Scale 1 is not calling it; another scales the
        rolling values and leaves the sink, the keys and the room made for the query chunk as they were."""
        ro, tr = self.ro, self.tr
        tr.fill(ro, c=7, context=3)
        before = [(c["k"].clone(), c["v"].clone()) for c in tr.kv]
        tr.attenuate(1.0)
        self.assertTrue(all(torch.equal(c["v"], v) for c, (_, v) in zip(tr.kv, before)))
        tr.attenuate(0.5)
        s, e = tr.sink_tokens, tr.kv[0]["local_end_int"]
        self.assertEqual(e, tr.window_tokens - tr.chunk_tokens)
        for c, (k, v) in zip(tr.kv, before):
            self.assertTrue(torch.equal(c["k"], k))
            self.assertTrue(torch.equal(c["v"][:, s:e], v[:, s:e] * 0.5))
            self.assertTrue(torch.equal(c["v"][:, :s], v[:, :s]))            # the sink
            self.assertTrue(torch.equal(c["v"][:, e:], v[:, e:]))            # the room for the query chunk
        self.assertTrue(all(c["local_end_int"] == e for c in tr.kv))
        tr.attenuate(0.0)
        for c, (k, v) in zip(tr.kv, before):
            self.assertEqual(float(c["v"][:, s:e].abs().sum()), 0.0)
            self.assertTrue(torch.equal(c["v"][:, :s], v[:, :s]))
            self.assertTrue(torch.equal(c["k"], k))

    def test_a_generated_chunk_committed_is_what_the_next_chunk_goes_on_from(self):
        """After denoising, the engine writes x0 at t=0 over the last step's keys and values (Trainer.commit)
        and the next chunk is generated from there (cache_ready): as if that chunk were the recorded one.
        G3's latent map holds for as long as the window keeps it, so the stream has to go on from the
        model's own chunks to see that."""
        ro, tr = self.ro, self.tr
        x_gen = torch.randn(16, F, LAT_H, LAT_W, generator=torch.Generator().manual_seed(5))
        zero = torch.zeros_like(ro.cond[7])
        tr.fill(ro, c=7, context=3)
        tr.commit(x_gen, ro, 7, zero)
        got = tr.generate(ro, 8, 3, generator=torch.Generator().manual_seed(77), cache_ready=True)
        copy = Rollout(ro.x0.clone(), ro.y.clone(), ro.plucker.clone(), ro.cond.clone())
        copy.x0[7], copy.cond[7] = x_gen, zero
        ref = tr.generate(copy, 8, 3, generator=torch.Generator().manual_seed(77))
        self.assertLess((got.float() - ref.float()).abs().max().item(), 1e-4)      # the same cache to float noise: the engine's eviction
        self.assertGreater((got.float() - tr.generate(copy, 8, 3, generator=torch.Generator().manual_seed(78)).float()).abs().max().item(), 1e-2)


class TestStep(unittest.TestCase):

    def setUp(self):
        self.ro = make_rollout()

    def test_where_the_context_is_whole_it_matches_the_engine_replaying_from_the_start(self):
        for c, context in [(1, 0), (1, 1), (2, 1), (3, 2), (4, 3)]:
            with self.subTest(c=c, context=context):
                tr = make_trainer()
                loss = tr.loss(self.ro, c, context, 0, eps=noise(c))
                ref = make_trainer(checkpoint=False)
                replay_from_the_start(ref, self.ro, c)
                expected = query(ref, self.ro, c, 0, noise(c))
                self.assertTrue(torch.allclose(loss, expected, rtol=1e-4, atol=1e-7),
                                f"{loss.item():.6g} vs {expected.item():.6g}")
                loss.backward()
                self.assertIsNotNone(tr.model.depth_weight.grad)

    def test_making_room_before_the_forward_is_what_the_engine_does_inside_it(self):
        c = 4                                # three chunks of context: the query does not fit until 4 latents go
        mine = make_trainer()
        loss = mine.loss(self.ro, c, 3, 0, eps=noise(c))
        self.assertEqual(mine.kv[0]["local_end_int"], mine.window_tokens)
        engine = make_trainer()
        engine._make_room = lambda n_tokens: None      # the forward finds a full window and evicts itself
        same = engine.loss(self.ro, c, 3, 0, eps=noise(c))
        self.assertTrue(torch.allclose(loss, same, rtol=1e-4, atol=1e-7), f"{loss.item():.6g} vs {same.item():.6g}")
        self.assertEqual(engine.kv[0]["local_end_int"], engine.window_tokens)

    def test_the_sink_snapshot_is_transparent(self):
        c = 7
        ro = self.ro
        snapshot = make_trainer()
        a = snapshot.loss(ro, c, 3, 0, eps=noise(c))
        direct = make_trainer()              # the same cache, filled by hand with no snapshot in between
        with torch.no_grad():
            direct._reset()
            direct._write(*chunk_j(direct, ro, 0), 0, 4)
            direct._write(ro.x0[1], ro.y[1], ro.plucker[1], direct.no_information, 4, 2)
            for cache in direct.kv:          # the next chunk is 4: the cache appends after what it holds
                cache["global_end_int"] = 4 * direct.chunk * direct.fs
            for j in (4, 5, 6):
                direct._write(*chunk_j(direct, ro, j), j * direct.chunk, direct.chunk)
            direct._make_room(direct.chunk_tokens)
        b = query(direct, ro, c, 0, noise(c))
        self.assertTrue(torch.allclose(a, b, rtol=1e-4, atol=1e-7), f"{a.item():.6g} vs {b.item():.6g}")

    def test_every_chunk_is_written_with_its_own_y_and_zero_in_place_of_it_shows(self):
        """The engine's y after the first chunk is the encoder's latents of black frames, not zero; the
        first run against the real checkpoint (check_cache.py) found zero there and an 11 per cent error."""
        ro = self.ro
        with_y = make_trainer().loss(ro, 3, 2, 0, eps=noise(3))
        zeroed = Rollout(ro.x0, torch.cat([ro.y[:1], torch.zeros_like(ro.y[1:])]), ro.plucker, ro.cond)
        without = make_trainer().loss(zeroed, 3, 2, 0, eps=noise(3))
        self.assertFalse(torch.isclose(with_y, without), f"{with_y.item():.6g} vs {without.item():.6g}")
        own = []                                 # and the y of the predicted chunk itself, not only the cache's
        for y3 in (ro.y[3], torch.zeros_like(ro.y[3])):
            ro.y = torch.cat([ro.y[:3], y3[None], ro.y[4:]])
            tr = make_trainer()
            with torch.no_grad():
                tr.fill(ro, 3, 2)
                own.append(raw_output(tr, ro, 3, 0, noise(3)))
        self.assertFalse(torch.equal(*own))

    def test_a_rollout_whose_y_does_not_lay_out_like_x0_is_refused(self):
        ro = self.ro
        with self.assertRaises(ValueError):
            Rollout(ro.x0, ro.y[0], ro.plucker, ro.cond)                # one chunk's y for every chunk
        with self.assertRaises(ValueError):
            Rollout(ro.x0, ro.y[:, :16], ro.plucker, ro.cond)           # 16 channels: that is a latent, not y

    def test_checkpointing_changes_neither_the_loss_nor_the_gradient_nor_the_cache(self):
        results = []
        for checkpoint in (False, True):
            tr = make_trainer(checkpoint=checkpoint)
            loss = tr.loss(self.ro, 7, 3, 0, eps=noise(7))
            grad, = torch.autograd.grad(loss, tr.model.depth_weight)
            results.append((loss, grad, tr.kv[0]["k"].clone(), tr.kv[1]["v"].clone()))
        (l0, g0, k0, v0), (l1, g1, k1, v1) = results
        self.assertTrue(torch.allclose(l0, l1, rtol=1e-4, atol=1e-7))
        self.assertTrue(torch.allclose(g0, g1, rtol=1e-3, atol=1e-7))
        self.assertTrue(torch.allclose(k0, k1, rtol=1e-4, atol=1e-6))     # the recomputation wrote in place
        self.assertTrue(torch.allclose(v0, v1, rtol=1e-4, atol=1e-6))

    def test_gradient_lands_on_the_depth_weights_only(self):
        tr = make_trainer()
        tr.loss(self.ro, 7, 3, 2, eps=noise(7)).backward()
        self.assertEqual(sum(p.grad is not None for p in tr.model.parameters()), 1)
        self.assertTrue(bool(torch.isfinite(tr.model.depth_weight.grad).all()))

    def test_steps_run_on_and_move_the_weights(self):
        tr = make_trainer()
        opt = torch.optim.Adam(tr.trainable_parameters(), lr=1e-2)
        before = tr.model.depth_weight.detach().clone()
        losses = []
        for step in range(12):                # both paths, every amount of context, all noise levels
            loss = tr.loss(self.ro, 1 + step % 9, step % 4, step % 4, eps=noise(step))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        self.assertTrue(all(0 <= l < 1e3 for l in losses), losses)
        self.assertFalse(torch.equal(before, tr.model.depth_weight))
        self.assertTrue(all(p.grad is None for n, p in tr.model.named_parameters()
                            if n != "base.patch_embedding.depth_conv.weight"))

    def test_the_condition_can_be_replaced_and_a_chunk_out_of_range_is_refused(self):
        tr = make_trainer()
        own = tr.loss(self.ro, 7, 0, 1, eps=noise(7))
        blind = tr.loss(self.ro, 7, 0, 1, eps=noise(7), cond=torch.zeros(DEPTH_CHANNELS, F, LAT_H, LAT_W))
        self.assertFalse(torch.equal(own, blind))
        with self.assertRaises(ValueError):
            tr.loss(self.ro, 0, 0, 1)
        with self.assertRaises(ValueError):
            tr.loss(self.ro, N, 0, 1)


class TestGenerate(unittest.TestCase):

    def test_is_the_engine_own_loop_from_a_fresh_cache(self):
        """generate against the loop written out here: chunks 0..c-1 written on a fresh cache, then the
        four steps with one generator's noise. c = 3 with 2 chunks of context is filled from the start,
        which is exact."""
        tr, ro, c = make_trainer(), make_rollout(), 3
        mine = tr.generate(ro, c, 2, generator=torch.Generator().manual_seed(7))
        with torch.no_grad():
            replay_from_the_start(tr, ro, c)
            tr.model.set_condition(ro.cond[c])
            g = torch.Generator().manual_seed(7)
            x = torch.randn(ro.x0[c].shape, generator=g)
            for k in range(4):
                out = dit_forward(tr.model, x, tr.t[k], tr.ctx, ro.y[c], {"c2ws_plucker_emb": [ro.plucker[c:c + 1]]},
                                  tr.kv, tr.cross, c * tr.chunk * tr.fs, tr.window_tokens)
                x0 = (x.double() - SCHED["sigma_x0"][k] * out.double()).to(out.dtype)
                if k < 3:
                    x = (1 - SCHED["sigma_noise"][k]) * x0 + SCHED["sigma_noise"][k] * torch.randn(x0.shape, generator=g)
        self.assertEqual(mine.shape, ro.x0[c].shape)
        self.assertTrue(torch.allclose(mine, x0, atol=1e-5), float((mine - x0).abs().max()))

    def test_the_same_noise_gives_the_same_picture_and_the_condition_changes_it(self):
        tr, ro = make_trainer(), make_rollout()
        mine = tr.generate(ro, 3, 2, generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(mine, tr.generate(ro, 3, 2, generator=torch.Generator().manual_seed(7))))
        other = tr.generate(ro, 3, 2, cond=tr.no_information, generator=torch.Generator().manual_seed(7))
        self.assertFalse(torch.equal(mine, other))
        with self.assertRaises(ValueError):
            tr.generate(ro, 0, 2)

    def test_a_quieter_context_is_another_picture_and_scale_one_is_not(self):
        """Experiment 0: context_scale 1 is generate; with the context's values halved the picture is another,
        and not that of no context: the keys are still there, so the sink gets less of the attention."""
        ro = make_rollout()
        tr = make_trainer()
        seed = lambda: torch.Generator().manual_seed(7)
        plain = tr.generate(ro, 7, 3, generator=seed())
        self.assertTrue(torch.equal(plain, tr.generate(ro, 7, 3, generator=seed(), context_scale=1.0)))
        half = tr.generate(ro, 7, 3, generator=seed(), context_scale=0.5)
        s = tr.sink_tokens
        e = tr.window_tokens - tr.chunk_tokens                # where the context ends once room is made for the chunk
        halved = [c["v"][:, s:e].clone() for c in tr.kv]
        tr.fill(ro, c=7, context=3)                       # the same cache, filled again and not made quieter
        for c, v in zip(tr.kv, halved):
            self.assertTrue(torch.equal(v * 2, c["v"][:, s:e]))
        silent = tr.generate(ro, 7, 3, generator=seed(), context_scale=0.0)
        for c in tr.kv:
            self.assertEqual(float(c["v"][:, s:e].abs().sum()), 0.0)
        none = tr.generate(ro, 7, 0, generator=seed())
        for other in (half, silent, none):
            self.assertFalse(torch.equal(plain, other))
        self.assertFalse(torch.equal(silent, none))
        self.assertTrue(torch.equal(tr.generate(ro, 7, 0, generator=seed(), context_scale=0.5), none))   # nothing to scale
        with self.assertRaises(ValueError):
            tr.generate(ro, 8, 3, generator=seed(), cache_ready=True, context_scale=0.5)


if __name__ == "__main__":
    unittest.main()
