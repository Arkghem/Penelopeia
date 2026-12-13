#!/usr/bin/env python3
"""The parts of the G2 evaluation that need no model (train/eval_adapter.py): the target depths, the
correlation, the frame's rounding, the summary. CPU only:

    python3 -m unittest discover -s train -p "test_eval_adapter.py" -v
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

import eval_adapter as ev


def own(q):
    """A chunk's own condition from its inverse depth [F, H, W]."""
    from depth_adapter import sequence_condition
    return sequence_condition(q)


def q_map(seed=0, f=4, h=8, w=12):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(f, h, w, generator=g) * 1.5


class TestTargets(unittest.TestCase):

    def test_the_wall_covers_the_lower_rows_and_the_middle_half_of_the_columns(self):
        q = q_map()
        wall = ev.perturbed(q, "wall")
        _, h, w = q.shape
        self.assertEqual(wall.shape, q.shape)
        self.assertTrue(torch.allclose(wall[:, int(0.3 * h):, w // 4:3 * w // 4], torch.tensor(0.5)))
        self.assertTrue(torch.equal(wall[:, :int(0.3 * h)], q[:, :int(0.3 * h)]))          # the rest is the picture's
        self.assertTrue(torch.equal(wall[:, :, :w // 4], q[:, :, :w // 4]))

    def test_the_floor_puts_the_lower_half_far_away_and_the_mirror_flips(self):
        q = q_map()
        floor = ev.perturbed(q, "floor")
        self.assertTrue(torch.allclose(floor[:, 4:], torch.tensor(0.05)))
        self.assertTrue(torch.equal(floor[:, :4], q[:, :4]))
        self.assertTrue(torch.equal(ev.perturbed(q, "mirror"), q.flip(-1)))
        with self.assertRaises(ValueError):
            ev.perturbed(q, "trench")

    def test_every_condition_comes_with_the_depth_it_asks_for(self):
        q = q_map()
        conds = ev.conditions(own(q))
        self.assertEqual(sorted(conds), sorted(n for n in ev.CONDITIONS if n != "layout"))    # no layout without
        self.assertEqual(float(conds["zero"][0].abs().sum()), 0.0)                         # NO_INFORMATION
        self.assertTrue(torch.equal(conds["zero"][1], q))                                 # ... judged against the picture
        self.assertTrue(torch.equal(conds["own"][0], own(q)))
        for kind in ev.PERTURBATIONS:
            if kind in conds:
                self.assertTrue(torch.allclose(conds[kind][0][0], ev.perturbed(q, kind).clamp(0, 4)))
                self.assertTrue(torch.equal(conds[kind][1], ev.perturbed(q, kind)))

    def test_the_layout_is_another_chunks_depth(self):
        q, other = q_map(), q_map(seed=1)
        conds = ev.conditions(own(q), other)
        self.assertEqual(sorted(conds), sorted(ev.CONDITIONS))
        self.assertTrue(torch.equal(conds["layout"][1], other))                            # the target is that depth
        self.assertTrue(torch.equal(conds["layout"][0], own(other)))                       # asked as a condition
        self.assertTrue(torch.equal(conds["own"][1], q))                                  # the rest is still this chunk's

    def test_the_depth_maps_are_pictures(self):
        m = ev.map_image(q_map()[0])                                                     # one frame's map
        self.assertEqual((m.shape, m.dtype), ((32, 48), np.dtype("uint8")))                # 8x12 four times
        self.assertEqual((int(m.min()), int(m.max())), (0, 255))
        self.assertTrue(ev.map_image(torch.ones(3, 5)).any() == False)                     # flat: black, not a NaN


class TestNumbers(unittest.TestCase):

    def test_correlation(self):
        a = torch.randn(6, 10, generator=torch.Generator().manual_seed(1))
        self.assertAlmostEqual(ev.corr(a, a), 1.0, places=6)
        self.assertAlmostEqual(ev.corr(a, -a), -1.0, places=6)
        self.assertAlmostEqual(ev.corr(a, 3 * a + 2), 1.0, places=6)                       # any affine of it
        self.assertEqual(ev.corr(a, torch.ones_like(a)), 0.0)                              # nothing to correlate with

    def test_frames_are_rounded_the_way_the_recorder_rounds(self):
        frame = torch.stack([torch.full((4, 6), -1.0), torch.zeros(4, 6), torch.full((4, 6), 1.0)])
        out = ev.to_uint8(frame)
        self.assertEqual((out.shape, out.dtype), ((4, 6, 3), np.dtype("uint8")))
        self.assertEqual([int(out[0, 0, k]) for k in range(3)], [0, 128, 255])
        self.assertEqual(ev.psnr(out, out), float("inf"))
        other = out.copy()
        other[0, 0, 0] = 25                                        # one level of 255 in one of 72 values
        self.assertAlmostEqual(ev.psnr(out, other), 10 * np.log10(255.0 ** 2 / (25.0 ** 2 / 72)), places=5)


class TestSummary(unittest.TestCase):

    def test_contexts_sort_with_full_among_them(self):
        """The pilot's evaluations were lost to this (2026-12-12): 0 and "full" in one set of rows."""
        rows = [dict(item="a/r0", chunk=1, context=c, rho=dict(zero=0.5, own=0.6, wall=0.1), follow=dict(wall=-0.4),
                     rho_zero_on=dict(wall=0.5), keep_rho=0.9, keep_psnr_db=30.0) for c in (0, "full", 1)]
        self.assertEqual(sorted(ev.summarize(rows), key=str), [0, 1, "full"])

    def test_base_follow_and_keep_per_context(self):
        rows = []
        for i, (zero, own, wall) in enumerate([(0.2, 0.5, 0.6), (0.4, 0.3, 0.1)]):
            rows.append(dict(item="a/r0", chunk=1 + i, context="0", rho=dict(zero=zero, own=own, wall=wall),
                             follow=dict(wall=wall - zero), rho_zero_on=dict(wall=zero),
                             keep_rho=0.95, keep_psnr_db=30.0))
        s = ev.summarize(rows)["0"]
        self.assertEqual(s["base"]["n"], 2)
        self.assertAlmostEqual(s["base"]["median"], 0.3)
        self.assertAlmostEqual(s["own"]["median"], 0.4)
        self.assertAlmostEqual(s["follow"]["wall"]["median"], 0.05)            # mean of +0.4 and -0.3
        self.assertAlmostEqual(s["base_on_target"]["wall"]["median"], 0.3)
        self.assertNotIn("floor", s["follow"])                           # not asked for
        self.assertAlmostEqual(s["keep_rho"]["median"], 0.95)
        self.assertAlmostEqual(s["keep_psnr_db"]["median"], 30.0)
        self.assertEqual(ev.summarize([]), {})


if __name__ == "__main__":
    unittest.main()
