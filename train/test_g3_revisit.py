#!/usr/bin/env python3
"""The parts of G3 that need no model (train/g3_revisit.py): the map as a condition, which chunks are the
revisit, the summary. CPU only:

    python3 -m unittest discover -s train -p "test_g3_revisit.py" -v
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

import g3_revisit as g3
from depth_adapter import sequence_condition


def turning_rollout(walk=32, turn=16, after=40):
    """Relative poses of the lookback route: a walk (identity poses), a standing turn of 180 degrees in
    `turn` latents, then nothing."""
    rel = [np.eye(4, dtype=np.float32) for _ in range(walk)]
    for k in range(turn):
        a = np.pi / turn                         # 180 degrees over the turn
        r = np.eye(4, dtype=np.float32)
        r[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        rel.append(r)
    return np.stack(rel + [np.eye(4, dtype=np.float32) for _ in range(after)])


class TestCondition(unittest.TestCase):

    def test_the_map_is_no_information_where_it_does_not_reach(self):
        views = torch.rand(4, 6, 8) * 0.6
        views[:, :3] = 0.0                                             # the upper half is out of the map's reach
        cond = g3.map_condition(views)
        self.assertEqual(tuple(cond.shape), (4, 4, 6, 8))
        self.assertEqual(float(cond[..., :3, :].abs().sum()), 0.0)     # all four channels, not "sky"
        self.assertTrue(torch.allclose(cond[..., 3:, :], sequence_condition(views)[..., 3:, :]))
        self.assertGreater(float(sequence_condition(views)[1, 0, 0, 0]), 0.99)       # zeros alone would say sky


class TestChunks(unittest.TestCase):

    def test_the_revisit_starts_at_the_first_whole_chunk_after_the_turn(self):
        rel = turning_rollout()
        t0, t1, chunks = g3.revisit_chunks(rel, 22, every=2)
        self.assertEqual((t0, t1), (32, 52))                           # 32 walking, 16 turning, 4 of settle
        self.assertEqual(chunks[:4], [13, 15, 17, 19])                 # chunk 12 holds the settle: left out
        self.assertEqual(chunks[-1], 21)

    def test_the_return_route_is_read_once_the_camera_is_on_its_way_back(self):
        """W for 32 latents (z = +1), then S (z = -1): no turn to find, the way back is."""
        rel = np.stack([np.eye(4, dtype=np.float32) for _ in range(32)] + [np.eye(4, dtype=np.float32) for _ in range(40)])
        rel[1:, 2, 3] = 1.0
        rel[32:, 2, 3] = -1.0
        t0, t1, chunks = g3.revisit_chunks(rel, 18, every=2)
        self.assertEqual((t0, t1), (32, 40))                            # 8 latents of the way back first
        self.assertEqual(chunks[:3], [10, 12, 14])                      # from latent 40, every second chunk

    def test_a_rollout_without_a_standing_turn_has_no_revisit(self):
        self.assertIsNone(g3.revisit_chunks(np.stack([np.eye(4, dtype=np.float32) for _ in range(40)]), 10))
        self.assertIsNone(g3.revisit_chunks(np.stack([np.eye(4, dtype=np.float32)] * 4), 1))


class TestSummary(unittest.TestCase):

    def test_medians_per_context_and_the_gate_count(self):
        rows = []
        for i, (follow, keep) in enumerate([(0.30, 0.95), (0.02, 0.90), (-0.10, 0.80)]):
            rows.append(dict(item=f"a/r{i}", chunk=13 + 2 * i, context="0", cover=0.12, base_revisit=0.07,
                             follow=follow, rho_map_zero=0.1, rho_map_map=0.1 + follow, keep_rho=keep,
                             keep_unknown_rho=keep, keep_psnr_db=18.0))
            rows.append(dict(rows[-1], context="full", follow=follow / 2))
        s = g3.summarize(rows)
        self.assertEqual(sorted(s["by_context"], key=str), ["0", "full"])
        self.assertAlmostEqual(s["by_context"]["0"]["follow"]["median"], 0.02)
        self.assertEqual(s["by_context"]["0"]["n_follow_above_gate"], 1)      # one of three is over +0.05
        self.assertAlmostEqual(s["all"]["cover"]["median"], 0.12)
        self.assertEqual(s["rollouts"], 3)
        self.assertIsNone(g3.summarize([])["all"])


if __name__ == "__main__":
    unittest.main()
