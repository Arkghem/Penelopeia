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


def camera(z=0.0, yaw_deg=0.0):
    """Camera-to-world: on the z axis, turned by yaw about y (the view axis is the third column)."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    A = np.eye(4, dtype=np.float32)
    A[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    A[2, 3] = z
    return A


class TestOracle(unittest.TestCase):
    """The lookaway route: 32 latents of walking (half a unit each, to z = 15.5), then the turn away where
    the camera stands (z = 16). The revisit is there, looking forward again."""

    def setUp(self):
        self.A = np.stack([camera(0.5 * k) for k in range(32)] + [camera(16.0, 22.5 * (k + 1)) for k in range(8)])

    def test_the_oracle_is_the_first_visit_latent_that_looked_this_way_from_here(self):
        self.assertEqual(g3.oracle_latent(self.A, 32, camera(16.0)), 31)             # half a unit short, same heading
        self.assertAlmostEqual(g3.pose_gap(self.A[31], camera(16.0))[0], 0.5)
        self.assertAlmostEqual(g3.pose_gap(self.A[31], camera(16.0))[1], 0.0)
        self.assertIsNone(g3.oracle_latent(self.A, 32, camera(16.0, 180.0)))         # the look back: never seen
        self.assertIsNone(g3.oracle_latent(self.A, 32, camera(20.0)))                # past where it walked
        self.assertIsNone(g3.oracle_latent(self.A, 0, camera(16.0)))                 # no first visit in the rollout

    def test_the_heading_comes_before_the_position(self):
        """With the turn in the first visit, the latents nearest the revisit camera in position are the ones
        in the middle of the turn: the same place, looking 22 degrees off."""
        A = np.concatenate([self.A, np.stack([camera(16.0)] * 4)])
        self.assertEqual(g3.oracle_latent(A, 40, camera(16.0)), 31)

    def test_the_latent_map_is_the_first_visits_chunks_around_the_oracle(self):
        """The lookaway: the first visit is 37 latents, 9 whole chunks; the revisit's oracle is latent 36.
        Three chunks of context, centred on chunk 9, cannot reach past the first visit or into the sink."""
        self.assertEqual(g3.latent_chunks(36, 37, 3), [6, 7, 8])           # chunk 9 is the turn's: it stops at 8
        self.assertEqual(g3.latent_chunks(9, 37, 3), [2, 3, 4])           # a revisit further back (the return route)
        self.assertEqual(g3.latent_chunks(20, 37, 3), [4, 5, 6])          # centred on the oracle's chunk
        self.assertIsNone(g3.latent_chunks(9, 16, 3))                     # 4 whole chunks: none left outside the sink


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

    def test_the_oracle_is_read_where_there_is_one(self):
        """A row without an oracle leaves its fields out: the medians are over the rows that have them."""
        rows = [dict(item="a/r0", chunk=18, context="full", cover=1.0, base_revisit=0.1, follow=0.2, rho_map_zero=0.1,
                     rho_map_map=0.3, keep_rho=0.99, keep_psnr_db=28.0, keep_unknown_rho=None,
                     map_vs_oracle=0.9, base_revisit_oracle=0.3, rho_oracle_zero=0.1, rho_oracle_map=0.9,
                     rho_oracle_oracle=0.95, follow_map_vs_oracle=0.8, follow_oracle=0.85, oracle_gap_u=0.5),
                dict(item="b/r1", chunk=18, context="full", cover=1.0, base_revisit=0.1, follow=-0.02, rho_map_zero=0.1,
                     rho_map_map=0.08, keep_rho=0.99, keep_psnr_db=28.0)]
        s = g3.summarize(rows)
        self.assertEqual(s["all"]["follow_oracle"]["n"], 1)
        self.assertAlmostEqual(s["all"]["follow_oracle"]["median"], 0.85)
        self.assertEqual(s["all"]["n_follow_oracle_above_gate"], 1)
        self.assertEqual(s["all"]["n_follow_above_gate"], 1)                  # against the map: one of two
        self.assertEqual(s["all"]["follow"]["n"], 2)


class TestPictures(unittest.TestCase):
    """What each picture is worth as a picture: PSNR against the first visit's frame and the frame before."""

    def test_the_pictures_are_read_against_the_visit_and_the_frame_before_and_summed_up(self):
        black = np.zeros((4, 4, 3), dtype=np.uint8)
        grey = np.full((4, 4, 3), 128, dtype=np.uint8)
        frames = dict(zero=grey, map=black, oracle=grey)                  # the base's, the map's, the oracle's
        out = g3.visit_psnr(black, grey, grey, frames, ("zero", "map", "oracle"))
        self.assertEqual(sorted(out), ["psnr_prev_map", "psnr_prev_oracle", "psnr_prev_recorded", "psnr_prev_zero",
                                       "psnr_visit_map", "psnr_visit_oracle", "psnr_visit_recorded", "psnr_visit_zero"])
        far = round(10 * np.log10(255.0 ** 2 / 128.0 ** 2), 2)             # grey against black
        self.assertEqual(out["psnr_visit_map"], float("inf"))                 # the map's picture is the first visit's frame
        self.assertEqual(out["psnr_prev_recorded"], float("inf"))             # the engine's revisit follows its own frame
        self.assertEqual((out["psnr_visit_zero"], out["psnr_prev_map"], out["psnr_prev_zero"]), (far, far, float("inf")))
        self.assertEqual(out["psnr_visit_zero"], out["psnr_visit_oracle"])    # the same picture, read under two names
        self.assertTrue(all(name in g3.FIELDS for name in out))
        self.assertTrue(all(name in g3.FIELDS for name in ("psnr_visit_latent", "psnr_prev_latent_oracle")))
        row = dict(item="a/r0", chunk=18, context="full", cover=1.0, base_revisit=0.1, follow=0.2, rho_map_zero=0.1,
                   rho_map_map=0.3, keep_rho=0.99, keep_psnr_db=28.0,
                   **{k: (30.0 if v == float("inf") else v) for k, v in out.items()})
        s = g3.summarize([row])
        self.assertEqual((s["by_context"]["full"]["psnr_visit_map"]["median"], s["by_context"]["full"]["psnr_visit_map"]["n"]),
                         (30.0, 1))
        self.assertIsNone(g3.summarize([dict(row, **out)])["by_context"]["full"]["psnr_visit_map"])   # only finite values are summed up


if __name__ == "__main__":
    unittest.main()
