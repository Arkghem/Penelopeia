#!/usr/bin/env python3
"""The client's persistent map (train/revisit_map.py) on worlds made here: a wall with a known inverse
depth, seen from one camera and drawn into another. CPU only:

    python3 -m unittest discover -s train -p "test_revisit_map.py" -v
"""
from __future__ import annotations

import unittest

import numpy as np

import revisit_map as rm

LAT_H, LAT_W, STRIDE = 6, 8, 8
K = (64.0, 64.0, 32.0, 24.0)                       # fx fy cx cy of a 64x48 frame


def pose(x=0.0, yaw_deg=0.0):
    """Camera-to-world [4, 4]: standing at (x, 0, 0), turned by yaw about y (the engine's convention: a
    camera's z is its view axis, x to its right)."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    A = np.eye(4)
    A[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    A[0, 3] = x
    return A


class TestMap(unittest.TestCase):

    def test_the_same_camera_gets_its_own_labels_back(self):
        q = np.full((LAT_H, LAT_W), 0.5)
        q[0, :] = 0.0                                              # the top row is sky
        q[3, 4] = 2.0                                              # one cell has a thing 0.5 u away
        got = rm.first_visit_map([(q, pose())], pose(), LAT_H, LAT_W, K)
        np.testing.assert_allclose(got, q)

    def test_a_camera_moved_sideways_sees_a_strip_the_map_does_not_have(self):
        q = np.full((LAT_H, LAT_W), 0.5)                           # a wall 2 u ahead, all of it
        moved = 0.5
        got = rm.first_visit_map([(q, pose())], pose(moved), LAT_H, LAT_W, K)
        shift = K[0] * moved * 0.5 / STRIDE                       # the wall slides left by this many cells: 2
        self.assertEqual(shift, 2.0)
        self.assertEqual(np.where(got[LAT_H // 2] == 0)[0].tolist(), [LAT_W - 2, LAT_W - 1])
        self.assertTrue((got[:, :LAT_W - 2] == 0.5).all())        # and is as near as it was

    def test_after_a_turn_the_map_is_behind_the_camera(self):
        q = np.full((LAT_H, LAT_W), 0.5)
        self.assertEqual(rm.first_visit_map([(q, pose())], pose(yaw_deg=180.0), LAT_H, LAT_W, K).sum(), 0.0)
        self.assertEqual(rm.first_visit_map([(q, pose())], pose(x=4.0), LAT_H, LAT_W, K).sum(), 0.0)   # past it

    def test_two_visits_and_the_nearest_point_wins(self):
        far = np.full((LAT_H, LAT_W), 0.25)                       # a wall 4 u ahead
        near = np.zeros((LAT_H, LAT_W))
        near[2:4, 2:5] = 1.0                                      # a pillar 1 u ahead, 2 rows by 3 cells
        got = rm.first_visit_map([(far, pose()), (near, pose())], pose(), LAT_H, LAT_W, K)
        self.assertTrue((got[2:4, 2:5] == 1.0).all())             # the pillar covers the wall behind it
        outside = np.ones((LAT_H, LAT_W), bool)
        outside[2:4, 2:5] = False
        self.assertTrue((got[outside] == 0.25).all())

    def test_a_walk_and_a_look_back(self):
        """A pillar a quarter of a unit to the right and one ahead of the start, seen at the start; the
        camera walks 2 u on and turns around: the look back has the pillar a unit away, on its left now
        (the side it passed it on)."""
        q = np.zeros((LAT_H, LAT_W))
        q[3, 6] = 1.0                                               # u = 52 px: 0.3125 u to the right, one ahead
        end = pose()
        end[2, 3] = 2.0                                             # it walked 2 u along its view axis
        back = end @ pose(yaw_deg=180.0)                            # ... and turned around there
        got = rm.first_visit_map([(q, pose())], back, LAT_H, LAT_W, K)
        self.assertEqual(int((got > 0).sum()), 1)
        self.assertAlmostEqual(got[3, 1], 1.0)                     # u = 64 * (-0.3125) / 1 + 32 = 12 px: column 1

    def test_a_point_is_a_patch_seen_from_elsewhere_and_the_median_is_robust(self):
        """G3's first run (2026-12-12): with single points and nearest-wins, the map of a revisit was
        speckle, and the adapter drew the speckle."""
        far = np.full((LAT_H, LAT_W), 0.25)                           # a wall 4 u ahead, filling the frame
        points = rm.world_points(far, pose(), rm.rays(LAT_H, LAT_W, K))
        turned = pose(yaw_deg=10.0)                                  # seen again from beside, turned
        single = rm.map_view(points, turned, LAT_H, LAT_W, K)
        patch = rm.map_view(points, turned, LAT_H, LAT_W, K, splat=1, reduce="median")
        self.assertLess(int((single > 0).sum()), LAT_H * (LAT_W - 1))   # single points: holes inside the wall's span
        self.assertEqual(int((patch > 0).sum()), LAT_H * (LAT_W - 1))   # patches: the span is whole...
        self.assertEqual(float(patch[:, LAT_W - 1].sum()), 0.0)        # ... and ends where the wall does
        self.assertTrue(((patch > 0.23) & (patch < 0.28))[patch > 0].all())   # the wall is seen at an angle now
        scaled = far + 0.05                                           # the same wall read 20 per cent nearer
        both = np.concatenate([points, rm.world_points(scaled, pose(), rm.rays(LAT_H, LAT_W, K))])
        got = rm.map_view(both, pose(), LAT_H, LAT_W, K, splat=0, reduce="median")
        np.testing.assert_allclose(got, 0.275)                        # the median of the two readings
        self.assertTrue((rm.map_view(both, pose(), LAT_H, LAT_W, K) == 0.30).all())       # nearest-wins: the outlier
        with self.assertRaises(ValueError):
            rm.map_view(points, pose(), LAT_H, LAT_W, K, reduce="mean")

    def test_a_cell_is_written_only_where_several_views_put_a_point(self):
        """A spread point covers the frame from one view alone, at the wrong depth wherever that view was not
        the revisit's (G3, 2026-12-12: a rollout whose first visit was one latent got a map over 97 per
        cent of the frame)."""
        far = np.full((LAT_H, LAT_W), 0.25)
        visits = [(far, pose(x=0.1 * k)) for k in range(3)]              # three latents of a walk past a wall
        one = rm.first_visit_map(visits[:1], pose(), LAT_H, LAT_W, K, splat=2, reduce="median", min_views=2)
        self.assertEqual(float(one.sum()), 0.0)                         # one view is not a map
        got = rm.first_visit_map(visits, pose(), LAT_H, LAT_W, K, splat=2, reduce="median", min_views=3)
        self.assertEqual(int((got > 0).sum()), LAT_H * LAT_W)
        self.assertTrue((got == 0.25).all())
        four = rm.first_visit_map(visits, pose(), LAT_H, LAT_W, K, splat=2, reduce="median", min_views=4)
        self.assertEqual(float(four.sum()), 0.0)
        got = rm.first_visit_map(visits, pose(), LAT_H, LAT_W, K, splat=2, reduce="max", min_views=3)
        self.assertTrue((got == 0.25).all())                             # the same count with nearest-wins

    def test_sky_gives_no_point_and_an_empty_visit_gives_no_map(self):
        q = np.zeros((LAT_H, LAT_W))
        self.assertEqual(len(rm.world_points(q, pose(), rm.rays(LAT_H, LAT_W, K))), 0)
        self.assertEqual(rm.first_visit_map([], pose(), LAT_H, LAT_W, K).sum(), 0.0)
        self.assertEqual(rm.first_visit_map([], pose(), LAT_H, LAT_W, K, splat=2, reduce="median").sum(), 0.0)
        q = np.full((LAT_H, LAT_W), 0.25)
        self.assertEqual(rm.first_visit_map([(q, pose(x=40.0))], pose(), LAT_H, LAT_W, K, splat=2,
                                           reduce="median").sum(), 0.0)       # the wall is far behind the camera: off frame


if __name__ == "__main__":
    unittest.main()
