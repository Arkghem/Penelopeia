#!/usr/bin/env python3
"""The pose helpers of train/depth_units.py on a world made here, in the engine's unit u (1 u of travel
per latent frame at full speed; the scripted walks move 0.5 to 1 u a latent frame): a camera that walks,
strafes and turns over a level ground with pillars on it, or a smooth height field; the inverse depth is
rendered exactly (rays against boxes) or by marching; the "estimator" sees it through an affine (and
noise). The world is also what shows that warping a depth map does not read the scale (one test keeps
that on record). CPU only:

    python3 -m unittest discover -s train -v
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

import depth_units
from depth_adapter import to_latent_grid

W, H = 96, 64                                   # a small frame: a 12x8 latent grid
K = torch.tensor([64.0, 64.0, 48.0, 32.0])      # fx fy cx cy in pixels
ALPHA, BETA = 1.7, 0.4                          # the estimator's affine: d = ALPHA q + BETA


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def walk(n=40, forward=1.0, strafe=0.0, yaw_rate=0.0, pitch=0.0):
    """Camera k's pose in camera 0's frame (camera-to-world; y is down, z is forward). forward and
    strafe in u per latent frame, yaw_rate in radians per latent frame, pitch about the camera's x."""
    poses = np.tile(np.eye(4), (n, 1, 1))
    r = np.eye(3)
    if pitch:
        c, s = np.cos(pitch), np.sin(pitch)
        r = r @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    p = np.zeros(3)
    for k in range(n):
        poses[k, :3, :3], poses[k, :3, 3] = r, p
        p = p + r @ np.array([strafe, 0.0, forward])
        r = r @ rot_y(yaw_rate)
    return poses


def relative(absolute):
    """The rollout's framewise relative poses as the engine gives them (lingbot/play/control.py,
    CameraMotionPlanner.plan_chunk): camera k's pose in camera k-1's frame, x_{k-1} = rel_k x_k, so
    walking ahead is a translation of +z."""
    out = np.empty_like(absolute)
    out[0] = np.eye(4)
    for k in range(1, len(absolute)):
        out[k] = absolute[k] @ np.linalg.inv(absolute[k - 1])
    return out


def pillars(path, height=1.6, clear=0.7):
    """Pillar boxes (x0, x1, z0, z1, top) on a grid, in camera 0's frame: y is down, the ground is at
    y = height, the camera starts at the origin looking down +z. None within `clear` u of the camera's
    `path` (its positions), so it never walks into one."""
    boxes = []
    for i in range(-8, 9):
        for j in range(0, 7):
            x0 = 6.0 * i + (1.2 if j % 2 else 3.2)
            z0 = 5.0 * j + (0.0 if j % 2 else 1.5)
            w = 0.8 + 0.25 * ((i + j) % 3)
            box = (x0, x0 + w, z0, z0 + 0.8, height - (0.6 + 0.15 * ((2 * i + j) % 5)))
            near = ((path[:, 0, 3] > x0 - clear) & (path[:, 0, 3] < x0 + w + clear)
                    & (path[:, 2, 3] > z0 - clear) & (path[:, 2, 3] < z0 + 0.8 + clear)).any()
            if not near:
                boxes.append(box)
    return boxes


def render_boxes(absolute, boxes, height=1.6, far=40.0):
    """Inverse depth along the optical axis, [n, H, W] (sky is 0): every ray against the ground plane and
    the boxes, nearest hit wins. Exact, and vertical edges stay vertical."""
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u + 0.5 - float(K[2])) / float(K[0]), (v + 0.5 - float(K[3])) / float(K[1]),
                     np.ones_like(u, dtype=np.float64)], -1).reshape(-1, 3)
    out = np.zeros((len(absolute), H, W))
    big = 1e9
    for k, A in enumerate(absolute):
        d = rays @ A[:3, :3].T
        p = A[:3, 3]
        hit = np.full(rays.shape[0], np.inf)
        down = d[:, 1] > 1e-9
        hit[down] = (height - p[1]) / d[down, 1]
        for (x0, x1, z0, z1, top) in boxes:
            enter, leave = np.zeros(rays.shape[0]), np.full(rays.shape[0], big)
            for axis, lo, hi in ((0, x0, x1), (1, top, height), (2, z0, z1)):
                dd, pp = d[:, axis], p[axis]
                safe = np.where(np.abs(dd) > 1e-12, dd, 1e-12)
                t1, t2 = (lo - pp) / safe, (hi - pp) / safe
                enter = np.maximum(enter, np.where(np.abs(dd) > 1e-12, np.minimum(t1, t2),
                                                   np.where((pp >= lo) & (pp <= hi), -big, big)))
                leave = np.minimum(leave, np.where(np.abs(dd) > 1e-12, np.maximum(t1, t2),
                                                   np.where((pp >= lo) & (pp <= hi), big, -big)))
            ok = (enter <= leave) & (enter > 0)
            hit = np.where(ok, np.minimum(hit, enter), hit)
        out[k] = np.where(np.isfinite(hit) & (hit < far), 1.0 / hit, 0.0).reshape(H, W)
    return torch.from_numpy(out)


def height_field(x, z):
    """Bumps in u, never as high as the camera (which is 1.6 u over the mean ground): a ray that points
    up is sky for good."""
    return 0.5 * np.sin(0.35 * x) * np.cos(0.25 * z) + 0.25 * np.sin(0.6 * x + 0.45 * z + 1.0)


def render(absolute, height=1.6, field=None, step=0.08, far=40.0, refine=24):
    """Inverse depth along the optical axis for every pixel of every frame, [n, H, W] (sky is 0). Without
    `field` the ground is a level plane and the depth is closed form; with `field(x, z)` (the ground's
    rise in u) the ray is marched in steps of `step` and the hit is bisected `refine` times."""
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u + 0.5 - float(K[2])) / float(K[0]), (v + 0.5 - float(K[3])) / float(K[1]),
                     np.ones_like(u, dtype=np.float64)], -1).reshape(-1, 3)              # [H*W, 3], z = 1
    out = np.zeros((len(absolute), H, W))
    for k, A in enumerate(absolute):
        d = rays @ A[:3, :3].T                                    # the rays in camera 0's frame
        p = A[:3, 3]
        hit = np.full(rays.shape[0], np.inf)
        if field is None:
            down = d[:, 1] > 1e-9
            hit[down] = (height - p[1]) / d[down, 1]
        else:
            alive = np.nonzero(d[:, 1] > 1e-6)[0]
            lo = np.zeros(rays.shape[0])
            for s in np.arange(step, far, step):
                if alive.size == 0:
                    break
                below = p[1] + s * d[alive, 1] >= height + field(p[0] + s * d[alive, 0], p[2] + s * d[alive, 2])
                lo[alive[below]] = s - step
                alive = alive[~below]
            todo = np.nonzero(lo > 0)[0]                          # the rays that went under the ground
            lo, hi = lo[todo], lo[todo] + step
            for _ in range(refine):
                mid = 0.5 * (lo + hi)
                below = p[1] + mid * d[todo, 1] >= height + field(p[0] + mid * d[todo, 0], p[2] + mid * d[todo, 2])
                lo, hi = np.where(below, lo, mid), np.where(below, mid, hi)
            hit[todo] = hi
        out[k] = np.where(np.isfinite(hit) & (hit < far), 1.0 / hit, 0.0).reshape(H, W)
    return torch.from_numpy(out)


def estimator(q_lat, alpha=ALPHA, beta=BETA, noise=0.0, seed=0):
    """What a relative estimator makes of it: an affine of the truth, plus smooth multiplicative noise.
    Returns d and the (a, b) that undo it."""
    g = torch.Generator().manual_seed(seed)
    d = alpha * q_lat + beta
    if noise:
        low = torch.randn(q_lat.shape[0], 4, 6, generator=g)
        field = torch.nn.functional.interpolate(low[None], size=q_lat.shape[1:], mode="bicubic",
                                                align_corners=False)[0]
        d = d * (1 + noise * field / field.std())
    return d, 1.0 / alpha, -beta / alpha


def truth(q_full):
    return to_latent_grid(q_full)


class TestGeometry(unittest.TestCase):

    def test_a_level_camera_over_flat_ground(self):
        q = render(walk(2))
        v, u = np.mgrid[0:H, 0:W]
        z = 1.6 / ((v + 0.5 - float(K[3])) / float(K[1]))              # (v - cy) / fy * z = height
        expected = np.where((z > 0) & (z < 40.0), 1.0 / z, 0.0)         # beyond 40 u is sky too
        self.assertTrue(np.allclose(q[0].numpy(), expected, atol=1e-9))
        self.assertEqual(q[0, :int(K[3]), :].count_nonzero().item(), 0)  # above the horizon: sky
        self.assertTrue(torch.equal(q[0], q[1]))                         # a plane does not move

    def test_the_march_agrees_with_the_closed_form_on_a_flat_field(self):
        poses = walk(4, yaw_rate=0.1)
        self.assertTrue(torch.allclose(render(poses, field=lambda x, z: 0.0), render(poses), atol=2e-5, rtol=0))

    def test_chain_and_between(self):
        poses = walk(12, strafe=0.3, yaw_rate=0.1)
        absolute = depth_units.chain(torch.from_numpy(relative(poses)))
        self.assertTrue(np.allclose(absolute.numpy(), poses, atol=1e-9))
        R, t = depth_units.between(absolute, 3, 11)
        T = np.linalg.inv(poses[11]) @ poses[3]                        # x_11 = T x_3
        self.assertTrue(np.allclose(R.numpy(), T[:3, :3], atol=1e-9))
        self.assertTrue(np.allclose(t.numpy(), T[:3, 3], atol=1e-9))

    def test_walking_ahead_is_a_translation_toward_the_scene(self):
        """The engine's delta for W is (0, 0, +0.5) a latent frame: between two latents a point ahead is
        half a unit nearer (z smaller), as the recorded poses.jsonl and the engine's Plucker embedding
        (origin = translation) both have it."""
        rel = torch.from_numpy(relative(walk(3)))
        rel[:, :3, 3] = 0.0
        rel[1:, 2, 3] = 0.5
        R, t = depth_units.between(depth_units.chain(rel), 0, 2)
        x = torch.tensor([0.0, 0.0, 10.0], dtype=torch.float64)
        self.assertTrue(torch.allclose(R @ x + t, torch.tensor([0.0, 0.0, 9.0], dtype=torch.float64)))


class TestHelpers(unittest.TestCase):

    def test_the_camera_height_is_read_off_the_bottom_rows(self):
        poses = walk(4, forward=0.5, strafe=0.866)
        q = truth(render_boxes(poses, pillars(poses, 2.4), 2.4))          # a camera 2.4 u over the ground
        self.assertAlmostEqual(depth_units.camera_height(q, K, 1.0, 0.0), 2.4, delta=0.08)   # q is in u already

    def test_a_camera_that_only_rotates_gives_no_scale(self):
        poses = walk(30, forward=0.0, yaw_rate=0.2)                     # no translation at all
        d, _, _ = estimator(truth(render_boxes(poses, pillars(poses))))
        with self.assertRaisesRegex(ValueError, "no frame pair with a camera translation"):
            depth_units.fit(torch.from_numpy(relative(poses)), d, K)

    def test_bad_shapes_are_refused(self):
        with self.assertRaises(ValueError):
            depth_units.fit(torch.eye(4)[None], torch.zeros(1, 8, 12), K)


class TestWarpingTheDepthMap(unittest.TestCase):

    def test_does_not_read_the_scale_a_record(self):
        """Why train/flow_units.py exists. A depth map changes little over a latent cell except at edges,
        and the error of a wrong landing point there is lost in the edge noise: the fit drifts to "nothing
        moves", the near content at the far fence of the search (1000 u), on pillars passed sideways and
        on pillars passed straight, where a flow does read the scale (test_flow_units.py). If this
        starts failing, the objective got better: rewrite the module's docstring and the RESULTS."""

        for poses in (walk(40, forward=0.5, strafe=0.866), walk(40)):
            q = truth(render_boxes(poses, pillars(poses)))
            d, a, b = estimator(q)
            got = depth_units.fit(torch.from_numpy(relative(poses)), d, K)
            self.assertLessEqual(got["a"] * float(torch.quantile(d, 0.9)) + got["b"], 2.0 * depth_units.Q_NEAR[0])
            self.assertLess(got["a"] / a, 0.01)                          # two hundredth of the truth


if __name__ == "__main__":
    unittest.main()
