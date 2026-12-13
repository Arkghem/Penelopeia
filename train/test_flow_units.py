#!/usr/bin/env python3
"""The flow calibration on pictures made here, where the answer is known: a camera that walks over a
textured ground (the depth given to the fit is the truth, in metres, through a known metres per u) and
one that turns on the spot in front of a textured wall. No estimator and no model take part: this is
about the instrument. Needs OpenCV (the pod's engine venv and the Mac's Python 3.12 have it). CPU only:

    python3 -m unittest discover -s train -p "test_flow_units.py" -v
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

import flow_units as fu

W, H = 208, 116                                   # the pictures, a quarter of a frame
K = torch.tensor([104.0, 104.0, 104.0, 58.0])     # fx fy cx cy in pixels of these pictures
CELL = 4                                          # the depth is given every 4 picture pixels


def texture(seed=0, terms=14):
    """A band-limited texture of a plane, T(x, y): sinusoids of wavelengths 0.6 to 4 units."""
    g = np.random.default_rng(seed)
    k = g.uniform(0.6, 4.0, terms)
    phi = g.uniform(0, 2 * np.pi, terms)
    theta = g.uniform(0, np.pi, terms)
    kx, ky = 2 * np.pi / k * np.cos(theta), 2 * np.pi / k * np.sin(theta)

    def t(x, y):
        x, y = np.expand_dims(x, -1), np.expand_dims(y, -1)
        return np.sin(kx * x + ky * y + phi).sum(-1) / terms + 0.5
    return t


def grid():
    v, u = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    return (u - float(K[2])) / float(K[0]), (v - float(K[3])) / float(K[1])


def to_latent(depth):
    """[H, W] -> [H // CELL, W // CELL], box-averaged, as the labels are (train/depth_adapter.to_latent_grid)."""
    return torch.from_numpy(depth).reshape(H // CELL, CELL, W // CELL, CELL).mean((1, 3)).double()[None]


def walk(n=14, step=0.5, kappa=0.5, height=6.0, noise=4.0, seed=0):
    """A level camera `height` units over a textured ground, walking forward `step` u a latent frame (at
    this resolution the ground then moves 0.5 to 5 pixels in two frames, as the real one does in the
    half-resolution flow).
    Returns the pictures [n, H, W] float32 (8-bit values with `noise` of grain: what a JPEG frame is),
    the ground's inverse depth in 1/m [1, H // CELL, W // CELL] on one latent frame (sky 0) and the
    engine's relative poses [n, 4, 4]: camera k's pose in camera k-1's frame, x_{k-1} = rel_k x_k, so
    walking ahead is a translation of +z."""
    t = texture(seed)
    x, y = grid()
    s = np.where(y > 1e-3, height / np.maximum(y, 1e-3), np.inf)         # distance along the axis, u
    ground = np.isfinite(s)
    g = np.random.default_rng(seed + 1)
    img = np.zeros((n, H, W), np.float32)
    for k in range(n):
        val = np.full((H, W), 0.8)
        val[ground] = t(s[ground] * x[ground], s[ground] + step * k)
        img[k] = np.clip(val * 255 + g.normal(0, noise, (H, W)), 0, 255).round()
    rel = np.tile(np.eye(4), (n, 1, 1))
    rel[:, 2, 3] = step
    return img, to_latent(np.where(ground, 1.0 / (kappa * s), 0.0)).repeat(n, 1, 1), rel


def turn(n=10, deg=3.0, rate=1.0, distance=6.0, seed=3):
    """A camera on the spot in front of a textured wall `distance` units away, yawing `deg` degrees a
    latent frame as commanded; the pictures turn `rate` times that. Returns the pictures, the wall's
    inverse depth in 1/m (kappa 0.5) and the commanded relative poses."""
    t = texture(seed)
    x, y = grid()
    rel = np.tile(np.eye(4), (n, 1, 1))
    img = np.zeros((n, H, W), np.float32)
    g = np.random.default_rng(seed + 1)
    phi = np.radians(deg)
    for k in range(n):
        c, s_ = np.cos(rate * k * phi), np.sin(rate * k * phi)
        rx, rz = c * x + s_, -s_ * x + c                             # the ray in the world: a yaw about y
        z = np.where(rz > 1e-3, distance / np.maximum(rz, 1e-3), np.inf)
        val = np.full((H, W), 0.8)
        ok = np.isfinite(z)
        val[ok] = t(z[ok] * rx[ok], z[ok] * y[ok])
        img[k] = np.clip(val * 255 + g.normal(0, 4.0, (H, W)), 0, 255).round()
        ck, sk = np.cos(phi), np.sin(phi)                            # camera k's axes in camera k-1's
        rel[k, :3, :3] = [[ck, 0, sk], [0, 1, 0], [-sk, 0, ck]]     # frame: the yaw the command asks for
    return img, to_latent(np.full((H, W), 1.0 / (0.5 * distance))).repeat(n, 1, 1), rel


class TestWalk(unittest.TestCase):

    def fit(self, **kwargs):
        img, d, rel = walk(**kwargs)
        return fu.fit(torch.from_numpy(img), torch.from_numpy(rel), d, K, b_fixed=0.0, gaps=(2,), stride=2,
                      device="cpu")

    def test_metres_per_u_is_read_off_the_ground(self):
        got = self.fit(kappa=0.5)
        self.assertTrue(got["ok"], got)
        self.assertLess(got["score"], 0.2, got)
        self.assertLess(abs(got["a"] / 0.5 - 1.0), 0.05, got)

    def test_another_scale_and_another_step(self):
        for kappa, step in ((1.5, 0.5), (0.25, 0.25)):
            got = self.fit(kappa=kappa, step=step)
            self.assertTrue(got["ok"], (kappa, step, got))
            self.assertLess(abs(got["a"] / kappa - 1.0), 0.08, (kappa, step, got))

    def test_an_estimator_in_other_units_whose_zero_is_the_sky(self):
        """d = 1.7 * the metric inverse depth, the sky 0: a comes out in those units with b held at 0. The
        offset is not left free: the flow has a noise floor of about 0.35 px, and a free b absorbs it by
        putting the far content nearer (the fit then lands on a map twice as flat as the truth)."""
        img, d0, rel = walk(kappa=0.5)
        got = fu.fit(torch.from_numpy(img), torch.from_numpy(rel), d0 * 1.7, K, b_fixed=0.0, gaps=(2,), stride=2,
                     device="cpu")
        self.assertTrue(got["ok"], got)
        self.assertLess(abs(got["a"] / (0.5 / 1.7) - 1.0), 0.06, got)

    def test_the_control_is_no_explanation_at_all(self):
        img, d, rel = walk()
        got = fu.fit(torch.from_numpy(img), torch.from_numpy(rel), d, K, b_fixed=0.0, gaps=(2,), stride=2,
                     device="cpu")
        self.assertGreater(got["control"], 0.8, got)
        self.assertLess(got["score"], 0.5 * got["control"], got)


class TestTurn(unittest.TestCase):

    def pairs(self, **kwargs):
        img, d, rel = turn(**kwargs)
        return fu.FlowPairs(torch.from_numpy(img), torch.from_numpy(rel), d, K, gaps=(1,), stride=1,
                            min_travel=float("inf"), device="cpu")

    def test_a_turn_at_the_commanded_rate_reads_1(self):
        got = self.pairs().turn_fit()
        self.assertGreater(got["n_turn_pairs"], 0, got)
        self.assertAlmostEqual(got["rot_scale"], 1.0, delta=0.15, msg=got)
        self.assertLess(got["rot_score"], 0.25, got)

    def test_a_turn_at_half_the_commanded_rate_reads_a_half(self):
        got = self.pairs(rate=0.5).turn_fit()
        self.assertAlmostEqual(got["rot_scale"], 0.5, delta=0.15, msg=got)

    def test_rotation_with_its_angle_scaled(self):
        rel = torch.from_numpy(turn()[2])
        R = rel[1, :3, :3]
        self.assertTrue(torch.allclose(fu.rotvec_scale(R, 1.0), R, atol=1e-12))
        self.assertTrue(torch.allclose(fu.rotvec_scale(R, 0.5) @ fu.rotvec_scale(R, 0.5), R, atol=1e-12))
        self.assertTrue(torch.allclose(fu.rotvec_scale(R, 0.0), torch.eye(3, dtype=R.dtype), atol=1e-12))
        self.assertTrue(torch.allclose(fu.rotvec_scale(R, -1.0), R.T, atol=1e-12))


if __name__ == "__main__":
    unittest.main()
