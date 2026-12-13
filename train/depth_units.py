#!/usr/bin/env python3
"""Poses in the engine's convention, and a way to read the unit of depth that does not work.

u is the engine's translation unit: the pose provider emits a latent's translation as it is
(lingbot/play/control.py, make_pose_provider), 1.0 at full speed (Shift + W) and 0.5 walking (W), per
latent frame of 0.25 s. A recording's relative poses are the planner's per-latent deltas, camera k in
camera k-1's frame; `chain` and `between` turn them into x_j = R x_i + t. `camera_height` reads the
camera's height in u off the bottom rows. train/flow_units.py, the calibration that is used, takes
these from here.

What follows is the first attempt at the scale: warp the depth map of frame i into frame j with the
poses and compare it with frame j's own, the way G0 was first written (docs/深度条件训练方案.md). On a
world made here it reads (a, b) where there is content at several depths; on the real recordings it does
not read the scale at all. A depth map hardly changes over a latent cell on a smooth slope, so any
landing point agrees there and only edges carry the scale: on the lake a scale 2.5 times off cost one
per cent of the score, and the same happens on the pillar world of test_depth_units.py once the fence
of the search is wide enough. Worse, the score can be brought to 0 by candidates that mean nothing
("everything one depth", "every point lands on one pixel", "nothing moves"), each of which needed a
fence of its own. The measured flow of the picture has none of those problems: every pixel that moves
says something, smooth or not. So this module has no command line and writes no gauge;
test_depth_units.py keeps one test of the failure.
"""
from __future__ import annotations


import numpy as np
import torch
import torch.nn.functional as F

VAE_STRIDE = 8
GATE_SCORE = 0.15                   # G0: the fitted error may be at most this much of the estimator's spread
CONTROL_RATIO = 0.5                 # ... and at most this fraction of the control's
Q_NEAR = (0.001, 5.0)               # the fence: the near content (the estimator's 90th percentile) is worth
                                    # this in 1/u, 0.2 to 1000 u away
RHOS = (-0.9, 3.0)                  # the grid's other axis: how much of that is the offset, b / (a * d_90)
FLOOR_QUANTILE = 0.25               # the estimator's lowest quarter is sky or nearly so: not content
NEAR_QUANTILE = 0.5                 # ... of the content above the floor, the nearer half is fitted
EDGE_QUANTILE = 0.6                 # ... and only where its gradient is above this quantile of that half's
MIN_PIXELS = 200                    # fewer pixels than this in all pairs: no score
MIN_SPREAD = 4.0                    # a pair whose points land within fewer cells than this, in both
                                    # directions, has collapsed and does not count
TRIM = 0.3                          # the worst 30 per cent of the pixels do not count
SCALE_STEPS = (0.5, 0.667, 0.8, 1.0, 1.25, 1.5, 2.0)   # the scale profile, as factors of (a, b)
SCALE_RISE_MIN = 0.01               # both neighbours at 25 per cent must cost at least this: else no scale
SKY = 1e-4                          # inverse depth below this is sky: no point to move


def chain(rel: torch.Tensor) -> torch.Tensor:
    """Framewise relative poses [n, 4, 4] of a rollout -> camera k in the coordinates of camera 0
    (camera-to-world: x_0 = A_k x_k), so A_k = A_{k-1} @ rel_k. The engine's relative pose is the
    planner's per-latent delta (lingbot/play/control.py, CameraMotionPlanner.plan_chunk): camera k's
    pose in camera k-1's frame, x_{k-1} = rel_k x_k, its translation (0, 0, +0.5) for W, half a unit
    ahead along the view axis (poses.jsonl of 2026-12-12 reads exactly that). Read the other way round,
    as the OpenCV point map x_k = rel_k x_{k-1}, the camera walks backwards and nothing fits."""
    out = torch.empty_like(rel)
    out[0] = rel[0]
    for k in range(1, rel.shape[0]):
        out[k] = out[k - 1] @ rel[k]
    return out


def between(absolute: torch.Tensor, i: int, j: int):
    """(R, t) with x_j = R x_i + t, from cameras' poses in one frame: A_j^-1 A_i."""
    T = torch.linalg.inv(absolute[j]) @ absolute[i]
    return T[:3, :3], T[:3, 3]


def pixel_grid(lat_h: int, lat_w: int, K, device=None):
    """Rays through the centres of the latent cells, [3, lat_h, lat_w] with z = 1: ((u - cx) / fx,
    (v - cy) / fy, 1), so that the point at inverse depth q on a ray is the ray divided by q. Also the
    intrinsics as floats."""
    v = (torch.arange(lat_h, device=device, dtype=torch.float64) + 0.5) * VAE_STRIDE
    u = (torch.arange(lat_w, device=device, dtype=torch.float64) + 0.5) * VAE_STRIDE
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    fx, fy, cx, cy = (float(k) for k in torch.as_tensor(K, dtype=torch.float64).tolist())
    rays = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(uu)])
    return rays, (fx, fy, cx, cy)


def sample(d: torch.Tensor, cu: torch.Tensor, cv: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of a [h, w] map at cell coordinates cu, cv (cell c's centre is c)."""
    h, w = d.shape
    x = (cu + 0.5) / w * 2 - 1
    y = (cv + 0.5) / h * 2 - 1
    return F.grid_sample(d[None, None], torch.stack([x, y], -1)[None], mode="bilinear", padding_mode="border",
                         align_corners=False)[0, 0]


class Pairs:
    """The frame pairs of a rollout with what does not depend on (a, b)."""

    def __init__(self, rel, d: torch.Tensor, K, gaps=(2, 4, 8), stride=2, min_travel=0.5, max_pairs=48,
                 device=None):
        """rel: [n, 4, 4] relative poses, d: [n, lat_h, lat_w] the estimator's inverse depth, K: fx fy cx cy
        in pixels of the full frame. Pairs (i, i + gap) every `stride` frames whose camera moved at least
        `min_travel` u; the farthest gaps first when there are more than max_pairs. Short gaps: the camera
        walks half a unit a latent frame, and sideways that takes everything nearer than about ten units
        out of the picture within eight."""
        rel = rel.to(device=device, dtype=torch.float64)
        d = d.to(device=device, dtype=torch.float64)
        self.d = d
        absolute = chain(rel)
        self.rays, (self.fx, self.fy, self.cx, self.cy) = pixel_grid(d.shape[1], d.shape[2], K.cpu(), device)
        self.items = []
        n = d.shape[0]
        for gap in sorted(gaps, reverse=True):
            for i in range(0, n - gap, stride):
                R, t = between(absolute, i, i + gap)
                if float(t.norm()) < min_travel:
                    continue
                self.items.append(dict(R=R, t=t, di=d[i], dj=d[i + gap], i=i, j=i + gap, gap=gap,
                                       travel=float(t.norm())))
                if len(self.items) >= max_pairs:
                    break
            if len(self.items) >= max_pairs:
                break
        self.travel = max((p["travel"] for p in self.items), default=0.0)
        self.spread = float(torch.quantile(d, 0.9) - torch.quantile(d, 0.1))   # the estimator's own scale
        floor = float(torch.quantile(d, FLOOR_QUANTILE))
        above = d[d > floor]
        self.d_near = float(torch.quantile(above, NEAR_QUANTILE)) if above.numel() else floor   # the nearer half
        self.d_anchor = float(torch.quantile(d, 0.9))                          # what the grid is laid out on
        gx, gy = torch.zeros_like(d), torch.zeros_like(d)
        gx[:, :, 1:-1], gy[:, 1:-1, :] = (d[:, :, 2:] - d[:, :, :-2]) / 2, (d[:, 2:, :] - d[:, :-2, :]) / 2
        self.grad = (gx * gx + gy * gy).sqrt()                                 # per latent cell
        near = (d >= self.d_near) & (d > floor)
        grads = self.grad[near]
        self.edge_level = float(torch.quantile(grads, EDGE_QUANTILE)) if grads.numel() else 0.0
        for p in self.items:
            p["sel"] = near[p["i"]] & (self.grad[p["i"]] >= self.edge_level)    # what the pose can check

    def control(self) -> "Pairs":
        """The same frame pairs and poses, but frame j's map is frame n - 1 - j's: the same recording, a
        place the camera was not between i and j. What scores well here scores well without geometry."""
        out = object.__new__(Pairs)
        out.__dict__.update(self.__dict__)
        out.items = []
        for p in self.items:
            q = dict(p)
            q["dj"] = self.d[self.d.shape[0] - 1 - p["j"]]
            out.items.append(q)
        return out

    def __len__(self):
        return len(self.items)

    def residuals(self, a: float, b: float) -> torch.Tensor:
        """predicted - observed, in the estimator's units, of every pixel that counts, over every pair:
        predicted is (1/z_j - b) / a, frame i's point (q = a * d_i + b) carried into frame j and read
        back in the estimator's units; observed is d_j where it landed. Only edge pixels of the near half
        count (p["sel"]): on a smooth slope the map hardly changes over a cell, so any landing point
        agrees, and with all the pixels in the score a scale 2.5 times off cost 1 per cent (the lake,
        2026-12-12). Left out: points that leave frame j or pass the camera, and pairs whose points all
        land together (a candidate that puts everything next to the camera: what is compared there is
        one value with itself, and the polish found one scoring 0.000 on the lake)."""
        out = []
        for p in self.items:
            q = a * p["di"] + b                                       # inverse depth of frame i under (a, b)
            X = self.rays / torch.where(p["sel"] & (q > SKY), q, torch.full_like(q, float("nan")))   # points, u
            Xj = p["R"] @ X.reshape(3, -1) + p["t"][:, None]
            z = Xj[2]
            u = (self.fx * Xj[0] / z + self.cx) / VAE_STRIDE - 0.5     # where it lands, in cells
            v = (self.fy * Xj[1] / z + self.cy) / VAE_STRIDE - 0.5
            h, w = p["di"].shape
            ok = torch.isfinite(z) & (z > SKY) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
            if not bool(ok.any()):                       # the candidate moved everything out of frame j
                continue
            if max(float(torch.quantile(u[ok], 0.9) - torch.quantile(u[ok], 0.1)),
                   float(torch.quantile(v[ok], 0.9) - torch.quantile(v[ok], 0.1))) < MIN_SPREAD:
                continue
            d_obs = sample(p["dj"], u.reshape(h, w), v.reshape(h, w))
            out.append(((1.0 / z - b) / a - d_obs.reshape(-1))[ok])
        return torch.cat(out) if out else torch.zeros(0, dtype=torch.float64, device=self.rays.device)

    def in_domain(self, a: float, b: float) -> bool:
        """The near content is worth between Q_NEAR[0] and Q_NEAR[1] (per u). A loose fence: without it
        the polish once ran off to a = 8e289."""
        return a > 0 and self.spread > 0 and Q_NEAR[0] <= a * self.d_anchor + b <= Q_NEAR[1]

    def score(self, a: float, b: float) -> float:
        """What is minimised: the mean absolute error over the pixels that count with the worst TRIM of
        them left out, in units of the estimator's spread. Not the median: the ground is the majority of
        the pixels and is blind to the scale, so with the median the content that does carry it was
        outvoted and every scale scored the same."""
        if not self.in_domain(a, b):
            return float("inf")
        res = self.residuals(a, b).abs()
        if res.numel() < MIN_PIXELS:
            return float("inf")
        return float(torch.sort(res).values[: max(1, int(res.numel() * (1 - TRIM)))].mean()) / self.spread


def grid_search(pairs: Pairs, b_fixed=None):
    """The best of the grid: (score, a, b). With b_fixed the offset is given and only a is searched."""
    best = (float("inf"), None, None)
    rhos = [None] if b_fixed is not None else np.linspace(RHOS[0], RHOS[1], 13).tolist()
    for q_n in np.geomspace(Q_NEAR[0], Q_NEAR[1], 25).tolist():
        for rho in rhos:
            b, a = ((b_fixed, (q_n - b_fixed) / pairs.d_anchor) if rho is None
                    else (rho * q_n / (1 + rho), q_n / (pairs.d_anchor * (1 + rho))))
            if a > 0:
                sc = pairs.score(a, b)
                if sc < best[0]:
                    best = (sc, a, b)
    return best


def polish(pairs: Pairs, a: float, b: float, score: float, b_fixed=None):
    """Nelder-Mead on (log a, b) from the grid's best (on log a alone when the offset is fixed); keeps the
    better of the two. Outside the fence a candidate costs 1e3."""
    from scipy.optimize import minimize

    def unpack(x):
        return (float(np.exp(x[0])), b_fixed) if b_fixed is not None else (float(np.exp(x[0])), float(x[1]))

    def cost(x):
        s = pairs.score(*unpack(x))
        return s if np.isfinite(s) else 1e3

    x0 = [np.log(a)] if b_fixed is not None else [np.log(a), b]
    r = minimize(cost, np.array(x0), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=300))
    a2, b2 = unpack(r.x)
    if r.fun < score and a2 > 0:
        return float(r.fun), a2, b2
    return score, a, b


def scale_profile(pairs: Pairs, a: float, b: float, b_fixed=None) -> list:
    """The score with every inverse depth scaled by s (a and b both; only a when the offset is fixed),
    for s in SCALE_STEPS."""
    return [pairs.score(a * s, b_fixed if b_fixed is not None else b * s) for s in SCALE_STEPS]


def camera_height(d: torch.Tensor, K, a: float, b: float, rows: int = 3, stride: int = VAE_STRIDE) -> float:
    """Height of the camera above what it sees at the bottom of the frame, in u, assuming the camera is
    level: a ground point at pixel row v is (v - cy) / fy * z below it. NaN when the bottom is sky.
    `stride` is the frame's pixels per row of d (8 for the latent grid)."""
    q = (a * d + b).clamp_min(0)                                       # [n, lat_h, lat_w]
    v = (torch.arange(d.shape[-2], dtype=torch.float64, device=d.device) + 0.5) * stride
    z = 1.0 / torch.where(q[:, -rows:] > SKY, q[:, -rows:], torch.full_like(q[:, -rows:], float("nan")))
    y = (v[-rows:, None] - float(K[3])) / float(K[1]) * z              # [n, rows, w]
    return float(y.nanmedian())


def fit(rel, d, K, gaps=(2, 4, 8), stride=2, min_travel=0.5, device=None, b_fixed=None) -> dict:
    """(a, b) for one rollout. rel: [n, 4, 4] relative poses in u; d: [n, lat_h, lat_w] the estimator's
    inverse depth; K: fx fy cx cy in pixels; b_fixed: a given offset (0 for a metric estimator).
    Refuses a rollout whose camera does not translate."""
    d = torch.as_tensor(d, dtype=torch.float64)
    if d.dim() != 3 or d.shape[0] < 2:
        raise ValueError("d must be [frames, lat_h, lat_w], at least two frames")
    if not bool(torch.isfinite(d).all()) or not bool((d > SKY).any()):
        raise ValueError("the estimator's inverse depth is not usable (not finite, or nothing above sky)")
    pairs = Pairs(torch.as_tensor(rel), d, torch.as_tensor(K), gaps, stride, min_travel, device=device)
    if len(pairs) == 0:
        raise ValueError(f"no frame pair with a camera translation of {min_travel} u or more "
                         f"(largest travel {pairs.travel:.3g} u): depth has no scale without translation")
    score, a, b = grid_search(pairs, b_fixed)
    score, a, b = polish(pairs, a, b, score, b_fixed)
    score, a, b = float(score), float(a), float(b)
    if not np.isfinite(score):
        raise ValueError("no (a, b) keeps the near content in front of the camera: the depth and the "
                         "poses do not fit at any scale")
    mid = SCALE_STEPS.index(1.0)
    profile = scale_profile(pairs, a, b, b_fixed)
    rise = float(min(profile[mid - 1], profile[mid + 1]) - profile[mid])   # what 25 per cent of scale costs
    control = float(pairs.control().score(a, b))                        # the same fit, no geometry
    res = pairs.residuals(a, b).abs()
    dev = pairs.rays.device
    q = (a * d + b).clamp_min(0)
    return dict(a=a, b=b, score=score, control=control,
                ok=bool(score <= GATE_SCORE and score <= CONTROL_RATIO * control), n_pairs=len(pairs),
                n_pixels=int(res.numel()), travel_u=pairs.travel,
                mean_score=float(res.mean()) if res.numel() else None,
                median_score=float(res.median()) if res.numel() else None,
                q_p10=float(torch.quantile(q, 0.1)), q_p50=float(torch.quantile(q, 0.5)),
                q_p90=float(torch.quantile(q, 0.9)),
                camera_height_u=camera_height(d.to(dev), torch.as_tensor(K, dtype=torch.float64, device=dev), a, b),
                scale_rise=rise, scale_identifiable=bool(rise >= SCALE_RISE_MIN),
                scale_profile=[float(x) if np.isfinite(x) else None for x in profile], gate=GATE_SCORE)
