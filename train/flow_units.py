#!/usr/bin/env python3
"""The unit of depth from the motion of the picture: dense optical flow between the recorded frames
against the flow that the poses and a depth map predict. The depth-map warping of train/depth_units.py
could not read the scale on the lake (a scale 2.5 times off cost one per cent of its score, 2026-12-12):
on a smooth slope a depth map hardly changes over a cell, so any landing point agrees. Motion does not
have that problem: the flow of the ground under a forward step is proportional to the inverse depth,
every pixel of it, smooth or not.

u is the engine's translation unit (lingbot/play/control.py, make_pose_provider): 1.0 per latent frame
at full speed, 0.5 walking. The recorded relative pose is the planner's delta (camera k in camera
k-1's frame; depth_units.chain and .between turn the rollout's into x_j = R x_i + t). With the labels
d of an estimator the flow of frame i's pixel p into frame j = i + gap is predicted from q = a * d + b
(inverse depth in 1/u):

    X_j = R_ij (K^-1 p) / q + t_ij          p_j = K X_j / z_j          predicted flow: p_j - p

and compared with what OpenCV's DIS flow measures, on the pixels where that is trusted (its
forward-backward error is small) and where the estimator's content is the near half. The score is the
mean flow error with the worst 30 per cent left out, as a fraction of the motion there is to explain.
On a ground made here (train/g0_selfcheck.py; data/metrics/2026-12-12_D1_g0/synthetic.json) the flow is
wrong by 0.2 to 0.45 px between 1 and 7 px of motion and collapses beyond 8, and under 1 px a perfect
picture fails the gate: so the pairs are neighbouring latents at a quarter resolution, and a reading
whose motion is under 1 px or over 7 is the instrument's, not the scene's.
(a, b) is searched on a grid and polished (Nelder-Mead). b stays at 0 (the default; --free-offset fits
it): a metric estimator's (pseudo_depth.py --units meters --tag _metric) zero is its own, a is metres
per u; the relative model's zero is the sky (its raw disparity is 0 there), so b is 0 for it too. Left
free, b absorbs the flow's noise floor (about 0.35 px of motion where there is none) by putting the far
content nearer, and the fit lands on a depth map about twice as flat as the truth (test_flow_units.py).

The gate is G0 of docs/深度条件训练方案.md: the score at most GATE_SCORE, and at most CONTROL_RATIO of
the same fit on a control, the flow between frame i and the far end of the rollout.

The rollouts that only turn (the lookback route standing and looking back) get a second number: the
factor rot_scale by which the video's rotation is smaller or larger than the commanded one, and
rot_score, the fraction of that motion left unexplained at that factor. 1.0 is "45 degrees a second is
45 degrees a second"; negative would be "the other way".

    python train/flow_units.py --recording '~/d1/recordings/*' --tag _metric   # metres per u
    python train/flow_units.py --recording '~/d1/recordings/*'                  # the relative estimator

Writes gauge_flow<tag>.json next to session.json: one entry per rollout and the pooled a (the median
over the rollouts that pass the gate). The frames are the ones that end each latent (0, 4, 8, 12 of a
chunk, train/pseudo_depth.py); the flow of the translating pairs is computed at --scale (a quarter, by
default) resolution, that of the turning pairs at TURN_SCALE (an eighth: a turn is 11 degrees a latent
frame).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cv2  # noqa: E402

from depth_units import SCALE_RISE_MIN, SCALE_STEPS, SKY, TRIM, between, camera_height, chain, sample  # noqa: E402

SCALE = 0.25                        # the resolution the translating pairs' flow is computed at: there the
                                    # near content of a walk moves 4 to 6 px between neighbouring latents in
                                    # the wall and stonehenge, inside what the flow gets right (the module)
TURN_SCALE = 0.125                  # ... and the turning pairs' (see the module)
PRESET = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
FINEST = 1                          # DIS's finest scale: 1 was the most accurate of 1, 2, 3 on the
                                    # synthetic ground at both 4 and 12 px of motion (2026-12-12)
GATE_SCORE = 0.15                   # G0: at most this fraction of the motion may be left unexplained
CONTROL_RATIO = 0.5                 # ... and at most this fraction of the control's
Q_NEAR = (0.001, 5.0)               # the fence: the near content (the estimator's 90th percentile) is worth
                                    # this in 1/u
RHOS = (-0.9, 3.0)                  # the grid's other axis: how much of that is the offset, b / (a * d_90)
FLOOR_QUANTILE = 0.25               # the estimator's lowest quarter is sky or nearly so: not content
NEAR_QUANTILE = 0.5                 # ... of the content above the floor, the nearer half is used
MIN_PIXELS = 4000                   # fewer trusted pixels than this in all pairs: no score
MIN_TRAVEL = 0.25                   # u between the frames of a pair (walking is 0.5 a latent frame)
MIN_TURN_DEG = 2.0                  # a turning pair: at least this much rotation and no translation
CONSISTENCY = (1.0, 0.05)           # a pixel's flow is trusted when the backward flow at its landing
                                    # point disagrees by less than 1 px + 5 per cent of the flow
ROT_STEPS = tuple(round(float(s), 3) for s in np.linspace(0.0, 2.0, 21))   # the grid of rot_scale


def optical_flow(a: np.ndarray, b: np.ndarray) -> torch.Tensor:
    """Flow of image a into image b (both one channel, 8-bit values, the same size): [2, h, w], (dx, dy)
    in pixels of these images, so that a(p) is b(p + flow(p))."""
    dis = cv2.DISOpticalFlow_create(PRESET)
    dis.setFinestScale(FINEST)
    dis.setUseSpatialPropagation(True)
    f = dis.calc(np.ascontiguousarray(a, dtype=np.uint8), np.ascontiguousarray(b, dtype=np.uint8), None)
    return torch.from_numpy(f).permute(2, 0, 1).to(torch.float64)


def rotvec_scale(R: torch.Tensor, s: float) -> torch.Tensor:
    """The rotation R with its angle multiplied by s, about the same axis (Rodrigues)."""
    theta = float(torch.arccos(((torch.trace(R) - 1.0) / 2.0).clamp(-1.0, 1.0)))
    if theta < 1e-9:
        return R.clone()
    axis = torch.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * float(np.sin(theta)))
    kx, ky, kz = axis.tolist()                    # the unit axis
    phi = s * theta
    c, S = float(np.cos(phi)), float(np.sin(phi))
    c1 = 1.0 - c
    return torch.tensor([[c + kx * kx * c1, kx * ky * c1 - kz * S, kx * kz * c1 + ky * S],
                         [ky * kx * c1 + kz * S, c + ky * ky * c1, ky * kz * c1 - kx * S],
                         [kz * kx * c1 - ky * S, kz * ky * c1 + kx * S, c + kz * kz * c1]],
                        dtype=R.dtype, device=R.device)


def turn_deg(R: torch.Tensor) -> float:
    return float(torch.rad2deg(torch.arccos(((torch.trace(R) - 1.0) / 2.0).clamp(-1.0, 1.0))))


class FlowPairs:
    """The frame pairs of a rollout: the measured flows, and what does not depend on (a, b)."""

    def __init__(self, images, rel, d, K, gaps=(1, 2), stride=2, min_travel=MIN_TRAVEL, max_pairs=48,
                 device=None):
        """images: [n, h, w], one channel, 8-bit values; rel: [n, 4, 4] relative poses in u; d: [n, lat_h,
        lat_w] the estimator's inverse depth; K: fx fy cx cy in pixels of these images. Pairs (i, i + gap)
        every `stride` frames whose camera moved at least `min_travel` u, the longer gaps first up to
        max_pairs; and, apart, the pairs that only turn (min_travel of inf makes a pairs object for
        those alone)."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        n, h, w = images.shape
        self.h, self.w, self.n = h, w, n
        d = torch.as_tensor(d, dtype=torch.float64, device=self.device)
        rel = torch.as_tensor(rel, dtype=torch.float64, device=self.device)
        self.fx, self.fy, self.cx, self.cy = (float(k) for k in torch.as_tensor(K, dtype=torch.float64).tolist())
        v = torch.arange(h, dtype=torch.float64, device=self.device) + 0.5
        u = torch.arange(w, dtype=torch.float64, device=self.device) + 0.5
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        self.p = torch.stack([uu, vv])                                        # [2, h, w] pixel positions
        self.rays = torch.stack([(uu - self.cx) / self.fx, (vv - self.cy) / self.fy, torch.ones_like(uu)])
        absolute = chain(rel)
        self.spread = float(torch.quantile(d, 0.9) - torch.quantile(d, 0.1))
        floor = float(torch.quantile(d, FLOOR_QUANTILE))
        above = d[d > floor]
        self.d_near = float(torch.quantile(above, NEAR_QUANTILE)) if above.numel() else floor
        self.d_anchor = float(torch.quantile(d, 0.9))
        items, turns = [], []
        for gap in sorted(gaps, reverse=True):
            for i in range(0, n - gap, stride):
                R, t = between(absolute, i, i + gap)
                travel = float(t.norm())
                if travel >= min_travel:
                    items.append(dict(i=i, j=i + gap, gap=gap, R=R, t=t, travel=travel, turn=turn_deg(R)))
                elif turn_deg(R) >= MIN_TURN_DEG and travel < 0.1 * MIN_TRAVEL:
                    turns.append(dict(i=i, j=i + gap, gap=gap, R=R, t=t, travel=travel, turn=turn_deg(R)))
            if len(items) >= max_pairs and len(turns) >= max_pairs:
                break
        self.items, self.turns = items[:max_pairs], turns[:max_pairs]
        self.travel = max((p["travel"] for p in self.items), default=0.0)
        self.turn = max((p["turn"] for p in self.turns), default=0.0)
        self._frames = images.numpy() if torch.is_tensor(images) else np.asarray(images)
        self._flows = {}
        for it in self.items + self.turns:
            it["di"] = d[it["i"]]
            it["near"] = self._mask(it["di"] >= self.d_near)                # the near half, at this resolution
            it["f"], it["trusted"] = self.measured(it)                       # the flow of the pair
            if it in self.items:                                             # ... and of the control pairing
                it["fc"], it["trusted_c"] = self.measured(it, control=True)

    def _mask(self, latent_mask: torch.Tensor) -> torch.Tensor:
        """A boolean map of the latent grid at this resolution, true where the whole neighbourhood is."""
        return F.interpolate(latent_mask.to(torch.float64)[None, None], size=(self.h, self.w), mode="bilinear",
                             align_corners=False)[0, 0] > 0.999

    def _flow(self, a: int, b: int) -> torch.Tensor:
        if (a, b) not in self._flows:
            self._flows[(a, b)] = optical_flow(self._frames[a], self._frames[b]).to(self.device)
        return self._flows[(a, b)]

    def measured(self, it: dict, control=False) -> tuple:
        """The measured flow of a pair [2, h, w] and the mask of the pixels where it is trusted: it lands
        inside frame j, and the backward flow at the landing point leads back to within CONSISTENCY."""
        j = self.n - 1 - it["j"] if control else it["j"]
        f, back = self._flow(it["i"], j), self._flow(j, it["i"])
        x, y = self.p[0] + f[0], self.p[1] + f[1]
        err = torch.stack([f[0] + sample(back[0], x, y), f[1] + sample(back[1], x, y)]).norm(dim=0)
        inside = (x >= 0) & (x <= self.w - 1) & (y >= 0) & (y <= self.h - 1)
        return f, inside & (err <= CONSISTENCY[0] + CONSISTENCY[1] * f.norm(dim=0))

    def predicted(self, it: dict, a: float, b: float, R: torch.Tensor, translate=True) -> torch.Tensor:
        """The flow the poses and q = a * d + b predict for a pair, [2, h, w], NaN where it is not
        defined: the far half, points behind either camera, landing outside frame j."""
        q = F.interpolate((a * it["di"] + b)[None, None], size=(self.h, self.w), mode="bilinear",
                          align_corners=False)[0, 0]
        X = self.rays / torch.where(it["near"] & (q > SKY), q, torch.full_like(q, float("nan")))
        Xj = R @ X.reshape(3, -1)
        if translate:
            Xj = Xj + it["t"][:, None]
        z = Xj[2]
        land = torch.stack([self.fx * Xj[0] / z + self.cx, self.fy * Xj[1] / z + self.cy])
        inside = (land[0] >= 0) & (land[0] <= self.w - 1) & (land[1] >= 0) & (land[1] <= self.h - 1)
        land[:, ~inside] = float("nan")
        return land.reshape(2, self.h, self.w) - self.p

    @staticmethod
    def _trimmed(x: torch.Tensor) -> float:
        return float(torch.sort(x).values[: max(1, int(x.numel() * (1 - TRIM)))].mean())

    def motion(self) -> float:
        """The motion there is to explain: the trimmed mean speed over the trusted near pixels."""
        if not hasattr(self, "_motion"):
            mags = torch.cat([it["f"].norm(dim=0)[it["trusted"] & it["near"]] for it in self.items]) \
                if self.items else torch.zeros(0, dtype=torch.float64, device=self.device)
            self._motion = self._trimmed(mags) if mags.numel() else 0.0
        return self._motion

    def in_domain(self, a: float, b: float) -> bool:
        return a > 0 and self.spread > 0 and Q_NEAR[0] <= a * self.d_anchor + b <= Q_NEAR[1]

    def score(self, a: float, b: float, control=False) -> float:
        """The flow error of (a, b) as a fraction of the motion."""
        if not self.in_domain(a, b) or self.motion() <= 0:
            return float("inf")
        errs = []
        for it in self.items:
            pred = self.predicted(it, a, b, it["R"])
            ok = it["trusted_c" if control else "trusted"] & it["near"] & torch.isfinite(pred[0])
            err = (pred - it["fc" if control else "f"]).norm(dim=0)
            errs.append(err[ok])
        errs = torch.cat(errs) if errs else torch.zeros(0, dtype=torch.float64, device=self.device)
        if errs.numel() < MIN_PIXELS:
            return float("inf")
        return self._trimmed(errs) / self.motion()

    def turn_fit(self) -> dict:
        """On the pairs that only turn: rot_scale, the factor the video's rotation is of the commanded
        one, and rot_score, the flow left unexplained at it (a fraction of the motion)."""
        if not self.turns:
            return dict(rot_scale=None, rot_score=None, rot_score_at_1=None, n_turn_pairs=0, turn_deg=0.0)
        mags = torch.cat([it["f"].norm(dim=0)[it["trusted"]] for it in self.turns])
        motion = self._trimmed(mags) if mags.numel() else 0.0

        def error(s):
            parts = []
            for it in self.turns:
                pred = self.predicted(it, 1.0, 0.0, rotvec_scale(it["R"], s), translate=False)
                parts.append((pred - it["f"]).norm(dim=0)[it["trusted"] & it["near"] & torch.isfinite(pred[0])])
            errs = torch.cat(parts)
            return self._trimmed(errs) / motion if errs.numel() >= MIN_PIXELS and motion > 0 else float("inf")

        profile = [(error(s), s) for s in ROT_STEPS]
        best = min(profile)
        return dict(rot_scale=best[1], rot_score=best[0], rot_score_at_1=error(1.0),
                    n_turn_pairs=len(self.turns), turn_deg=self.turn)


def grid_search(pairs: FlowPairs, b_fixed=None):
    """The best of the grid: (score, a, b). With b_fixed the offset is given and only a is searched."""
    best = (float("inf"), None, None)
    rhos = [None] if b_fixed is not None else np.linspace(RHOS[0], RHOS[1], 13).tolist()
    for q_n in np.geomspace(Q_NEAR[0], Q_NEAR[1], 41).tolist():
        for rho in rhos:
            b, a = ((b_fixed, (q_n - b_fixed) / pairs.d_anchor) if rho is None
                    else (rho * q_n / (1 + rho), q_n / (pairs.d_anchor * (1 + rho))))
            if a > 0:
                sc = pairs.score(a, b)
                if sc < best[0]:
                    best = (sc, a, b)
    return best


def polish(pairs: FlowPairs, a: float, b: float, score: float, b_fixed=None):
    """Nelder-Mead on (log a, b) from the grid's best (log a alone when the offset is fixed); keeps the
    better of the two."""
    from scipy.optimize import minimize

    def unpack(x):
        return (float(np.exp(x[0])), b_fixed) if b_fixed is not None else (float(np.exp(x[0])), float(x[1]))

    def cost(x):
        s = pairs.score(*unpack(x))
        return s if np.isfinite(s) else 1e3

    x0 = [np.log(a)] if b_fixed is not None else [np.log(a), b]
    r = minimize(cost, np.array(x0), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=200))
    a2, b2 = unpack(r.x)
    if r.fun < score and a2 > 0:
        return float(r.fun), a2, b2
    return score, a, b


def fit(images, rel, d, K, b_fixed=None, turns=None, **kwargs) -> dict:
    """(a, b) for one rollout of frames; see the module. Refuses a rollout whose camera does not move.
    `turns`: a FlowPairs for the pairs that only turn (at TURN_SCALE), when there are any."""
    if torch.as_tensor(rel).shape[0] < 2:
        raise ValueError("a rollout needs at least two frames")
    pairs = FlowPairs(images, rel, d, K, **kwargs)
    if not pairs.items:
        raise ValueError(f"no frame pair with a camera translation of {MIN_TRAVEL} u or more "
                         f"(largest travel {pairs.travel:.3g} u): motion has no scale without translation")
    score, a, b = grid_search(pairs, b_fixed)
    if a is None:                       # nothing on the grid scored
        raise ValueError("no scale fits: the depth and the motion do not agree at any scale")
    score, a, b = polish(pairs, a, b, score, b_fixed)
    score, a, b = float(score), float(a), float(b)
    if not np.isfinite(score):
        raise ValueError("no (a, b) fits: the depth and the motion do not agree at any scale")
    mid = SCALE_STEPS.index(1.0)
    profile = [pairs.score(a * s, b_fixed if b_fixed is not None else b * s) for s in SCALE_STEPS]
    control = float(pairs.score(a, b, control=True))
    dev = pairs.device
    d = torch.as_tensor(d, dtype=torch.float64, device=dev)
    q = (a * d + b).clamp_min(0)
    rise = float(min(profile[mid - 1], profile[mid + 1]) - profile[mid])
    return dict(a=a, b=b, score=score, control=control, motion_px=pairs.motion(),
                ok=bool(score <= GATE_SCORE and score <= CONTROL_RATIO * control), n_pairs=len(pairs.items),
                travel_u=pairs.travel, b_fixed=b_fixed,
                q_p10=float(torch.quantile(q, 0.1)), q_p50=float(torch.quantile(q, 0.5)),
                q_p90=float(torch.quantile(q, 0.9)),
                camera_height_u=camera_height(d, torch.as_tensor(K, dtype=torch.float64, device=dev), a, b),
                scale_rise=rise, scale_identifiable=bool(rise >= SCALE_RISE_MIN),
                scale_profile=[float(x) if np.isfinite(x) else None for x in profile], gate=GATE_SCORE,
                **(turns or pairs).turn_fit() if turns or pairs.turns else dict(rot_scale=None, rot_score=None,
                                                                                rot_score_at_1=None,
                                                                                n_turn_pairs=0, turn_deg=0.0))


def frames_of(rec, entry, scale=SCALE) -> np.ndarray:
    """[n, h, w] float32: the frame that ends each latent of the rollout's chunks, grey, at `scale`."""
    out = []
    for c in entry["chunks"]:
        for k in range(rec.chunk):
            path = rec.dir / "frames" / f"chunk_{c:06d}_f{4 * k:02d}.jpg"
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(path)
            out.append(cv2.resize(img, (int(round(rec.width * scale)), int(round(rec.height * scale))),
                                  interpolation=cv2.INTER_AREA))
    return np.stack(out).astype(np.float32)


def calibrate(rec_dir, b_fixed=None, device=None, verbose=True, tag="", scale=SCALE, **kwargs) -> dict:
    """gauge_flow<tag>.json in the recording directory: one entry per rollout, and the pooled a (the
    median over the rollouts that pass the gate)."""
    import dataset
    rec = dataset.Recording(Path(rec_dir).expanduser(), depth_tag=tag)
    K = rec.ks(torch.device("cpu"))[0] * scale
    out = {}
    for entry in rec.rollouts("raw"):
        r = entry["rollout"]
        t0 = time.monotonic()
        try:
            rel = torch.from_numpy(np.concatenate([rec.poses[c] for c in entry["chunks"]]))
            d = torch.from_numpy(np.concatenate([np.load(rec._depth(c)) for c in entry["chunks"]], axis=0))
            turns = None
            if any(float(torch.linalg.norm(p[:3, 3])) < 0.1 * MIN_TRAVEL and turn_deg(p[:3, :3]) >= MIN_TURN_DEG
                   for p in rel[1:]):                      # standing and looking: calibrate the turn apart
                turns = FlowPairs(frames_of(rec, entry, TURN_SCALE), rel, d, K * TURN_SCALE / scale, gaps=(1,),
                                  stride=1, min_travel=float("inf"), device=device)
            out[str(r)] = dict(fit(frames_of(rec, entry, scale), rel, d, K, b_fixed, turns=turns, device=device,
                                   **kwargs), chunks=len(entry["chunks"]))
        except (ValueError, FileNotFoundError) as e:
            out[str(r)] = dict(ok=False, error=str(e), chunks=len(entry["chunks"]))
        if verbose:
            g = out[str(r)]
            turn = f"turn x{g['rot_scale']} ({g['rot_score']:.3f} of {g['turn_deg']:.1f} deg)" \
                if g.get("rot_scale") is not None else ""
            print(f"{rec.dir.name} rollout {r}: " + (f"a={g['a']:.4g} b={g['b']:.4g} score {g['score']:.3f} "
                                                     f"(control {g['control']:.3f}, motion {g['motion_px']:.1f} px) "
                                                     f"rise {g['scale_rise']:.3f} height {g['camera_height_u']:.3g} u {turn}"
                                                     if "a" in g else "refused: " + g["error"])
                  + f"  ({time.monotonic() - t0:.1f} s)", flush=True)
    ok = [v["a"] for v in out.values() if v.get("ok")]
    gauge = dict(format=1, method="flow (train/flow_units.py)", unit="u: the engine's translation unit, 1.0 "
                 "per latent frame at full speed (Shift + W), 0.5 walking",
                 model="q = a * d + b, q inverse depth in 1/u, d " + (f"depth{tag}" if tag else "depth") +
                       "/chunk_NNNNNN.npy", b_fixed=b_fixed, scale=scale, gate_score=GATE_SCORE,
                 control_ratio=CONTROL_RATIO, turn_scale=TURN_SCALE, flow="OpenCV DIS, preset medium, finest "
                 f"scale {FINEST}", rollouts=out,
                 pooled=dict(a=float(np.median(ok)) if ok else None, n=len(ok)))
    (rec.dir / f"gauge_flow{tag}.json").write_text(json.dumps(gauge, indent=1))
    if verbose:
        print(f"{rec.dir.name}: {len(ok)} of {len(out)} rollouts pass the gate"
              + (f", median a = {gauge['pooled']['a']:.4g}" if ok else ""), flush=True)
    return gauge


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--recording", nargs="+", required=True, help="recordings (directories or globs)")
    p.add_argument("--gaps", type=int, nargs="+", default=[1, 2], help="frame gaps of the pairs")
    p.add_argument("--device", default=None)
    p.add_argument("--scale", type=float, default=SCALE, help="resolution of the translating pairs' flow")
    p.add_argument("--tag", default="", help="labels in depth<tag>/ (pseudo_depth.py --tag), gauge_flow<tag>.json")
    p.add_argument("--free-offset", action="store_true",
                   help="fit the offset too (default: 0, which both estimators' zeros are; see the module)")
    args = p.parse_args(argv)
    import dataset
    paths = dataset.recording_paths(args.recording)
    if not paths:
        sys.exit(f"no recording under {args.recording}")
    for path in paths:
        if not (path / f"depth{args.tag}").is_dir():
            print(f"{path.name}: no labels in depth{args.tag}/ (train/pseudo_depth.py first)", flush=True)
            continue
        calibrate(path, b_fixed=None if args.free_offset else 0.0, device=args.device, tag=args.tag,
                  gaps=tuple(args.gaps), scale=args.scale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
