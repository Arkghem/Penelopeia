#!/usr/bin/env python3
"""How far parts of the picture move between two frames, by template matching (normalised correlation of a
patch of the first frame looked for in the second): no smoothness prior, so it is the check on what the
optical flow says about the water in the lake (train/flow_units.py, DIS). The patches: the ground under
the camera (three along the bottom), the far background (the sky, and the middle of the horizon), and the
dark thing against the sky, placed where its dark pixels are. Per pair of frames the shift of each patch
in pixels of the frame. CPU:

    python train/g0_patches.py --recording '~/d1/recordings/lake_forward_s101' --rollout 1 \\
        --pairs 8,24,40 --out ~/d1/patches_lake.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cv2  # noqa: E402

import dataset  # noqa: E402
from g0_approach import dark_cells, frame_path  # noqa: E402

PATCHES = dict(ground_left=(0.12, 0.90), ground_centre=(0.50, 0.90), ground_right=(0.88, 0.90),
               horizon=(0.30, 0.50), sky=(0.20, 0.15))
PW, PH, SEARCH = 96, 48, 48


def load(rec, latent):
    """The grey frame that ends latent `latent` of the rollout (entry: its chunks)."""
    c = rec.entry["chunks"][latent // rec.chunk]
    return cv2.imread(str(frame_path(rec, c, latent % rec.chunk)), cv2.IMREAD_GRAYSCALE)


def match(a, b, x0, y0, pw=PW, ph=PH, search=SEARCH):
    """The shift that carries the patch of a at (x0, y0) into b, with the correlation there and the best
    correlation away from it (how unambiguous the match is)."""
    H, W = a.shape
    tpl = a[y0:y0 + ph, x0:x0 + pw]
    X0, Y0 = max(0, x0 - search), max(0, y0 - search)
    win = b[Y0:min(H, y0 + ph + search), X0:min(W, x0 + pw + search)]
    r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(r)
    far = r.copy()
    cv2.circle(far, loc, 6, -1.0, -1)
    _, second, _, _ = cv2.minMaxLoc(far)
    return [loc[0] - (x0 - X0), loc[1] - (y0 - Y0)], round(float(peak), 3), round(float(second), 3)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--recording", required=True)
    p.add_argument("--rollout", type=int, default=1)
    p.add_argument("--pairs", default="8,24,40", help="latent frames: each is matched into the next latent")
    p.add_argument("--gap", type=int, default=1, help="latents between the two frames of a pair")
    p.add_argument("--tag", default="_metric")
    p.add_argument("--dark", type=float, default=70.0, help="as train/g0_approach.py: the thing against the sky")
    p.add_argument("--rows", type=float, default=0.6)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    rec = dataset.Recording(Path(args.recording).expanduser(), depth_tag=args.tag)
    rec.entry = next((e for e in rec.rollouts("raw") if e["rollout"] == args.rollout), None)
    if rec.entry is None:
        sys.exit(f"no usable rollout {args.rollout} in {rec.dir}")
    rel = np.concatenate([rec.poses[c] for c in rec.entry["chunks"]])
    ks = rec.ks("cpu")[0].tolist()
    out = []
    for latent in (int(x) for x in args.pairs.split(",")):
        a, b = load(rec, latent), load(rec, latent + args.gap)
        H, W = a.shape
        travel = float(np.linalg.norm(rel[latent + 1:latent + args.gap + 1, :3, 3], axis=1).sum())
        row = dict(latent=latent, gap=args.gap, travel_u=round(travel, 3),
                   turn_deg=round(float(np.degrees(np.arccos(np.clip((np.trace(rel[latent + args.gap][:3, :3]) - 1) / 2,
                                                                      -1, 1)))), 2), patches={})
        for name, (fx, fy) in PATCHES.items():
            x0, y0 = int(fx * W) - PW // 2, int(fy * H) - PH // 2
            shift, peak, second = match(a, b, x0, y0)
            row["patches"][name] = dict(shift=shift, peak=peak, second=second)
        dark_px = dark_cells(rec, *divmod(latent, rec.chunk), args.dark, args.rows, 0.25)[1]
        if dark_px.any():                       # the patch goes on the densest part of the dark thing
            dense = cv2.resize(dark_px.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            cy, cx = (int(v) for v in np.unravel_index(int(dense.argmax()), dense.shape))
            cx, cy = min(max(PW // 2, cx), W - PW // 2), min(max(PH // 2, cy), H - PH // 2)
            shift, peak, second = match(a, b, cx - PW // 2, cy - PH // 2)
            row["patches"]["thing"] = dict(centre=[cx, cy], cells=int(dark_px.sum()), shift=shift, peak=peak, second=second)
        out.append(row)
        print(f"latent {latent} -> {latent + args.gap} (travel {travel:.2f} u): " + "  ".join(
            f"{name} ({v['shift'][0]:+d}, {v['shift'][1]:+d}) {v['peak']:.2f}" for name, v in row["patches"].items()),
            flush=True)
    result = dict(what="shifts of patches between two frames by template matching, pixels of the frame",
                  recording=rec.dir.name, rollout=args.rollout, pairs=args.pairs, gap=args.gap,
                  intrinsics_fx_fy_cx_cy=[round(k, 2) for k in ks], patch=[PW, PH], search=SEARCH,
                  frame=[rec.width, rec.height], rows=out)
    o = Path(args.out).expanduser()
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(result, indent=1))
    print(f"PATCHES written to {o}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
