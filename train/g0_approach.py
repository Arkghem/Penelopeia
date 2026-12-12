#!/usr/bin/env python3
"""Does a label follow the camera's approach? For the rollouts where the video walks up to something
dark against a bright sky (the lake's tree), per latent frame: how much of the picture that thing fills
and how far the label says it is. An object the camera walks up to fills more and more of the picture,
so its label has to come nearer; a label that stays put while the picture's thing grows is not
measuring distance. The mask is a crude one, dark pixels in the upper rows; --mask-image writes one
frame's cells out to look at. No GPU (the labels are on disk):

    python train/g0_approach.py --recording '~/d1/recordings/lake_forward_s101' --rollout 1 --tag _metric \\
        --out ~/d1/approach_lake.json --mask-image ~/d1/approach_lake_mask.png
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


def frame_path(rec, c, k):
    return rec.dir / "frames" / f"chunk_{c:06d}_f{4 * k:02d}.jpg"


def dark_cells(rec, c, k, dark, rows, cell_dark):
    """The frame's dark pixels (darker than `dark`, in the upper `rows` of the picture) and the latent
    grid's cells [lat_h, lat_w] where at least `cell_dark` of the pixels are: the picture's thing and
    where the label is read for it."""
    img = cv2.imread(str(frame_path(rec, c, k)), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(frame_path(rec, c, k))
    dark_px = img < dark
    dark_px[int(rows * img.shape[0]):] = False
    mask = cv2.resize(dark_px.astype(np.float32), (rec.lat_w, rec.lat_h), interpolation=cv2.INTER_AREA) >= cell_dark
    return dark_px, mask


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--recording", required=True)
    p.add_argument("--rollout", type=int, default=1)
    p.add_argument("--tag", default="_metric", help="the label set: depth<tag>/, _metric is in metres")
    p.add_argument("--dark", type=float, default=70.0, help="grey level below which a pixel is the thing, 0 to 255")
    p.add_argument("--rows", type=float, default=0.6, help="of the rows above this fraction of the height only")
    p.add_argument("--cell-dark", type=float, default=0.25, help="a cell is the thing's when this much of it is dark")
    p.add_argument("--every", type=int, default=4, help="write every n-th latent frame")
    p.add_argument("--out", required=True)
    p.add_argument("--mask-image", default=None, help="write the cells of the last written frame here")
    args = p.parse_args(argv)

    rec = dataset.Recording(Path(args.recording).expanduser(), depth_tag=args.tag)
    entry = next((e for e in rec.rollouts("raw") if e["rollout"] == args.rollout), None)
    if entry is None:
        sys.exit(f"no usable rollout {args.rollout} in {rec.dir}")
    metres = args.tag == "_metric"
    rel = np.concatenate([rec.poses[c] for c in entry["chunks"]])              # one pose per latent frame
    travel = np.concatenate([[0.0], np.cumsum(np.linalg.norm(rel[1:, :3, 3], axis=1))])
    frames, mask_img, latents = [], None, 0
    for c in entry["chunks"]:
        d = np.load(rec._depth(c))
        for k in range(rec.chunk):
            if latents % args.every == 0:
                dark_px, mask = dark_cells(rec, c, k, args.dark, args.rows, args.cell_dark)
                if mask.any():
                    depth = 1.0 / d[k][mask] if metres else d[k][mask]
                    row = dict(latent=latents, chunk=c, travel_u=round(float(travel[latents]), 3),
                               area=round(float(dark_px.mean()), 4), cells=int(mask.sum()),
                               label_near=round(float(np.quantile(depth, 0.1)), 3),
                               label_median=round(float(np.median(depth)), 3),
                               label_far=round(float(np.quantile(depth, 0.9)), 3))
                    frames.append(row)
                    print(f"latent {row['latent']:3d} chunk {c} travel {row['travel_u']:6.2f} u: the dark thing "
                          f"is {100 * row['area']:4.1f} % of the pixels ({row['cells']} cells), label median "
                          f"{row['label_median']} ({'m' if metres else 'relative depth'})", flush=True)
                    if args.mask_image:
                        small = cv2.resize(cv2.imread(str(frame_path(rec, c, k)), cv2.IMREAD_GRAYSCALE),
                                           (rec.lat_w, rec.lat_h), interpolation=cv2.INTER_AREA)
                        mask_img = np.stack([small, small, np.where(mask, 255, 0).astype(np.uint8)], axis=-1)
            latents += 1
    if not frames:
        sys.exit("nothing darker than --dark in those rows")
    first, last = frames[0], frames[-1]
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        what="how much of the picture a dark thing against the sky is, and how far the label says it is",
        recording=rec.dir.name, rollout=args.rollout, tag=args.tag, dark=args.dark, rows=args.rows,
        cell_dark=args.cell_dark, unit="m" if metres else "relative depth (1 / the estimator's disparity)",
        frames=frames, area_ratio=round(last["area"] / first["area"], 3),
        label_ratio=round(last["label_median"] / first["label_median"], 3), travel_u=last["travel_u"]), indent=1))
    if args.mask_image:
        cv2.imwrite(str(Path(args.mask_image).expanduser()), mask_img[:, :, ::-1])
    print(f"APPROACH {rec.dir.name} rollout {args.rollout}: from latent {first['latent']} to {last['latent']} "
          f"(travel {first['travel_u']} to {last['travel_u']} u) the dark thing is {100 * first['area']:.1f} then "
          f"{100 * last['area']:.1f} % of the pixels (x{last['area'] / first['area']:.2f}), the label's median goes "
          f"{first['label_median']} then {last['label_median']} (x{last['label_median'] / first['label_median']:.2f})",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
