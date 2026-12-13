#!/usr/bin/env python3
"""The flow calibration (train/flow_units.py) on pictures made here, where the answer is known: the same
worlds as test_flow_units.py, with the numbers written out. What the instrument reads off a ground that
is textured, walks and turns the way the engine's poses say, is the accuracy to hold the real readings
to (data/metrics/<date>_D1_g0/synthetic.json). CPU, about half a minute:

    python train/g0_selfcheck.py --out data/metrics/2026-12-12_D1_g0/synthetic.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cv2  # noqa: E402

import depth_units  # noqa: E402
import flow_units as fu  # noqa: E402
import test_flow_units as world  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    t0 = time.monotonic()
    walks = []
    for kappa, step in ((0.5, 0.5), (1.5, 0.5), (0.25, 0.25), (0.5, 1.0)):
        img, d, rel = world.walk(kappa=kappa, step=step)
        got = fu.fit(torch.from_numpy(img), torch.from_numpy(rel), d, world.K, b_fixed=0.0, gaps=(1, 2), stride=2,
                     device="cpu")
        walks.append(dict(kappa=kappa, step=step, a=got["a"], rel_error=got["a"] / kappa - 1.0, score=got["score"],
                          control=got["control"], ok=got["ok"], motion_px=got["motion_px"],
                          camera_height_u=depth_units.camera_height(d, world.K, got["a"], 0.0, stride=world.CELL)))
        print(f"walk kappa {kappa} step {step}: a {got['a']:.4f} ({100 * (got['a'] / kappa - 1):+.1f} %), "
              f"score {got['score']:.3f}, control {got['control']:.3f}, height "
              f"{walks[-1]['camera_height_u']:.3f} u (truth {world.walk.__defaults__[3]})", flush=True)
    turns = []
    for rate in (1.0, 0.5, 0.0):
        img, d, rel = world.turn(rate=rate)
        pairs = fu.FlowPairs(torch.from_numpy(img), torch.from_numpy(rel), d, world.K, gaps=(1,), stride=1,
                             min_travel=float("inf"), device="cpu")
        got = pairs.turn_fit()
        turns.append(dict(rate=rate, rot_scale=got["rot_scale"], rot_score=got["rot_score"],
                          rot_score_at_1=got["rot_score_at_1"], n_turn_pairs=got["n_turn_pairs"]))
        print(f"turn rate {rate}: rot_scale {got['rot_scale']}, unexplained {got['rot_score']:.3f}", flush=True)
    accuracy = []
    for step in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):                  # how far the instrument reaches
        img, d, rel = world.walk(kappa=0.5, step=step)
        pairs = fu.FlowPairs(torch.from_numpy(img), torch.from_numpy(rel), d, world.K, gaps=(1,), stride=2,
                             device="cpu")
        at_truth = pairs.score(0.5, 0.0)                                # the flow error at the true scale
        got = fu.fit(torch.from_numpy(img), torch.from_numpy(rel), d, world.K, b_fixed=0.0, gaps=(1,), stride=2,
                     device="cpu")
        accuracy.append(dict(step=step, motion_px=got["motion_px"], error_px_at_truth=round(at_truth * got["motion_px"], 4),
                             a=got["a"], rel_error=got["a"] / 0.5 - 1.0, score=got["score"], ok=got["ok"]))
        print(f"motion {got['motion_px']:6.2f} px: error at the true scale {at_truth * got['motion_px']:.3f} px, "
              f"a {got['a']:.4f} ({100 * (got['a'] / 0.5 - 1):+.1f} %), score {got['score']:.3f}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        what="train/flow_units.py on the synthetic worlds of train/test_flow_units.py, CPU",
        machine=dict(system=platform.platform(), processor=platform.processor(), torch=torch.__version__,
                     opencv=cv2.__version__),
        pictures=f"{world.W}x{world.H}, fx {float(world.K[0])}", seconds=round(time.monotonic() - t0, 1),
        walks=walks, turns=turns, accuracy=accuracy), indent=1))
    print(f"SELFCHECK written to {out} in {time.monotonic() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
