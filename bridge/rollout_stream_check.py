#!/usr/bin/env python3
"""Measure, on the real encoder, the one thing the engine patch assumes (bridge/engine_patches/rollout_stream.patch).

The stock generate() encodes the whole rollout to condition on the start image: the image, then F - 1 black
frames. The patch encodes 4 * anchor + 1 frames and gives every chunk after the anchor the last latent of
that short clip. That equals the stock conditioning only if, in the real encoder, a latent frame depends on
the frames before it and a few after it rather than on the whole clip (so the short clip's first frames are
the long clip's), and the black frames' latents settle within the anchor. This measures both on a stock-length
rollout and reports, per anchor, the largest difference over all latent frames.

Runs on the GPU machine, inside the engine's virtual environment, with the patch applied:

    . ~/lingbot-world-v2-realtime/.venv/bin/activate
    python bridge/rollout_stream_check.py --out ~/g1/r1_check.json

Writes the numbers to --out as JSON and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--out", required=True, help="where to write the numbers (JSON)")
    p.add_argument("--scene", default="lake", help="one of the engine's example scenes")
    p.add_argument("--frames", type=int, default=349, help="frames of the stock encode (a 361-frame rollout is 349)")
    p.add_argument("--anchors", default="25,29,30,31,33", help="anchor lengths (latent frames) to measure")
    p.add_argument("--preset", choices=("fast", "exact"), default="fast")
    args = p.parse_args(argv)

    from lingbot import cli  # the engine repository, installed editable

    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(cli.REPO, ".inductor_cache"))
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
    scene = os.path.join(cli.REPO, cli.SCENES[args.scene])

    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image
    from lingbot.pipelines import lingbot_world as pipeline
    from lingbot.play.live import build_pipe, output_size

    if not hasattr(pipeline.LingBotWorldPipeline, "_encode_start_short"):
        sys.exit("rollout_stream_check: the engine patch is not applied (bash bridge/apply_engine_patch.sh)")

    img = Image.open(os.path.join(scene, "image.jpg")).convert("RGB")
    width, height = output_size(*img.size)
    t0 = time.monotonic()
    pipe = build_pipe(os.path.join(cli.REPO, cli.CKPT_DIR), os.path.join(cli.REPO, cli.ASSETS_DIR), preset=args.preset)
    build_s = time.monotonic() - t0
    device = pipe.device
    x = TF.to_tensor(img).sub_(0.5).div_(0.5).to(device)   # generate()'s own first step

    def encode(frames):
        """generate()'s stock conditioning encode, timed, with the peak allocation it causes."""
        torch.cuda.synchronize()
        before = int(torch.cuda.memory_allocated() / 2**20)
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        clip = torch.concat([
            torch.nn.functional.interpolate(x[None].cpu(), size=(height, width), mode='bicubic').transpose(0, 1),
            torch.zeros(3, frames - 1, height, width)
        ], dim=1).to(device)
        t_moved = time.monotonic()
        y = pipe.vae.encode([clip])[0]
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated() / 2**20)
        info = dict(frames=frames, latents=int(y.shape[1]), clip_to_device_s=round(t_moved - t, 3),
                    encode_s=round(time.monotonic() - t_moved, 3), alloc_before_mb=before, peak_alloc_mb=peak,
                    cost_mb=peak - before, peak_reserved_mb=int(torch.cuda.max_memory_reserved() / 2**20))
        return y.detach().float().cpu(), info

    y_full, full = encode(args.frames)
    torch.cuda.empty_cache()
    n = y_full.shape[1]

    def gap(a, b):
        return float((a - b).abs().max())

    result = dict(
        scene=args.scene, width=width, height=height, preset=args.preset, build_s=round(build_s, 1),
        gpu=torch.cuda.get_device_name(0), stock_encode=full, y_absmax=gap(y_full, torch.zeros_like(y_full)),
        # how far each latent frame is from the previous one, and from the last one: where the black frames settle
        step_to_previous=[round(gap(y_full[:, i], y_full[:, i - 1]), 8) for i in range(1, n)],
        gap_to_last=[round(gap(y_full[:, i], y_full[:, n - 1]), 8) for i in range(n)],
        anchors=[])

    for anchor in [int(a) for a in args.anchors.split(",")]:
        torch.cuda.empty_cache()
        pipe._y_stream_cache = None
        torch.cuda.synchronize()
        before = int(torch.cuda.memory_allocated() / 2**20)
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        try:
            y_short = pipe._encode_start_short(x, anchor, height, width)
        except RuntimeError as e:
            result["anchors"].append(dict(anchor=anchor, refused=str(e)))
            print(f"anchor {anchor}: refused ({e})")
            continue
        torch.cuda.synchronize()
        short_s = time.monotonic() - t
        peak_mb = int(torch.cuda.max_memory_allocated() / 2**20)
        y_short = y_short.detach().float().cpu()
        y_ext = torch.concat([y_short, y_short[:, -1:].expand(-1, n - anchor, -1, -1)], dim=1)
        diff = [gap(y_ext[:, i], y_full[:, i]) for i in range(n)]
        row = dict(anchor=anchor, short_frames=4 * anchor + 1, short_s=round(short_s, 3), alloc_before_mb=before,
                   peak_alloc_mb=peak_mb, cost_mb=peak_mb - before,
                   max_abs=max(diff), max_abs_before_anchor=max(diff[:anchor - 1]),
                   max_abs_from_anchor=max(diff[anchor - 1:]), per_frame=[round(d, 8) for d in diff])
        result["anchors"].append(row)
        print(f"anchor {anchor}: {row['short_frames']} frames, max |short - stock| {row['max_abs']:.3g} "
              f"(before the anchor {row['max_abs_before_anchor']:.3g}, from it {row['max_abs_from_anchor']:.3g}); "
              f"{row['short_s']:.2f} s, {row['cost_mb']} MB more allocated at the peak")

    print(f"stock encode of {full['frames']} frames: {full['encode_s']:.2f} s, {full['cost_mb']} MB more allocated "
          f"at the peak; |y| at most {result['y_absmax']:.3g}; the pipeline took {build_s:.0f} s to build")
    os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(args.out))), exist_ok=True)
    with open(os.path.expanduser(args.out), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
