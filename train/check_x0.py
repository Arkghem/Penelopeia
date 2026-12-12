#!/usr/bin/env python3
"""G1, first check: the latents a recording saved are the ones the engine decoded. Each chunk's x0 is
decoded again with the engine's chunked decoder, in rollout order from the first (the decoder is causal
in time: it keeps a state across latents), and the frames are compared with the JPEG frames the recorder
wrote from the engine's own decode.

    python train/check_x0.py --recording ~/d1/smoke/lake_forward --out ~/d1/smoke/x0_check.json

The two decodes should agree to the JPEG's rounding (quality 90 costs a few levels). A wrong step (a
latent from another denoising step, a chunk shifted by one) costs many levels everywhere. Runs on the
pod, one GPU: the VAE alone, not the DiT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio of two uint8 images in dB; inf when they are the same."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def to_uint8(frames: torch.Tensor) -> np.ndarray:
    """[3, F, H, W] float in [-1, 1] -> [F, H, W, 3] uint8 with the recorder's rounding
    (lingbot.play.live.to_uint8_hWC)."""
    return ((frames.permute(1, 2, 3, 0).double() + 1) * 127.5).round_().clamp_(0, 255).to(torch.uint8).numpy()


def frame_indices(latent: int, first_of_rollout: bool) -> list[int]:
    """The frame indices a chunk's latent `latent` decodes to. The first chunk of a rollout has 13 frames
    (its first latent is the start image and gives one frame), every other one 16."""
    if first_of_rollout:
        return [0] if latent == 0 else list(range(1 + 4 * (latent - 1), 5 + 4 * (latent - 1)))
    return list(range(4 * latent, 4 * latent + 4))


def frames_of(chunk: int, latent: int, first_of_rollout: bool, recording_dir: Path):
    """The recorded JPEG frames of one latent, [F, H, W, 3] uint8; None if a file is missing."""
    out = []
    for idx in frame_indices(latent, first_of_rollout):
        path = recording_dir / "frames" / f"chunk_{chunk:06d}_f{idx:02d}.jpg"
        if not path.is_file():
            return None
        out.append(np.asarray(Image.open(path).convert("RGB")))
    return np.stack(out)


def compare_chunk(x0: torch.Tensor, decoder, recording_dir: Path, chunk: int, first_of_rollout: bool,
                  device, dtype, state):
    """Decode one chunk's latents in order, keeping the decoder's state, and compare with the JPEGs.
    Returns (one row per latent, the decoder's state)."""
    rows = []
    for i in range(x0.shape[1]):
        frames, state = decoder.decode_step(x0[:, i:i + 1].to(device=device, dtype=dtype), state)
        mine = to_uint8(frames.float().cpu())
        theirs = frames_of(chunk, i, first_of_rollout, recording_dir)
        if theirs is None:
            rows.append(dict(latent=i, frames=int(mine.shape[0]), psnr_db=None, max_diff=None))
            continue
        if theirs.shape != mine.shape:
            sys.exit(f"chunk {chunk} latent {i}: decoded {mine.shape}, recorded {theirs.shape}")
        diff = np.abs(mine.astype(np.int16) - theirs.astype(np.int16))
        rows.append(dict(latent=i, frames=int(mine.shape[0]), psnr_db=round(psnr(mine, theirs), 2),
                         max_diff=int(diff.max()), mean_diff=round(float(diff.mean()), 3)))
    return rows, state


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--recording", required=True)
    p.add_argument("--rollout", type=int, default=0)
    p.add_argument("--max-chunks", type=int, default=0, help="0: every chunk of the rollout")
    p.add_argument("--out", default=None, help="write the rows to this JSON file")
    args = p.parse_args(argv)

    import dataset
    from train_adapter import engine_dirs, paper_env

    paper_env()
    from lingbot.models.lingbot_world.vae import FusedDecoder
    from lingbot.pipelines.lingbot_world import _resolve_asset_path
    from lingbot.registry import DEFAULT_MODEL, MODELS
    from wan.configs import WAN_CONFIGS
    from wan.modules.vae2_1 import Wan2_1_VAE

    rec = dataset.Recording(args.recording)
    entry = next((e for e in rec.rollouts("none") if e["rollout"] == args.rollout), None)
    if entry is None:
        sys.exit(f"no complete rollout {args.rollout} in {rec.dir}")
    chunks = entry["chunks"][:args.max_chunks] if args.max_chunks else entry["chunks"]

    device = torch.device("cuda", 0)
    ckpt_dir, assets_dir = engine_dirs()
    cfg = WAN_CONFIGS[MODELS[DEFAULT_MODEL]["task"]]
    vae = Wan2_1_VAE(vae_pth=_resolve_asset_path(cfg.vae_checkpoint, ckpt_dir, assets_dir),
                     dtype=torch.float, device=device)
    decoder = FusedDecoder(vae, compile_mode=None)               # the paper's decoder, not compiled

    dtype = torch.bfloat16                     # the engine's x0 is bf16; the float16 file holds it exactly
    rows, state, psnrs = [], None, []
    for c in chunks:
        x0 = torch.from_numpy(np.load(rec._latents(c)))
        part, state = compare_chunk(x0, decoder, rec.dir, c, c == chunks[0], device, dtype, state)
        rows += [dict(chunk=c, **r) for r in part]
        psnrs += [r["psnr_db"] for r in part if r["psnr_db"] is not None]
        print(f"chunk {c:3d}: " + "  ".join(
            "l%d %df %s" % (r["latent"], r["frames"], "-" if r["psnr_db"] is None else "%.1fdB" % r["psnr_db"])
            for r in part), flush=True)
    summary = dict(recording=str(rec.dir), rollout=args.rollout, chunks=len(chunks), latents=len(psnrs),
                   psnr_db_min=float(min(psnrs)), psnr_db_median=float(np.median(psnrs)),
                   max_diff=max(r["max_diff"] for r in rows if r["max_diff"] is not None))
    print("X0CHECK " + json.dumps(summary), flush=True)
    if args.out:
        Path(args.out).expanduser().write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
