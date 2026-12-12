#!/usr/bin/env python3
"""G2 on the real checkpoint: does the adapter follow a depth condition, and does it leave the picture
alone when the condition agrees with it? (docs/深度条件训练方案.md.) One GPU, a second for the decoder
if the first is full:

    python train/eval_adapter.py --recording '~/d1/recordings/stonehenge_*' --tag _metric \\
        --weight ~/d1/runs/pilot/adapter.npy --out ~/d1/eval/g2_pilot.json

A sample is one chunk of one held-out rollout, generated from noise the way the engine does it
(trainer.Trainer.generate), under the adapter as it is, with one condition or another, from the same
noise and into the same cache:

    own     the chunk's own labels (they agree with the picture the engine made for that chunk)
    zero    NO_INFORMATION: with it the adapter is the base model, whatever its weights
    wall    the own labels with a wall 2 u away over the lower 70 per cent of the rows and the middle
            half of the columns
    floor   the own labels with the lower half of the picture 20 u away
    mirror  the own labels flipped left to right
    layout  the labels of another chunk of the same rollout, 7 chunks on: a real depth layout and
            not a flat rectangle, the nearest thing here to what a client's map would send

The last latent's last frame is decoded (the engine's VAE), Depth Anything V2 Small reads its depth
(the relative model, raw disparity), box-averaged to the latent grid, and that is compared with a
condition's own inverse depth cell by cell, as a Pearson correlation rho. Per context length:

    base     rho(zero) against the own labels: how well the engine's own picture matches the labels
    follow   rho of the picture made under x against x's own inverse depth, minus the base model's
             picture's rho against that same target, x one of wall, floor, mirror, layout: does the
             picture's depth move toward the target? G2: at least +0.10 on one of them. (Until the afternoon of
             2026-12-12 this subtracted rho(zero) against the own labels, another target: with the base
             at 0.85 that made +0.15 the most any adapter could score. The base's rho against each
             target is kept as rho_zero_on.)
    keep     rho(depth(own), depth(zero)) and the PSNR between the two frames: does the adapter leave
             the picture alone when the condition agrees with it? G2: rho at least 0.9

Without --weight the adapter's columns are zero and every row is the base model's.
Writes the rows and the summary to --out as JSON and prints "G2 {...}".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pseudo_depth  # noqa: E402
from depth_adapter import ENTRIES, sequence_condition, to_latent_grid  # noqa: E402
from trainer import Trainer  # noqa: E402

PERTURBATIONS = ("wall", "floor", "mirror", "layout")
CONDITIONS = ("zero", "own") + PERTURBATIONS
LAYOUT_OFFSET = 7                         # chunks ahead of the chunk being generated, wrapped to the rollout


def perturbed(q: torch.Tensor, kind: str) -> torch.Tensor:
    """A chunk's inverse depth [F, H, W] with a target that differs from the picture."""
    _, h, w = q.shape
    out = q.clone()
    if kind == "wall":
        out[:, int(0.3 * h):, w // 4:3 * w // 4] = 0.5                 # 2 u away
    elif kind == "floor":
        out[:, h // 2:, :] = 0.05                                       # 20 u away
    elif kind == "mirror":
        out = q.flip(-1)
    else:
        raise ValueError(f"no perturbation {kind!r}")
    return out


def conditions(cond: torch.Tensor, other: torch.Tensor | None = None) -> dict:
    """cond: a chunk's own condition [4, F, H, W] -> {name: (the condition, the inverse depth it asks for)}.
    other: another chunk's inverse depth [F, H, W], the layout target; without it there is no layout row."""
    q = cond[0]
    out = dict(zero=(torch.zeros_like(cond), q), own=(cond, q))
    for kind in PERTURBATIONS:
        if kind == "layout" and other is None:
            continue
        target = other if kind == "layout" else perturbed(q, kind)
        out[kind] = (sequence_condition(target), target)
    return out


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation of two maps on the latent grid."""
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Of two uint8 frames, in dB."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def to_uint8(frame: torch.Tensor) -> np.ndarray:
    """[3, H, W] float in [-1, 1] -> [H, W, 3] uint8, rounded the way the recorder rounds."""
    return ((frame.permute(1, 2, 0).double() + 1) * 127.5).round_().clamp_(0, 255).to(torch.uint8).numpy()


def map_image(q: torch.Tensor, factor: int = 4) -> np.ndarray:
    """An inverse-depth map on the latent grid [H, W] as an 8-bit picture for the eye, nearest-neighbour
    upscaled by factor: each map to its own range, since the correlation is blind to scale and offset."""
    q = q.detach().float().cpu()
    lo = q.min()
    out = ((q - lo) / (q.max() - lo).clamp_min(1e-12) * 255).round_().to(torch.uint8)
    return out.repeat_interleave(factor, 0).repeat_interleave(factor, 1).numpy()


def load_weights(model, path: str) -> None:
    """The depth columns from an adapter .npz (DepthAdapter.save), a run's state.pt (the trainer's
    checkpoint: weight and optimizer) or a plain .npy (train_adapter.py --dump-weight)."""
    path = Path(path).expanduser()
    if path.suffix == ".npz":
        model.load(path)
        return
    w = torch.load(path, map_location="cpu", weights_only=True)["weight"] if path.suffix == ".pt" \
        else torch.from_numpy(np.load(path))
    if tuple(w.shape) != tuple(model.depth_weight.shape):     # the two entries' weights have different shapes
        raise ValueError(f"{path} holds the {type(model).read_entry(path)} entry's weights {tuple(w.shape)}; the "
                         f"model carries the {model.ENTRY} entry's (eval_adapter.py --entry)")
    with torch.no_grad():
        model.depth_weight.copy_(w.to(model.depth_weight.device))


def build_decoder(ckpt_dir, assets_dir, device):
    """The engine's decoder, not compiled (as train/check_x0.py has it)."""
    from lingbot.models.lingbot_world.vae import FusedDecoder
    from lingbot.pipelines.lingbot_world import _resolve_asset_path
    from lingbot.registry import DEFAULT_MODEL, MODELS
    from wan.configs import WAN_CONFIGS
    from wan.modules.vae2_1 import Wan2_1_VAE
    cfg = WAN_CONFIGS[MODELS[DEFAULT_MODEL]["task"]]
    vae = Wan2_1_VAE(vae_pth=_resolve_asset_path(cfg.vae_checkpoint, ckpt_dir, assets_dir),
                     dtype=torch.float, device=device)
    return FusedDecoder(vae, compile_mode=None)


def decode_frame(x0: torch.Tensor, i: int, decoder, device, dtype, warm=None) -> np.ndarray:
    """The chunk's latent i's last frame, [H, W, 3] uint8. The decoder is causal in time, and in the engine
    its state is carried from chunk to chunk: a chunk decoded from a fresh state shows scan lines in its
    first latent's frames. warm, the chunk before, is decoded first for its state when i is small (the
    last latent has three before it in its own chunk)."""
    state, frames = None, None
    steps = [] if warm is None else [warm[:, j:j + 1] for j in range(warm.shape[1])]
    steps += [x0[:, j:j + 1] for j in range(i + 1)]
    for step in steps:
        frames, state = decoder.decode_step(step.to(device=device, dtype=dtype), state)
    return to_uint8(frames.float()[:, -1].cpu())


def decode_last(x0: torch.Tensor, decoder, device, dtype) -> np.ndarray:
    """The chunk's last latent's last frame, [H, W, 3] uint8."""
    return decode_frame(x0, x0.shape[1] - 1, decoder, device, dtype)


def stats(values) -> dict | None:
    """n, median, p10 and p90 of the finite values (G3's summary, train/g3_revisit.py, uses it too)."""
    v = sorted(x for x in values if x is not None and np.isfinite(x))
    if not v:
        return None
    return dict(n=len(v), median=round(float(np.median(v)), 4), p10=round(v[len(v) // 10], 4),
                p90=round(v[min(len(v) - 1, 9 * len(v) // 10)], 4))


def summarize(rows: list) -> dict:
    """Per context length: base, own, follow per perturbation, keep."""
    out = {}
    for context in sorted({r["context"] for r in rows}, key=str):           # 0, 1, ... and "full"
        group = [r for r in rows if r["context"] == context]
        out[context] = dict(
            base=stats(r["rho"].get("zero") for r in group), own=stats(r["rho"].get("own") for r in group),
            follow={kind: stats(r["follow"][kind] for r in group if kind in r.get("follow", {}))
                    for kind in PERTURBATIONS if any(kind in r.get("follow", {}) for r in group)},
            base_on_target={kind: stats(r["rho_zero_on"][kind] for r in group if kind in r.get("rho_zero_on", {}))
                            for kind in PERTURBATIONS if any(kind in r.get("rho_zero_on", {}) for r in group)},
            keep_rho=stats(r.get("keep_rho") for r in group),
            keep_psnr_db=stats(r.get("keep_psnr_db") for r in group))
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--recording", nargs="+", required=True, help="held-out recordings (directories or globs)")
    p.add_argument("--tag", default="", help="the label set and gauge the model was trained on "
                   "(train_adapter.py --depth-tag)")
    p.add_argument("--weight", default=None, help="the adapter: .npz, a run's state.pt, or a .npy")
    p.add_argument("--entry", choices=ENTRIES, default="patch",
                   help="the entry the adapter was trained for (train_adapter.py --entry): the same four channels, "
                        "entering beside the start image (patch) or beside the camera numbers (cam)")
    p.add_argument("--save-frames", default=None,
                   help="directory for the decoded frames, <sample>_<rollout>_c<chunk>_<context>/: "
                        "<condition>.jpg, depth_<condition>.png (what the estimator read from it), "
                        "target_<condition>.png (the inverse depth it asked for), layout_of.jpg")
    p.add_argument("--alpha", type=float, default=1.0,
                   help="the condition's strength: the adapter's depth columns are scaled by it (1 is as trained; "
                        "the adapter is linear in them, so this is the knob the design promises)")
    p.add_argument("--out", required=True, help="the JSON to write")
    p.add_argument("--samples", type=int, default=32, help="chunks to generate from, over all the rollouts")
    p.add_argument("--chunks-per-rollout", type=int, default=2, help="chunks per rollout, spread over it")
    p.add_argument("--cache-rollouts", type=int, default=3, help="whole rollouts on the device at a time")
    p.add_argument("--contexts", default="0,full", help="rolling context before the chunk, in chunks, or 'full'")
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help="layout only exists when the rollout has more than one chunk")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--decoder-gpu", type=int, default=None, help="another GPU for the VAE; default the same")
    p.add_argument("--estimator-dir", default="~/models/Depth-Anything-V2-Small-hf")
    p.add_argument("--gate-score", type=float, default=None, help="as train_adapter.py")
    p.add_argument("--holdout-every", type=int, default=1,
                   help="evaluate only every n-th rollout, the same ones train_adapter.py holds out")
    p.add_argument("--local-attn-size", type=int, default=18)
    p.add_argument("--sink-size", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.data, args.depth, args.depth_tag = args.recording, "gauge", args.tag
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    decoder_device = torch.device("cuda", args.decoder_gpu if args.decoder_gpu is not None else args.gpu)
    import train_adapter
    from PIL import Image

    setup = train_adapter.real_model(args, device.index)
    model, dtype = setup["model"], setup["dtype"]
    if args.weight:
        load_weights(model, args.weight)
    if args.weight and args.alpha != 1.0:
        with torch.no_grad():
            model.depth_weight.mul_(args.alpha)
    items, (lat_h, lat_w) = train_adapter.real_items(args, device, dtype)
    items = items[::args.holdout_every] if args.holdout_every > 1 else items      # as the trainer's split
    if not items:
        sys.exit(f"no calibrated rollout under {args.recording}")
    texts = {}
    for item in items:
        if item["prompt"] not in texts:
            path = train_adapter.text_file(item["prompt"], setup["assets_dir"])
            if not path.is_file():
                sys.exit(f"no T5 embedding for {item['prompt']!r} ({path}): train_adapter.py --encode-only once")
            texts[item["prompt"]] = torch.load(path, map_location="cpu", weights_only=True)[0].to(device)
        item["text"] = texts[item["prompt"]]
    trainer = Trainer(model, items[0]["text"], setup["sched"], lat_h, lat_w, checkpoint=False, dtype=dtype,
                      device=device, autocast=lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
    estimator_dir = Path(args.estimator_dir).expanduser()
    if not estimator_dir.is_dir():
        estimator_dir = pseudo_depth.fetch(pseudo_depth.MODEL, estimator_dir.parent)
    estimator = pseudo_depth.DepthEstimator(estimator_dir, device)
    ckpt_dir, assets_dir = train_adapter.engine_dirs()
    decoder = build_decoder(ckpt_dir, assets_dir, decoder_device)
    contexts = [trainer.full_context if c.strip() == "full" else int(c) for c in args.contexts.split(",")]
    names = [c for c in args.conditions.split(",") if c]
    if [n for n in names if n not in CONDITIONS]:
        sys.exit(f"--conditions: each one of {CONDITIONS}")
    full = trainer.full_context

    records, prompt, si = [], None, 0
    with torch.no_grad():
        for b0 in range(0, len(items), args.cache_rollouts):
            block = items[b0:b0 + args.cache_rollouts]
            for item in block:
                item["rollout"] = item["load"]()
            for sweep in range(args.chunks_per_rollout):
                for item in block:
                    if si >= args.samples:
                        break
                    ro = item["rollout"]
                    c = 1 + sweep * (ro.n_chunks - 1) // args.chunks_per_rollout
                    if item["prompt"] != prompt:
                        trainer.set_text(item["text"])
                        prompt = item["prompt"]
                    c_other = (c + LAYOUT_OFFSET) % ro.n_chunks                   # the rollout's own, later
                    conds = conditions(ro.cond[c], None if c_other == c else ro.cond[c_other][0])
                    layout_of = None
                    if "layout" in conds and args.save_frames:                    # the picture the layout came from
                        layout_of = decode_last(ro.x0[c_other], decoder, decoder_device, dtype)
                    for context in contexts:
                        label = "full" if context == full else context
                        rec = dict(item=item["name"], chunk=c, context=label, rho={}, follow={}, rho_zero_on={})
                        depth, frames = {}, {}
                        for name in names:
                            gen = torch.Generator(device=device).manual_seed(args.seed * 1000003 + si)
                            x0 = trainer.generate(ro, c, context, cond=conds[name][0], generator=gen)
                            frames[name] = decode_last(x0, decoder, decoder_device, dtype)
                            depth[name] = to_latent_grid(torch.from_numpy(
                                estimator([Image.fromarray(frames[name])])[0])).to(device)      # [lat_h, lat_w]
                            rec["rho"][name] = round(corr(depth[name], conds[name][1][-1]), 4)
                        if "own" in depth and "zero" in depth:
                            rec["keep_rho"] = round(corr(depth["own"], depth["zero"]), 4)
                            rec["keep_psnr_db"] = round(psnr(frames["own"], frames["zero"]), 2)
                        for kind in PERTURBATIONS:          # the base model's picture, judged against the same target
                            if kind in depth and "zero" in depth:
                                rec["rho_zero_on"][kind] = round(corr(depth["zero"], conds[kind][1][-1]), 4)
                                rec["follow"][kind] = round(rec["rho"][kind] - rec["rho_zero_on"][kind], 4)
                        if args.save_frames:
                            folder = Path(args.save_frames).expanduser() / f"{si:03d}_{ro.name.replace('/', '_')}_c{c}_{label}"
                            folder.mkdir(parents=True, exist_ok=True)
                            for name in names:
                                Image.fromarray(frames[name]).save(folder / f"{name}.jpg", quality=92)
                                Image.fromarray(map_image(depth[name])).save(folder / f"depth_{name}.png")
                                Image.fromarray(map_image(conds[name][1][-1])).save(folder / f"target_{name}.png")
                            if layout_of is not None:
                                Image.fromarray(layout_of).save(folder / "layout_of.jpg", quality=92)
                        records.append(rec)
                    si += 1
                    print(f"{si}/{args.samples}: {item['name']} chunk {c} " +
                          " ".join(f"{r['context']}:{r['rho'].get('zero')}/{r['rho'].get('own')}"
                                   for r in records[-len(contexts):]), flush=True)
            for item in block:
                del item["rollout"]
            torch.cuda.empty_cache()
            if si >= args.samples:
                break
    try:
        summary = summarize(records)
    except Exception as e:                   # the rows are the measurement: they are written even so
        summary, failed = dict(error=repr(e)), True
    else:
        failed = False
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(args=vars(args), weight=args.weight, summary=summary, rows=records), indent=1))
    print("G2 " + json.dumps(summary), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
