#!/usr/bin/env python3
"""The camera entry on the real checkpoint, before anything is trained with it (D1-d). One GPU, a few
minutes:

    python train/smoke_cam.py --data '~/d1/recordings/wall_forward_s102' --out ~/d1/eval/d1d_smoke.json
    python train/smoke_cam.py --tiny --out /tmp/smoke.json            # the same on the tiny model, on the CPU

1. Bit for bit. A chunk generated from noise with the entry installed, zero weights and the chunk's own
   labels as the condition, is the chunk the base model generates with NO_INFORMATION (the same noise, the
   same cache). The base is generated twice as well, to say what the engine's run-to-run noise is here.
2. The condition moves the output once the weights are not zero (random, RMS 0.05): by how much; and
   scale 0 is the base again.
3. How large the camera pathway's signals are on a real chunk, read with hooks on the frozen model: the
   RMS of the 1536 camera numbers a token, of the frozen Linear's weights, of the embedding it makes, and
   of every block's cam_scale and cam_shift; of the condition's four channels; and of what a depth Linear
   of RMS 0.05 adds to the embedding (it is linear in the weights, so this says what any other RMS adds).
   The camera entry only.
4. A training step: the loss, the gradient's size, samples a second, peak memory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from trainer import Trainer  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", nargs="*", default=[], help="recordings (directories or globs) with the D1 extras")
    p.add_argument("--entry", default="cam", choices=("patch", "cam"))
    p.add_argument("--tag", default="_metric")
    p.add_argument("--gate-score", type=float, default=0.6)
    p.add_argument("--chunk", type=int, default=8, help="the chunk generated and trained on")
    p.add_argument("--context", default="full", help="rolling context before it, in chunks, or 'full'")
    p.add_argument("--steps", type=int, default=12, help="training steps to time")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--tiny", action="store_true", help="the tiny model and a synthetic rollout, on the CPU")
    p.add_argument("--out", required=True)
    p.add_argument("--local-attn-size", type=int, default=18)
    p.add_argument("--sink-size", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def rms(t: torch.Tensor) -> float:
    return float(t.detach().double().pow(2).mean().sqrt())


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max())


def main(argv=None) -> int:
    args = parse_args(argv)
    args.depth, args.depth_tag = "gauge", args.tag               # as train_adapter.real_items reads them
    import train_adapter
    if args.tiny:
        device = torch.device("cpu")
        setup = train_adapter.tiny_setup(args.entry)
        setup["sched"] = {**setup["sched"], "sigma_noise": torch.tensor([0.9375, 0.8333, 0.625]).reshape(3, 1, 1, 1, 1)}
        items, (lat_h, lat_w) = train_adapter.tiny_items(args), (setup["lat_h"], setup["lat_w"])   # as test_trainer.SCHED
        items[0]["text"] = torch.randn(setup["model"].text_len, setup["model"].text_dim)
        autocast = None
    else:
        device = torch.device("cuda", args.gpu)
        torch.cuda.set_device(device)
        setup = train_adapter.real_model(args, device.index)
        items, (lat_h, lat_w) = train_adapter.real_items(args, device, setup["dtype"])
        path = train_adapter.text_file(items[0]["prompt"], setup["assets_dir"])
        items[0]["text"] = torch.load(path, map_location="cpu", weights_only=True)[0].to(device)
        autocast = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    model, dtype, cam = setup["model"], setup["dtype"], args.entry == "cam"
    item = items[0]
    ro = item["load"]()
    trainer = Trainer(model, item["text"], setup["sched"], lat_h, lat_w, checkpoint=False, dtype=dtype, device=device,
                      autocast=autocast)
    c = min(args.chunk, ro.n_chunks - 1)
    context = trainer.full_context if args.context == "full" else int(args.context)
    out = dict(entry=args.entry, recording=item["name"], chunk=c, context=context, grid=[lat_h, lat_w],
               device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU, tiny model")
    none = torch.zeros_like(ro.cond[c])

    def gen(cond):
        return trainer.generate(ro, c, context, cond=cond, generator=torch.Generator(device=device).manual_seed(0))

    # hooks on the frozen model: what the entry's module is given and answers, and every block's FiLM ---------
    split = model.base.patch_embedding_wancamctrl
    seen, film = [], {}
    handles = []

    def watch(module, inputs, output):
        x, n = inputs[0], module.n_base
        seen.append(dict(width=x.shape[-1], camera_rms=rms(x[..., :n]), embedding_rms=rms(module.base_linear(x[..., :n])),
                         depth_rms=rms(module.depth_linear(x[..., n:])) if x.shape[-1] > n else 0.0,
                         channels_rms=[rms(x[..., n + 4 * k:n + 4 * (k + 1)]) for k in range(4)] if x.shape[-1] > n else []))

    for b, block in enumerate(model.base.blocks):
        film[b] = dict(scale=[], shift=[])
        handles.append(block.cam_scale_layer.register_forward_hook(lambda m, i, o, into=film[b]["scale"]: into.append(rms(o))))
        handles.append(block.cam_shift_layer.register_forward_hook(lambda m, i, o, into=film[b]["shift"]: into.append(rms(o))))
    if cam:
        handles.append(split.register_forward_hook(watch))
    try:
        with torch.no_grad():
            # 1: the base twice, then zero weights with the chunk's own labels
            first, second = gen(none), gen(none)
            out["base_vs_base_max_abs"] = max_abs(first, second)
            out["base_rms"] = rms(first)
            own = gen(ro.cond[c])
            if cam:
                plain = seen[-1]                           # the predicted chunk's last step, zero weights
                out.update(camera_rms=plain["camera_rms"], embedding_rms=plain["embedding_rms"],
                           linear_weight_rms=rms(split.base_linear.weight), channels_rms=plain["channels_rms"])
            # 2: random weights, then scale 0
            model.depth_weight.normal_(0.0, 0.05)
            moved = gen(ro.cond[c])
            out["random_weights_rel_rms"] = rms(moved - first) / out["base_rms"]
            if cam:
                out["depth_rms_per_weight_rms"] = seen[-1]["depth_rms"] / 0.05
            model.scale = 0.0
            out["scale_zero_max_abs"] = max_abs(gen(ro.cond[c]), first)
            model.scale = 1.0
    finally:
        for h in handles:
            h.remove()
    out["zero_weights_max_abs"] = max_abs(own, first)
    out["film_rms"] = dict(scale=[film[b]["scale"][-1] for b in sorted(film)], shift=[film[b]["shift"][-1] for b in sorted(film)])

    # 4: a training step ---------------------------------------------------------------------------
    with torch.no_grad():
        model.depth_weight.zero_()
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
    losses, t0 = [], time.monotonic()
    for i in range(args.steps):
        loss = trainer.loss(ro, c, context, i % 4, cond=ro.cond[c])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 0:
            out.update(grad_rms=rms(model.depth_weight.grad), loss_first=loss.item())
        opt.step()
        losses.append(loss.item())
    out.update(samples_per_s=args.steps / (time.monotonic() - t0), loss_last=losses[-1], weight_rms_after=rms(model.depth_weight),
               peak_mem_gb=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None)
    ok = max(out["zero_weights_max_abs"], out["scale_zero_max_abs"]) <= out["base_vs_base_max_abs"]
    out["zero_weights_and_scale_zero_are_the_base"] = ok
    path = Path(args.out).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("SMOKE " + json.dumps(out), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
