#!/usr/bin/env python3
"""G1, the trainer against the engine, on the real checkpoint and in one process. The engine (the
pipeline as the paper's code: bf16, eager, no FP8) generates one rollout; a tap around the model keeps,
for every chunk, what its first denoising forward was given and what it answered, and the KV cache it
was given. Then the trainer answers the same question three ways:

  trainer  after Trainer.fill (the sink and the last chunks, each written with a t = 0 forward), for
           every amount of context. For the first chunks (c - context <= 1) the trainer replays the
           rollout from the start, so it should meet the engine to bf16 rounding. Later chunks are
           where its context is truncated: the difference is the error of not replaying the whole rollout.
           Everything the engine gives a chunk is used as it was given, its y included: the first run of
           this check found the trainer writing zero in place of the later chunks' y (11 per cent).
  control  on a copy of the engine's cache, loaded into the trainer's buffers: must meet the engine,
           which says the trainer's forward call is the pipeline's.
  adapter  the same, with random depth weights: a zero condition is still the base model's answer,
           a real condition is not.

    python train/check_cache.py --out ~/d1/smoke/cache_check.json --chunks 12

One GPU; about 5 GB of host memory per snapshot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from depth_adapter import DEPTH_CHANNELS, DepthAdapter  # noqa: E402
from engine_lite import dit_forward  # noqa: E402
from train_adapter import engine_dirs, paper_env  # noqa: E402
from trainer import Rollout, Trainer  # noqa: E402

FORWARDS_PER_CHUNK = 5                 # four denoising steps, then the cache write


class EngineTap:
    """Around pipe.model. Per chunk: its first forward's input, output, y and camera rays; its x0 (the
    cache write's input); and the KV cache as its forwards found it. The snapshots go to the host."""

    def __init__(self, model, every=1):
        self.model, self.every, self.k = model, every, 0
        self.records, self.context, self.sched = [], None, None

    def set_schedule(self, sched):
        self.sched = sched

    @staticmethod
    def _snapshot(kv):
        snap = [dict(k=c["k"].detach(), v=c["v"].detach(), global_end_int=c["global_end_int"],
                     local_end_int=c["local_end_int"], global_end_index=c["global_end_index"].clone(),
                     local_end_index=c["local_end_index"].clone()) for c in kv]
        for s in snap:
            s["k"], s["v"] = s["k"].cpu(), s["v"].cpu()
        return snap

    def __call__(self, x, t, **kwargs):
        if self.k == 0:                                            # the first forward of a chunk
            c = len(self.records)
            self.records.append(dict(
                xt=x[0].detach().clone(), y=kwargs["y"][0].detach().clone(),
                plucker=kwargs["dit_cond_dict"]["c2ws_plucker_emb"][0].detach().clone(),
                before=self._snapshot(kwargs["kv_cache"]) if c % self.every == 0 else None,
                out_first=None, x0=None))
            self.context = kwargs["context"][0].detach().clone()
        out = self.model(x, t, **kwargs)
        rec = self.records[-1]
        if self.k == 0:
            rec["out_first"] = out[0].detach().clone()
        elif self.k == FORWARDS_PER_CHUNK - 1:                     # the cache write: its input is the chunk's x0
            rec["x0"] = x[0].detach().clone()
        self.k = (self.k + 1) % FORWARDS_PER_CHUNK
        return out

    def __getattr__(self, name):
        return getattr(self.model, name)


def record(pipe, prompt, img, scene, chunks, seed, every):
    """One rollout of `chunks` chunks through the pipeline, the tap in place from the first forward."""
    tap = EngineTap(pipe.model, every)
    pipe.model = tap
    engine_schedule = pipe._schedule

    def schedule_tap(timesteps):
        sched = engine_schedule(timesteps)
        tap.set_schedule(sched)
        return sched

    pipe._schedule = schedule_tap
    t0 = time.monotonic()
    try:
        with torch.no_grad():
            pipe.generate(prompt, img, action_path=scene, chunk_size=4, frame_num=16 * chunks + 1, seed=seed,
                          offload_model=False)                  # frame_num counts frames: 16 per chunk
    finally:
        pipe.model, pipe._schedule = tap.model, engine_schedule
    print(f"ENGINE {len(tap.records)} chunks in {time.monotonic() - t0:.1f} s", flush=True)
    if len(tap.records) < 2:
        sys.exit(f"the engine produced {len(tap.records)} chunks")
    return tap


def answer(trainer, c, rec, cond):
    """The trainer's forward for chunk c: the engine's own input, timestep, camera rays and y."""
    trainer.model.set_condition(cond)
    with trainer.autocast():
        return dit_forward(trainer.model, rec["xt"], trainer.t[0], trainer.ctx, rec["y"],
                           {"c2ws_plucker_emb": [rec["plucker"]]}, trainer.kv, trainer.cross,
                           c * trainer.chunk * trainer.fs, trainer.window_tokens)


def rel_err(a, b) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def load_snapshot(trainer, snap):
    """The engine's cache into the trainer's buffers, bookkeeping included."""
    for c, s in zip(trainer.kv, snap):
        c["k"].copy_(s["k"].to(trainer.device))
        c["v"].copy_(s["v"].to(trainer.device))
        c["global_end_int"], c["local_end_int"] = s["global_end_int"], s["local_end_int"]
        c["global_end_index"].copy_(s["global_end_index"].to(trainer.device))
        c["local_end_index"].copy_(s["local_end_index"].to(trainer.device))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--scene", default="lake")
    p.add_argument("--chunks", type=int, default=12, help="chunks in the rollout")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--snapshot-every", type=int, default=1, help="a snapshot every n chunks")
    p.add_argument("--max-context", type=int, default=3, help="the largest amount of context to try")
    p.add_argument("--out", default=None, help="write everything to this JSON file")
    args = p.parse_args(argv)

    paper_env()
    from lingbot import cli
    from lingbot.play.live import build_pipe
    from PIL import Image

    ckpt_dir, assets_dir = engine_dirs()
    pipe = build_pipe(ckpt_dir, assets_dir, preset="stock", local_attn_size=18, sink_size=6, device_id=0)
    for k in ("LINGBOT_VAE_STREAM", "LINGBOT_DECODE_FIRST"):         # the plain generate: none of play's plumbing
        os.environ.pop(k, None)
    scene = os.path.join(cli.REPO, cli.SCENES[args.scene])
    img = Image.open(os.path.join(scene, "image.jpg")).convert("RGB")
    prompt = open(os.path.join(scene, "prompt.txt"), encoding="utf-8").read().strip()
    tap = record(pipe, prompt, img, scene, args.chunks, args.seed, args.snapshot_every)

    recs = tap.records
    _, _, lat_h, lat_w = recs[0]["x0"].shape
    n = len(recs)
    device = torch.device("cuda", 0)
    adapter = DepthAdapter(tap.model)                               # the weights the engine just used
    trainer = Trainer(adapter, tap.context, tap.sched, lat_h, lat_w,
                      autocast=lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
    ro = Rollout(torch.stack([r["x0"] for r in recs]), torch.stack([r["y"] for r in recs]),
                 torch.stack([r["plucker"][0] for r in recs]),
                 torch.zeros(n, DEPTH_CHANNELS, 4, lat_h, lat_w, dtype=trainer.dtype, device=device), name="engine")
    contexts = list(range(0, min(args.max_context, trainer.full_context) + 1))
    rows = []
    for c in range(1, n):
        if recs[c]["before"] is None:
            continue
        ref = recs[c]["out_first"]
        row = dict(chunk=c)
        for ctx in contexts:                                        # the trainer's own cache
            trainer.fill(ro, c, ctx)
            row[f"trainer_ctx{ctx}"] = rel_err(answer(trainer, c, recs[c], trainer.no_information), ref)
        load_snapshot(trainer, recs[c]["before"])                   # the control: the engine's cache
        out = answer(trainer, c, recs[c], trainer.no_information)
        row["control"] = rel_err(out, ref)
        row["control_max_abs"] = float((out.float() - ref.float()).abs().max())
        rows.append(row)
        print(" ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    # the adapter with weights that are not zero: a zero condition is the base model, a real one is not
    c = next(c for c in range(1, n) if recs[c]["before"] is not None)
    ref = recs[c]["out_first"]
    g = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        adapter.depth_weight.copy_(torch.randn(adapter.depth_weight.shape, generator=g, device=device) * 0.02)
    cond = torch.rand(DEPTH_CHANNELS, 4, lat_h, lat_w, dtype=trainer.dtype, device=device, generator=g) * 0.5
    load_snapshot(trainer, recs[c]["before"])
    zero = rel_err(answer(trainer, c, recs[c], trainer.no_information), ref)
    load_snapshot(trainer, recs[c]["before"])
    some = rel_err(answer(trainer, c, recs[c], cond), ref)
    adapter = dict(chunk=c, random_weights_zero_condition=zero, random_weights_condition=some)
    print("ADAPTER " + json.dumps(adapter), flush=True)
    early = [r for r in rows if r["chunk"] - max(contexts) <= 1]
    late = [r for r in rows if r["chunk"] - max(contexts) > 1]
    summary = dict(
        scene=args.scene, seed=args.seed, chunks=n, contexts=contexts, rows=rows, adapter=adapter,
        trainable_parameters=sum(p.numel() for p in trainer.trainable_parameters()),
        control_max=max(r["control"] for r in rows),
        trainer_full_context_max_exact_path=max(r[f"trainer_ctx{max(contexts)}"] for r in early) if early else None,
        trainer_full_context_max_truncated=max(r[f"trainer_ctx{max(contexts)}"] for r in late) if late else None)
    print("CACHECHECK " + json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
    if args.out:
        Path(args.out).expanduser().write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
