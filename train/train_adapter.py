#!/usr/bin/env python3
"""Train the depth adapter (D1). The step is in trainer.py, the recordings in dataset.py, the design in
docs/深度条件训练方案.md.

    # four GPUs of one machine, data parallel: one process per card, the gradients averaged every step
    torchrun --nproc_per_node=4 train/train_adapter.py --data '~/d1/recordings/*' --out ~/d1/runs/A1 --steps 40000

    # the whole loop on the CPU: the tiny model and random rollouts
    python3 train/train_adapter.py --tiny --out /tmp/tiny --steps 20

Without torchrun it is one process. Rank 0 writes config.json, adapter_NNNNNN.npz every --save-every
steps and at the end, state.pt to resume from. Every process writes its own train_log_rankN.csv (one row
per --log-every steps) and samples_rankN.csv (every sample: rollout, chunk, context, noise level, blanked,
wrong context).

--entry says where the condition enters the DiT: at layer 0 beside the start image (patch, the default) or
beside the camera numbers, through every block's camera FiLM (cam, depth_adapter.py).

Each process holds the frozen DiT (nothing else of the pipeline: the prompts' T5 embeddings are read
from the pipeline's on-disk cache, which the recorder fills; --encode-only fills it by hand), its caches
and a few whole rollouts (x0, camera, depth, and the
rollout's attention sink), and trains on its own share of the rollouts. Context is dropped with
probability --context-drop (trainer.py says why), and with probability --zero-region part of the depth
condition is blanked, as a place the client's map has not reached looks at play time.

With probability --wrong-context a sample's context is wrong: the whole rolling context is three other
chunks of the same rollout, at least --wrong-distance chunks away, and the condition is still the chunk's
own labels. In every other sample the two agree, so the adapter was never asked to choose between them;
a revisit at play time is the sample that asks (the last 3 s say "looking elsewhere", the map says what
is here: G3, docs/深度条件训练方案.md).

Evaluation (--eval-every) is on held-out rollouts (--holdout-every: every n-th one), with no rolling
context at all, where only the depth condition can help: the loss with the chunk's own condition and
with NO_INFORMATION. The second minus the first is how much the model leans on the condition. With
--wrong-context on, the same two losses are read once more under a whole but wrong context.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from depth_adapter import ENTRIES, attach, zero_region  # noqa: E402
from trainer import Trainer  # noqa: E402

ENGINE_STEPS = (0, 250, 500, 750)       # the four denoising steps the engine runs for every chunk


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", nargs="*", default=[], help="recordings (directories or globs) with the D1 extras")
    p.add_argument("--out", required=True, help="run directory")
    p.add_argument("--steps", type=int, default=40000, help="optimiser steps; each process adds one sample a step")
    p.add_argument("--entry", choices=ENTRIES, default="patch",
                   help="where the depth condition enters the DiT: patch, beside the start image at layer 0 "
                        "(D1); cam, beside the camera numbers, through every block's camera FiLM (D1-d)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=0.0, help="gradient-norm clip; 0 is off")
    p.add_argument("--context-drop", type=float, default=0.6,
                   help="probability that a sample sees less than the whole rolling context")
    p.add_argument("--zero-region", type=float, default=0.3, help="probability of blanking part of the condition")
    p.add_argument("--wrong-context", type=float, default=0.0,
                   help="probability that a sample's context contradicts its condition: the whole rolling context "
                        "made of other chunks of the rollout (--wrong-distance away), the chunk's own labels as the "
                        "condition; on the chunks that have such a context, the rest are drawn as usual")
    p.add_argument("--wrong-distance", type=int, default=12,
                   help="chunks: how far the wrong context lies from the chunk it is given to")
    p.add_argument("--depth", choices=("gauge", "raw", "random", "none"), default="gauge",
                   help="gauge: calibrated inverse depth (training); raw: the estimator's own scale; "
                        "random: a meaningless condition, to run the gradient path; none: NO_INFORMATION")
    p.add_argument("--depth-tag", default="", help="which label set and gauge (pseudo_depth.py --tag; "
                   "_metric is the metric outdoor estimator's)")
    p.add_argument("--gate-score", type=float, default=None,
                   help="with --depth gauge: train only on rollouts whose G0 score (train/flow_units.py) is at "
                        "most this; default every rollout that has an affine")
    p.add_argument("--holdout-every", type=int, default=6, help="every n-th rollout is held out for evaluation")
    p.add_argument("--eval-every", type=int, default=500, help="steps between evaluations; 0 is never")
    p.add_argument("--eval-samples", type=int, default=64, help="held-out samples per evaluation, per process")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--cache-rollouts", type=int, default=4, help="whole rollouts kept on the device")
    p.add_argument("--per-rollout", type=int, default=8, help="samples drawn from a rollout while it is kept")
    p.add_argument("--no-checkpoint", action="store_true",
                   help="no gradient checkpointing: faster, and it needs the memory for every activation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None, help="a run directory: continue from its state.pt")
    p.add_argument("--init", default=None, help="an adapter .npz to start from")
    p.add_argument("--dump-weight", default=None, help="where this process writes its final depth weights as .npy")
    p.add_argument("--encode-only", action="store_true",
                   help="do not train: fill the engine's on-disk T5 cache for the recordings' prompts and --prompt")
    p.add_argument("--prompt", action="append", default=[], help="with --encode-only: a prompt to add")
    p.add_argument("--local-attn-size", type=int, default=18)
    p.add_argument("--sink-size", type=int, default=6)
    p.add_argument("--tiny", action="store_true", help="the tiny random-init model and synthetic rollouts, on the CPU")
    return p.parse_args(argv)


def setup_distributed():
    """(rank, world size): under torchrun the processes form a group, alone rank 0 of a group of one."""
    if torch.distributed.is_initialized():                      # asked again: the group there is
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    if "RANK" not in os.environ:
        return 0, 1
    torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    return torch.distributed.get_rank(), torch.distributed.get_world_size()


def average_gradients(parameters):
    """Replace every parameter's gradient by the group's mean, in place."""
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
        return
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in parameters])
    torch.distributed.all_reduce(flat)
    flat /= torch.distributed.get_world_size()
    offset = 0
    for p in parameters:
        n = p.numel()
        if p.grad is None:
            p.grad = torch.empty_like(p)
        p.grad.copy_(flat[offset:offset + n].view_as(p))
        offset += n


def mean_over_group(total, count, device):
    """The group's mean of `count` values that add up to `total` (so the processes need not have as many
    samples each); None when the group has none. Every process must call this, as it is a collective."""
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
        return total / count if count else None
    t = torch.tensor([total, count], dtype=torch.float64, device=device)
    torch.distributed.all_reduce(t)
    return (t[0] / t[1]).item() if t[1] else None


def paper_env():
    """The engine's switches to the paper's code, whatever the shell exported: the stock preset's numerics
    (plain bf16 linears, flash-attn or SDPA, eager), which is what autograd goes through."""
    from lingbot.presets import PRESETS
    os.environ.update({k: "" for k in PRESETS["fast"]})
    os.environ.update(LINGBOT_FP8="0", LINGBOT_SPLIT="", LINGBOT_VAE_FUSED="eager")


def engine_dirs():
    """(DiT checkpoint directory, assets directory) of the engine's default model, as lingbot play has them."""
    from lingbot import cli
    return os.path.join(cli.REPO, cli.CKPT_DIR), os.path.join(cli.REPO, cli.ASSETS_DIR)


def real_model(args, device_id):
    """The DiT of the real checkpoint, alone on this GPU: no VAE, no text encoder. The schedule is the
    pipeline's own (_schedule, on the scheduler it builds), so the four noise levels are its numbers."""
    paper_env()
    from lingbot.models.lingbot_world.transformer import WanModelFast
    from lingbot.pipelines.lingbot_world import LingBotWorldPipeline, load_dit_model
    from lingbot.registry import DEFAULT_MODEL, MODELS
    from wan.configs import WAN_CONFIGS
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    ckpt_dir, assets_dir = engine_dirs()
    cfg = WAN_CONFIGS[MODELS[DEFAULT_MODEL]["task"]]
    device = torch.device("cuda", device_id)
    dit = load_dit_model(WanModelFast, ckpt_dir, cfg.fast_checkpoint, cfg, torch.bfloat16,
                         extra=dict(local_attn_size=args.local_attn_size, sink_size=args.sink_size),
                         device=device)
    dit.eval().requires_grad_(False)
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=cfg.num_train_timesteps, shift=1, use_dynamic_shifting=False)
    scheduler.set_timesteps(cfg.num_train_timesteps, shift=5.0)
    sched = LingBotWorldPipeline._schedule(                    # a method that reads self.scheduler and self.device only
        SimpleNamespace(scheduler=scheduler, device=device), scheduler.timesteps[list(ENGINE_STEPS)])
    return dict(model=attach(dit, args.entry), sched=sched, dtype=torch.bfloat16, assets_dir=assets_dir)


def text_file(prompt, assets_dir):
    """Where the pipeline keeps a prompt's T5 embedding (lingbot_world.py, _encode_prompts: sha256 of the
    prompt under assets/t5_cache). Its first tensor is the context, [text_len, text_dim]."""
    return Path(assets_dir) / "t5_cache" / (hashlib.sha256(prompt.encode("utf-8")).hexdigest() + ".pt")


def encode_prompts(prompts, args):
    """Fill the T5 cache for `prompts`: the whole pipeline once, on one GPU (the encoder is 11 GB; it
    leaves the GPU again after encoding)."""
    from lingbot.play.live import build_pipe
    ckpt_dir, assets_dir = engine_dirs()
    pipe = build_pipe(ckpt_dir, assets_dir, preset="stock", local_attn_size=args.local_attn_size,
                      sink_size=args.sink_size, device_id=0)
    pipe._encode_prompts(sorted(set(prompts)))


def tiny_setup(entry="patch"):
    from engine_lite import tiny_model
    sched = dict(t=[torch.tensor([t]) for t in (999, 937, 833, 625)], t_zero=torch.tensor([0]),
                 sigma_x0=torch.tensor([1.0, 0.9375, 0.8333, 0.625]).reshape(4, 1, 1, 1, 1))
    return dict(model=attach(tiny_model().eval().requires_grad_(False), entry), sched=sched, lat_h=4, lat_w=6,
                dtype=torch.float32, pipe=None)


class Sampler:
    """Draws samples from rollouts a few at a time, so that each one's sink is computed once per visit."""

    def __init__(self, items, cache_size, per_rollout, seed):
        self.items, self.cache_size, self.per_rollout = items, max(1, cache_size), per_rollout
        self.rng = random.Random(seed)
        self.order, self.cache, self.block, self.left = [], {}, [], 0

    def __len__(self):
        return len(self.items)

    def _refill(self):
        if not self.order:
            self.order = list(self.items)
            self.rng.shuffle(self.order)
        take, self.order = self.order[:self.cache_size], self.order[self.cache_size:]
        self.cache = {item["name"]: item["load"]() for item in take}
        self.block, self.left = take, self.per_rollout * len(take)

    def next(self):
        if self.left == 0:
            if not self.items:
                raise RuntimeError("no rollouts to draw from")
            self._refill()
        self.left -= 1
        item = self.rng.choice(self.block)
        return item, self.cache[item["name"]]

    def release(self):
        """Drop the cached rollouts: the held-out sampler's would otherwise sit on the device beside the
        training cache from the first evaluation on, and the card ran out at step 401 of the pilot
        (2026-12-12: 28.7 GB allocated after an evaluation, 26.2 before)."""
        self.cache, self.block, self.left = {}, [], 0


def real_items(args, device, dtype):
    """One item per usable rollout under --data: its name, its prompt and a loader that puts it on the
    device. Also the latent grid the recordings were made at, which they must share."""
    import dataset
    entries, grid = dataset.scan(args.data, args.depth, args.depth_tag, args.gate_score)
    recs = {}
    for entry in entries:                          # one Recording object per directory, shared by its rollouts
        recs.setdefault(id(entry["recording"]), entry["recording"])
    items = [dict(name=f"{e['recording'].dir.name}/r{e['rollout']}", prompt=e["prompt"],
                  load=lambda e=e: e["recording"].load(e, device, dtype, args.depth)) for e in entries]
    if not items:
        sys.exit(f"no usable rollout under {args.data} with --depth {args.depth}")
    return items, grid


def tiny_items(args):
    import dataset
    rollouts = dataset.synthetic(n_rollouts=6, n_chunks=12, lat_h=4, lat_w=6, seed=args.seed)
    return [dict(name=r.name, prompt=f"prompt {i % 2}", load=lambda r=r: r) for i, r in enumerate(rollouts)]


def split(items, every, rank, world):
    """(training items, held-out items): every n-th rollout is held out; the rest is split over the processes."""
    held = items[::every] if every > 1 else []
    rest = [item for i, item in enumerate(items) if not (every > 1 and i % every == 0)]
    return rest[rank::world], held[rank::world]


def wrong_blocks(n_chunks, c, context, distance):
    """Where a wrong context for chunk c may begin: blocks of `context` whole chunks of the same rollout
    that are not chunks 0 and 1 (they reach into the sink), lie at least `distance` chunks from c, and
    leave c room after them (c - context >= 2, as Trainer.fill wants of chunks standing in for the ones
    before c). Empty for a chunk too near the start or the end: a recording is 22 chunks, so 12 chunks of
    distance leave 9 of the 21 chunks a block, 8 leave all but the first four."""
    if c - context < 2:
        return []
    return [k for k in range(2, n_chunks - context + 1)
            if c - (k + context - 1) >= distance or k - c >= distance]


def draw(trainer, rollout, args, rng):
    """What one training sample is: a chunk, how much context it sees, its noise level, its condition. With
    probability --wrong-context, on the chunks that have one, the context is wrong: the whole rolling
    context is a block of other chunks of the rollout (wrong_blocks) and the condition is still the chunk's
    own labels. No number is drawn for it at probability 0: the samples are then those of before."""
    context = trainer.full_context
    if rng.random() < args.context_drop:
        context = rng.randrange(trainer.full_context)
    c = rng.randrange(1, rollout.n_chunks)
    cond = zero_region(rollout.cond[c], rng) if rng.random() < args.zero_region else None
    s = dict(c=c, context=context, sigma_idx=rng.randrange(len(trainer.t)), cond=cond)
    if args.wrong_context > 0 and rng.random() < args.wrong_context:
        blocks = wrong_blocks(rollout.n_chunks, c, trainer.full_context, args.wrong_distance)
        if blocks:
            k = blocks[rng.randrange(len(blocks))]
            s["context"], s["chunks"] = trainer.full_context, list(range(k, k + trainer.full_context))
    return s


def evaluate(trainer, sampler, n, seed, wrong_distance=0):
    """Losses on held-out samples with no rolling context: with the chunk's own condition, and with
    NO_INFORMATION. Deterministic: same rollouts, chunks and noise for a given seed and model state.
    Returns (own, blind), two lists of one value per sample; both empty when there is nothing held out.

    With wrong_distance, two more lists: the same samples under a whole but wrong context (the middle of
    their wrong_blocks, so the same one every time), with the condition and without. They hold only the
    samples that have such a context. Read every --eval-every steps, it says whether the model leans on the
    condition when the context says something else, before G3 does."""
    if len(sampler) == 0:
        return [], [], [], []
    g = torch.Generator(device=trainer.device).manual_seed(seed)
    own, blind, wrong_own, wrong_blind = [], [], [], []
    prompt = None
    with torch.no_grad():
        for i in range(n):
            item, rollout = sampler.next()
            if item["prompt"] != prompt:
                trainer.set_text(item["text"])
                prompt = item["prompt"]
            c = 1 + (i * 5) % (rollout.n_chunks - 1)
            eps = torch.randn(rollout.x0[c].shape, dtype=torch.float32, device=trainer.device, generator=g)
            own.append(trainer.loss(rollout, c, 0, i % 4, eps=eps).item())
            blind.append(trainer.loss(rollout, c, 0, i % 4, eps=eps,
                                      cond=torch.zeros_like(rollout.cond[c])).item())
            blocks = wrong_blocks(rollout.n_chunks, c, trainer.full_context, wrong_distance) if wrong_distance else []
            if blocks:
                k = blocks[len(blocks) // 2]
                chunks = list(range(k, k + trainer.full_context))
                wrong_own.append(trainer.loss(rollout, c, trainer.full_context, i % 4, eps=eps, chunks=chunks).item())
                wrong_blind.append(trainer.loss(rollout, c, trainer.full_context, i % 4, eps=eps,
                                                cond=torch.zeros_like(rollout.cond[c]), chunks=chunks).item())
    return own, blind, wrong_own, wrong_blind


def main(argv=None):
    args = parse_args(argv)
    rank, world = setup_distributed()
    if args.tiny:
        device = torch.device("cpu")
    else:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        device = torch.device("cuda", torch.cuda.current_device())
    if args.encode_only:
        import dataset
        prompts = list(args.prompt)
        for path in dataset.recording_paths(args.data):
            prompts.append(dataset.Recording(path).prompt)
        if not prompts:
            sys.exit("--encode-only: no prompt (give --data or --prompt)")
        encode_prompts(prompts, args)
        print(f"encoded {len(set(prompts))} prompts", flush=True)
        return 0
    setup = tiny_setup(args.entry) if args.tiny else real_model(args, device.index or 0)
    model, dtype = setup["model"], setup["dtype"]
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    step = 0
    if args.init:
        model.load(args.init)
    if args.resume:
        state = torch.load(Path(args.resume) / "state.pt", map_location=device, weights_only=True)
        with torch.no_grad():
            model.depth_weight.copy_(state["weight"].to(model.depth_weight.device))
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
    if args.tiny:
        items, (lat_h, lat_w) = tiny_items(args), (setup["lat_h"], setup["lat_w"])
    else:
        items, (lat_h, lat_w) = real_items(args, device, dtype)
    if not items:
        sys.exit(f"rank {rank}: no usable rollout under {args.data} with --depth {args.depth}")
    texts = {}

    def text_of(prompt):
        if prompt not in texts:
            if args.tiny:
                texts[prompt] = torch.randn(setup["model"].text_len, setup["model"].text_dim)
            else:
                path = text_file(prompt, setup["assets_dir"])
                if not path.is_file():
                    sys.exit(f"no T5 embedding for the prompt {prompt!r} ({path}): "
                             "record it once, or run with --encode-only")
                texts[prompt] = torch.load(path, map_location="cpu", weights_only=True)[0].to(device)
        return texts[prompt]

    for item in items:
        item["text"] = text_of(item["prompt"])
    train, held_items = split(items, args.holdout_every, rank, world)
    if not train:
        sys.exit(f"rank {rank}: no training rollout left after the split across {world} processes")
    trainer = Trainer(model, train[0]["text"], setup["sched"], lat_h, lat_w, checkpoint=not args.no_checkpoint,
                      dtype=dtype, device=device,
                      autocast=None if args.tiny else (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)))
    sampler = Sampler(train, args.cache_rollouts, args.per_rollout, seed=args.seed * 1000 + rank)
    held = Sampler(held_items, min(2, args.cache_rollouts), 4, seed=args.seed * 1000 + 500 + rank)
    rng = random.Random(args.seed * 1000 + 77 + rank)

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)                   # every process writes its own log here
    if rank == 0:
        (out / "config.json").write_text(json.dumps(
            dict(args=vars(args), world=world, train_rollouts=len(train) * world, held_out_per_process=len(held_items),
                 trainable_parameters=sum(p.numel() for p in params), full_context=trainer.full_context,
                 latent_grid=[lat_h, lat_w],
                 model="tiny" if args.tiny else f"{torch.cuda.get_device_name(device)}"),
            indent=2, ensure_ascii=False))
        print(f"rank 0 of {world}: {len(train)} training rollouts per process, {len(held_items)} held out per process, "
              f"{sum(p.numel() for p in params)} trainable parameters", flush=True)
    log_f = open(out / f"train_log_rank{rank}.csv", "a", newline="")
    log = csv.writer(log_f)
    if log_f.tell() == 0:
        log.writerow(["step", "loss", "lr", "samples_per_s", "peak_mem_gb", "eval_loss", "eval_loss_no_information",
                      "eval_loss_wrong_context", "eval_loss_wrong_context_no_information"])
    samples_f = open(out / f"samples_rank{rank}.csv", "a", newline="")
    samples = csv.writer(samples_f)                    # every sample: which rollout, which chunk, what it saw
    if samples_f.tell() == 0:
        samples.writerow(["step", "rollout", "chunk", "context", "sigma_idx", "zeroed", "wrong_context"])

    def save(tag):
        if rank != 0:
            return
        model.save(out / f"adapter_{tag}.npz", step=step, run=str(out))
        torch.save(dict(step=step, weight=model.depth_weight.detach().cpu().float(),
                        optimizer=opt.state_dict()), out / "state.pt")

    prompt, window, t0 = None, [], time.monotonic()
    peak = lambda: torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    while step < args.steps:
        item, rollout = sampler.next()
        if item["prompt"] != prompt:
            trainer.set_text(item["text"])
            prompt = item["prompt"]
        s = draw(trainer, rollout, args, rng)
        samples.writerow([step + 1, rollout.name, s["c"], s["context"], s["sigma_idx"], int(s["cond"] is not None),
                          int("chunks" in s)])
        loss = trainer.loss(rollout, s["c"], s["context"], s["sigma_idx"], cond=s["cond"], chunks=s.get("chunks"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(params)
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        step += 1
        window.append(loss.item())
        if step % args.log_every == 0 or step == args.steps:
            mean = mean_over_group(sum(window), len(window), device)
            rate = len(window) / (time.monotonic() - t0)
            ev = ([], [], [], [])
            if args.eval_every and (step % args.eval_every == 0 or step == args.steps):
                ev = evaluate(trainer, held, args.eval_samples, args.seed * 1000 + 900,
                              args.wrong_distance if args.wrong_context > 0 else 0)
                prompt = None                                   # the evaluation moved the trainer's text
                held.release()                                  # ... and its rollouts go, back to the state before it
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            ev = tuple(mean_over_group(sum(v), len(v), device) for v in ev)
            log.writerow([step, f"{mean:.6g}", opt.param_groups[0]["lr"], f"{rate:.3f}", f"{peak():.2f}"]
                         + ["" if v is None else f"{v:.6g}" for v in ev])
            log_f.flush()
            if rank == 0:
                extra = "" if ev[0] is None else f" | held out, no context: {ev[0]:.4g} with the condition, {ev[1]:.4g} without"
                extra += "" if ev[2] is None else f" | wrong context: {ev[2]:.4g} with the condition, {ev[3]:.4g} without"
                print(f"step {step} loss {mean:.4g} | {rate:.2f} samples/s per process | peak {peak():.1f} GB{extra}",
                      flush=True)
            window, t0 = [], time.monotonic()
        if args.save_every and step % args.save_every == 0:
            save(f"{step:06d}")
    save("final")
    if args.dump_weight:
        np.save(args.dump_weight, model.depth_weight.detach().float().cpu().numpy())
    log_f.close()
    samples_f.close()
    if rank == 0:
        print(f"done: {step} steps -> {out}", flush=True)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
