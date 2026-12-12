#!/usr/bin/env python3
"""One training step of the depth adapter, on any DiT that follows the engine's forward: the real checkpoint
in bf16 on a GPU, or engine_lite's tiny model in float32 on a CPU. train_adapter.py drives it; the design
is in docs/深度条件训练方案.md.

A sample is one chunk c of one rollout. The KV cache is filled the way it looks at chunk c at play time,
then chunk c is denoised once with a gradient, and the loss is the flow-matching error against the chunk
the engine actually produced:

    x_t = (1 - sigma) * x0 + sigma * eps        target v = eps - x0        sigma: one of the 4 the engine uses

**The cache.** The attention window is the sink plus the rolling part: the first `sink_size` latents of the
rollout (the start image and the first 1.5 s, never evicted) and the last `local_attn_size - sink_size`
latents. Three things make filling it for an arbitrary chunk c both faithful and cheap:

- The sink is written exactly: chunk 0 with its own y and, when the sink is longer than a chunk, the
  first latents of chunk 1. Their K/V depend on nothing before them. Every chunk is written with the y
  the pipeline gives it (Rollout.y). That is not zero after the first chunk: the pipeline concatenates
  the mask, zero there, with the VAE's encoding of the start image followed by black frames, and the
  encoder's latents of black frames are as large as the image's own (2026-12-12, check_cache.py on the
  real checkpoint: a zero y in place of chunk 1's changed the next chunk's prediction by 11 per cent).
  The sink is filled with no depth condition (NO_INFORMATION):
  at play time the client has no map yet for the first chunks, so the zero condition is what the model
  will see there, and it makes the sink's K/V independent of the adapter's weights, so they are computed
  once per rollout and reused (1.7 GB for the 1.3B model).
- The rolling part is the `context` chunks before c (FULL_CONTEXT of them when nothing is dropped). They
  are written into the cache right after the sink, at their true positions, so their rope is right; their
  own K/V miss whatever rolled out of the window before them, which is the price of not replaying the
  whole rollout (c forwards). For c close to the start, where the context would overlap the sink, the
  cache is instead filled from chunk 0 in order, which is exact.
- Dropping context (`context` < FULL_CONTEXT) is the point of the exercise: with the whole window
  present the model does not need the depth condition, because the context already says what the frame
  looks like. A sample with little context and a true depth condition is the one that teaches it to read
  the condition; a revisit after the window has forgotten is that situation at play time.

**Gradient checkpointing and the in-place cache.** The engine's blocks write their K/V into the cache in
place and `commit` moves the cache's bookkeeping. Recomputing a block in backward would run that write
again against the moved bookkeeping and put the K/V somewhere else. So each block is wrapped
(CheckpointedBlock) to restore the bookkeeping it saw before the recomputation; and room for the query
chunk is made before the forward (_make_room), once and without a gradient, by the same shift the engine
does when it evicts. The forward then never evicts, so its recomputation writes exactly where it wrote.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from contextlib import nullcontext

from depth_adapter import DEPTH_CHANNELS
from engine_lite import dit_forward, import_engine, init_text, make_caches


class CheckpointedBlock(nn.Module):
    """torch.utils.checkpoint around an engine block, safe for the KV cache it writes to."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, **kwargs):
        if not torch.is_grad_enabled() or not x.requires_grad:
            return self.block(x, **kwargs)           # cache fills and evaluation run plain
        kv = kwargs["kv_cache"]
        before = (kv["global_end_int"], kv["local_end_int"])

        def run(x_):
            kv["global_end_int"], kv["local_end_int"] = before     # a recomputation writes where the first run wrote
            return self.block(x_, **kwargs)

        return torch.utils.checkpoint.checkpoint(run, x, use_reentrant=False)

    def __getattr__(self, name):
        # the engine reads its blocks' layers directly (init_crossattn_cache: block.cross_attn)
        block = self._modules.get("block")
        if block is not None and name != "block":
            return getattr(block, name)
        return super().__getattr__(name)


def install_checkpointing(model):
    for i, block in enumerate(model.blocks):
        if not isinstance(block, CheckpointedBlock):
            model.blocks[i] = CheckpointedBlock(block)


class Rollout:
    """One rollout on the device, as the trainer consumes it.

    x0:      [n, 16, F, H, W]  the latents the engine produced, per chunk
    y:       [n, 20, F, H, W]  what the pipeline concatenates to them, per chunk: the mask and the VAE's
                             encoding of the start image followed by black frames, sliced per chunk
    plucker: [n, 384, F, H, W] the camera condition per chunk, as the pipeline builds it
    cond:    [n, 4, F, H, W]   the depth condition per chunk (train/depth_adapter.py)
    sink:    filled by the Trainer on first use: (keys, values) per layer, [1, sink tokens, heads, head_dim]
    """

    def __init__(self, x0, y, plucker, cond, name="rollout"):
        for t in (x0, y, plucker, cond):
            if not torch.is_tensor(t):
                raise TypeError("a rollout is made of tensors")
        n = x0.shape[0]
        if not (y.shape[0] == plucker.shape[0] == cond.shape[0] == n):
            raise ValueError(f"chunks disagree: x0 {n}, y {y.shape[0]}, plucker {plucker.shape[0]}, cond {cond.shape[0]}")
        if y.shape[1] != 20 or y.shape[2:] != x0.shape[2:]:
            raise ValueError(f"y {tuple(y.shape)} does not lay out like x0 {tuple(x0.shape)} with 20 channels")
        self.x0, self.y, self.plucker, self.cond, self.name = x0, y, plucker, cond, name
        self.sink = None

    @property
    def n_chunks(self):
        return self.x0.shape[0]


class Trainer:
    """The caches and one step, for one DiT (plain or under a DepthAdapter) and one text prompt."""

    def __init__(self, model, text_context, sched, lat_h, lat_w, chunk=4, checkpoint=True, dtype=None,
                 device=None, autocast=None):
        """autocast: a context-manager factory the engine's forwards run in (the pipeline runs its whole
        loop under torch.amp.autocast('cuda', bfloat16)); None on the CPU, where everything is float32."""
        _, kvc, _ = import_engine()
        self.kvc, self.model, self.chunk, self.ctx = kvc, model, chunk, text_context
        self.autocast = autocast or nullcontext
        param = next(model.parameters())
        self.dtype = dtype or param.dtype
        self.device = device or param.device
        self.fs = lat_h * lat_w // 4                               # tokens per latent
        self.window_tokens = self.fs * model.local_attn_size       # what a query attends to at most
        self.sink_tokens = self.fs * model.sink_size
        self.chunk_tokens = chunk * self.fs
        self.full_context = (model.local_attn_size - model.sink_size) // chunk
        self.kv, self.cross = make_caches(model, self.window_tokens, self.dtype, self.device)
        with self.autocast():
            init_text(model, text_context, self.cross)
        if checkpoint:                                             # after init_crossattn_cache, which walks the blocks
            install_checkpointing(model)
        self.t_zero, self.t, self.sigma = sched["t_zero"], sched["t"], sched["sigma_x0"]
        self.sigma_noise = sched.get("sigma_noise")       # what the engine re-noises with between steps
        self.no_information = torch.zeros(DEPTH_CHANNELS, chunk, lat_h, lat_w, dtype=self.dtype, device=self.device)
        if not (0 < model.sink_size < model.local_attn_size):
            raise ValueError(f"sink {model.sink_size} and window {model.local_attn_size} latents: need 0 < sink < window")

    # cache ---------------------------------------------------------------------------------

    @torch.no_grad()
    def _reset(self):
        for c in self.kv:
            c["k"] = c["k"].detach()          # last step's forward left its history on the buffers
            c["v"] = c["v"].detach()
            c["global_end_int"] = c["local_end_int"] = 0
            c["global_end_index"].fill_(0)
            c["local_end_index"].fill_(0)

    def _write(self, x0, y, plucker, cond, start, n):
        """One cache fill, the engine's t=0 forward: the first [n] latents of a chunk that starts at latent
        `start`, with that chunk's own y and camera rays."""
        self.model.set_condition(cond[:, :n])
        with self.autocast():
            dit_forward(self.model, x0[:, :n], self.t_zero, self.ctx, y[:, :n],
                        {"c2ws_plucker_emb": [plucker[None, :, :n]]}, self.kv, self.cross, start * self.fs,
                        self.window_tokens)

    @torch.no_grad()
    def _fill_sink(self, ro: Rollout):
        sink_latents = self.model.sink_size
        self._reset()
        self._write(ro.x0[0], ro.y[0], ro.plucker[0], self.no_information, 0, min(self.chunk, sink_latents))
        if sink_latents > self.chunk:        # the sink reaches into chunk 1: its first latents
            self._write(ro.x0[1], ro.y[1], ro.plucker[1], self.no_information, self.chunk, sink_latents - self.chunk)
        return ([c["k"][:, :self.sink_tokens].clone() for c in self.kv],
                [c["v"][:, :self.sink_tokens].clone() for c in self.kv])

    @torch.no_grad()
    def _load_sink(self, sink, first_start):
        for c, k, v in zip(self.kv, sink[0], sink[1]):
            c["k"][:, :self.sink_tokens].copy_(k)
            c["v"][:, :self.sink_tokens].copy_(v)
            # the next write is the context chunk at latent first_start: the cache's arithmetic appends after
            # what it holds when the bookkeeping says that is where the stream is
            c["global_end_int"] = first_start
            c["local_end_int"] = self.sink_tokens

    @torch.no_grad()
    def _make_room(self, n_tokens):
        """Evict the oldest rolling latents so that n_tokens more fit: the engine's shift (kvc.evict), done
        here so that the gradient forward does not evict and can be recomputed."""
        over = self.kv[0]["local_end_int"] + n_tokens - self.window_tokens
        if over <= 0:
            return
        s = self.sink_tokens
        rolled = self.kv[0]["local_end_int"] - over - s
        for c in self.kv:
            self.kvc.evict(c, s, over, rolled)
            c["local_end_int"] -= over
            c["local_end_index"].fill_(c["local_end_int"])

    @torch.no_grad()
    def fill(self, ro: Rollout, c: int, context: int, chunks=None):
        """Make the cache what it is at chunk c: the sink and the `context` chunks before c (all of them
        when context is FULL_CONTEXT; 0 is the sink alone).

        chunks: other chunks of the rollout to put in that context instead of the ones before c (G3's
        latent map, train/g3_revisit.py: the first visit's chunks given back to a revisit). They are
        written where the chunks before c stand: the cache and the rope know relative positions only, so
        to the model they are the chunks before c. They must not stand in the sink: c - context >= 2."""
        if not 0 <= context <= self.full_context:
            raise ValueError(f"context {context} is not in 0..{self.full_context}")
        if chunks is not None and len(chunks) != context:
            raise ValueError(f"{len(chunks)} chunks for a context of {context}")
        if chunks is not None and c - context < 2:
            raise ValueError(f"chunks {chunks} before chunk {c} would stand in the sink (chunks 0 and 1)")
        if chunks is None and c - context <= 1:   # the context would overlap the sink: fill from the start, exact
            self._reset()
            for j in range(0, c):
                self._write(ro.x0[j], ro.y[j], ro.plucker[j], self.no_information if j == 0 else ro.cond[j],
                            j * self.chunk, self.chunk)
            self._make_room(self.chunk_tokens)
            return
        self._reset()
        if ro.sink is None:
            ro.sink = self._fill_sink(ro)
        self._load_sink(ro.sink, (c - context) * self.chunk * self.fs)
        before = range(c - context, c) if chunks is None else chunks
        for i, j in enumerate(before):
            self._write(ro.x0[j], ro.y[j], ro.plucker[j], self.no_information if j == 0 else ro.cond[j],
                        (c - context + i) * self.chunk, self.chunk)
        self._make_room(self.chunk_tokens)

    @torch.no_grad()
    def set_text(self, text_context):
        """Another prompt: the cross-attention cache is the only thing in the trainer that depends on it."""
        self.ctx = text_context
        with self.autocast():
            init_text(self.model, text_context, self.cross)

    @torch.no_grad()
    def attenuate(self, scale):
        """Multiply the values of the rolling context in the cache by `scale`; the sink, the keys and the
        bookkeeping stay. The context is still attended to where it was, it only says less: how much of what
        the model draws is the context's doing, read against what the depth condition does with it quieter
        (docs/深度条件训练方案.md). After fill, before the chunk is denoised; 1 is not calling it."""
        for c in self.kv:
            c["v"][:, self.sink_tokens:c["local_end_int"]].mul_(scale)
            if "pq_vmax" in c:                    # the pre-quantised attention keeps V's bounds per block (LINGBOT_FP8)
                from lingbot.layers import sage_preq
                sage_preq.refresh(c, self.sink_tokens)

    # one step ------------------------------------------------------------------------------

    def loss(self, ro: Rollout, c: int, context: int, sigma_idx: int, cond=None, eps=None, generator=None,
             chunks=None):
        """The flow-matching loss of chunk c under one of the engine's noise levels. cond replaces the
        chunk's own depth condition (a zeroed region, a shuffled one, NO_INFORMATION). eps is the noise;
        evaluation passes it so that two models denoise the same x_t. chunks: what stands in the context
        instead of the chunks before c (fill)."""
        if not 1 <= c < ro.n_chunks:
            raise ValueError(f"chunk {c} is not in 1..{ro.n_chunks - 1}")
        self.fill(ro, c, context, chunks)
        # x_t and the target in float32, as the pipeline adds noise (lingbot_world.py: current_latent is
        # float32 there); the forward's autocast casts x_t, as it casts the pipeline's
        x0 = ro.x0[c].float()
        if eps is None:
            eps = torch.randn(x0.shape, dtype=torch.float32, device=self.device, generator=generator)
        sigma = self.sigma[sigma_idx].float()
        target = eps - x0
        x_t = (1 - sigma) * x0 + sigma * eps
        self.model.set_condition(ro.cond[c] if cond is None else cond)
        with self.autocast():
            out = dit_forward(self.model, x_t, self.t[sigma_idx], self.ctx, ro.y[c],
                              {"c2ws_plucker_emb": [ro.plucker[c:c + 1]]}, self.kv, self.cross,
                              c * self.chunk * self.fs, self.window_tokens)
        return (out.float() - target).square().mean()

    @torch.no_grad()
    def commit(self, x0, ro: Rollout, c: int, cond=None):
        """A generated chunk written into the cache the way the engine writes it after denoising
        (lingbot_world.py: x0 at t=0), over the keys and values the last denoising step left at chunk c.
        The next generate(cache_ready=True) goes on from there: a stream of the model's own chunks."""
        self.model.set_condition(ro.cond[c] if cond is None else cond)
        with self.autocast():
            dit_forward(self.model, x0, self.t_zero, self.ctx, ro.y[c],
                        {"c2ws_plucker_emb": [ro.plucker[c:c + 1]]}, self.kv, self.cross,
                        c * self.chunk * self.fs, self.window_tokens)

    @torch.no_grad()
    def generate(self, ro: Rollout, c: int, context: int, cond=None, generator=None, chunks=None,
                 cache_ready=False, context_scale=1.0):
        """Chunk c denoised from noise the way the engine does it (lingbot_world.py, the loop of
        generate): each step x0 = x - sigma_x0 * v, and between the steps fresh noise at the next level,
        x = (1 - sigma_noise) * x0 + sigma_noise * noise. Under the model as it is: eval_adapter.py (G2)
        runs the same noise through the adapter with one condition or another. Returns the last x0,
        [16, F, H, W] in the model's dtype. chunks: as in loss. cache_ready: the cache is what a commit
        left (the stream's own chunks), not what the recording has before c. context_scale: the rolling
        context's values are multiplied by it once the cache is filled (attenuate)."""
        if self.sigma_noise is None:
            raise ValueError("the schedule has no sigma_noise: generating needs the engine's own (real_model)")
        if not 1 <= c < ro.n_chunks:
            raise ValueError(f"chunk {c} is not in 1..{ro.n_chunks - 1}")
        if not cache_ready:
            self.fill(ro, c, context, chunks)
            if context_scale != 1.0:
                self.attenuate(context_scale)
        elif context_scale != 1.0:
            raise ValueError("context_scale needs the cache filled here: the one a commit left is not all context")
        self.model.set_condition(ro.cond[c] if cond is None else cond)
        x = torch.randn(ro.x0[c].shape, dtype=torch.float32, device=self.device, generator=generator)
        x0 = None
        with self.autocast():
            for k in range(len(self.t)):
                out = dit_forward(self.model, x, self.t[k], self.ctx, ro.y[c],
                                  {"c2ws_plucker_emb": [ro.plucker[c:c + 1]]}, self.kv, self.cross,
                                  c * self.chunk * self.fs, self.window_tokens)
                # the real model answers with a batch axis, the tiny one without: keep x's shape
                x0 = (x.double() - self.sigma[k] * out.double().reshape(x.shape)).to(out.dtype)
                if k < len(self.t) - 1:
                    noise = torch.randn(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
                    x = (1 - self.sigma_noise[k]) * x0 + self.sigma_noise[k] * noise
        return x0

    def trainable_parameters(self):
        if hasattr(self.model, "trainable_parameters"):
            return self.model.trainable_parameters()
        return [p for p in self.model.parameters() if p.requires_grad]
