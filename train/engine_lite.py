#!/usr/bin/env python3
"""The engine's DiT on any machine: importable without CUDA, a tiny random-init model for tests, and one
forward written the way the pipeline writes it (lingbot/pipelines/lingbot_world.py, generate()).

`reference/wan/modules/t5.py` calls `torch.cuda.current_device()` in a class definition, so a machine without
CUDA cannot import `wan.modules`, which the DiT imports for its norms and rope tables. The DiT itself has
nothing to do with T5 (the pipeline encodes the text once, on its own), so on such a machine this module puts
an empty stand-in for `wan.modules.t5` into sys.modules before anything imports it. The engine's source is
not modified. With CUDA present the real module loads and nothing is stubbed.

The functions here do not build the pipeline: no VAE, no T5, no presets, no torch.compile. They load or build
the DiT class alone and call it the way the pipeline's loop does, which is all training and the small-model
tests need. On the Mac:

    python3 -c "import sys; sys.path.insert(0, 'train'); import engine_lite; print(engine_lite.tiny_model())"
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENGINE = REPO / "third_party" / "lingbot-world-v2-realtime"

# Smallest i2v DiT that keeps the engine's layout: 36 input channels (16 latent + 20 y), patch (1, 2, 2),
# rope heads (dim / heads even, and its three parts add up). The attention window is the real model's (18
# latents, a 6-latent sink: 1.5 chunks), so what the trainer does with the cache is exercised as at full size.
TINY = dict(model_type="i2v", patch_size=(1, 2, 2), text_len=32, in_dim=36, dim=32, ffn_dim=64, freq_dim=16,
            text_dim=24, out_dim=16, num_heads=4, num_layers=2, local_attn_size=18, sink_size=6)


def _stub_t5() -> types.ModuleType:
    stub = types.ModuleType("wan.modules.t5")

    def refuse(self, *args, **kwargs):
        raise RuntimeError("T5 is a stand-in here: the pipeline encodes the text, not the DiT")

    for name in ("T5Decoder", "T5Encoder", "T5EncoderModel", "T5Model"):
        setattr(stub, name, type(name, (), {"__init__": refuse}))
    return stub


def import_engine():
    """Put the engine on sys.path (idempotent) and return (WanModelFast, the kv_cache module, get_plucker_embeddings).

    Without CUDA two more things are shimmed, in memory only. The paper's attention runs SDPA in bf16 by
    default and the blocks force float32 with `autocast('cuda')`, which is a no-op on a CPU: so on a machine
    without CUDA the two attention entry points the DiT calls are pointed at the float32 variant. Everything
    then runs in float32, which is also what the equality tests want.
    """
    for p in (str(ENGINE), str(ENGINE / "reference")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    cpu_only = not torch.cuda.is_available()
    if cpu_only and "wan.modules.t5" not in sys.modules:
        sys.modules["wan.modules.t5"] = _stub_t5()
    import lingbot.models.lingbot_world.transformer as dit_module
    from lingbot.models.lingbot_world.transformer import WanModelFast
    from lingbot.layers import kv_cache as kvc
    from wan.utils.cam_utils import get_plucker_embeddings
    if cpu_only and not getattr(dit_module, "_penelopeia_cpu_attention", False):
        from functools import partial
        from wan.modules import attention as paper_attention

        def flash_attention_fp32(q, k, v, k_lens=None, **kw):
            return paper_attention.attention(q, k, v, k_lens=k_lens, dtype=torch.float32)

        dit_module.attention = partial(dit_module.attention, dtype=torch.float32)
        dit_module.flash_attention = flash_attention_fp32
        dit_module._penelopeia_cpu_attention = True
    return WanModelFast, kvc, get_plucker_embeddings


def tiny_model(**overrides):
    """A random-init DiT of TINY's shape, about 100k parameters; runs on a CPU in well under a second.

    The engine's init_weights zeroes the output head (transformer.py:794, as diffusion models do), so straight
    after construction the model maps every input to zero and nothing downstream of the head is observable.
    A real checkpoint has a trained head; for the test model it is re-drawn here with a small normal.
    """
    import torch
    wan_model_fast, _, _ = import_engine()
    torch.manual_seed(0)
    m = wan_model_fast(**{**TINY, **overrides})
    torch.nn.init.normal_(m.head.head.weight, std=0.02)
    return m


def make_caches(model, kv_size, dtype=None, device=None):
    """The two caches the pipeline allocates before its loop (lingbot_world.py:416-426): the self-attention
    KV ring [1, kv_size tokens, heads, head_dim] per layer and the cross-attention K/V per layer."""
    import torch
    device = device or next(model.parameters()).device
    dtype = dtype or next(model.parameters()).dtype
    _, kvc, _ = import_engine()
    heads, head_dim = model.num_heads, model.dim // model.num_heads
    kv_cache = kvc.allocate(model.num_layers, [1, kv_size, heads, head_dim], dtype, device)
    cross = [{
        "k": torch.zeros([1, model.text_len, heads, head_dim], dtype=dtype, device=device),
        "v": torch.zeros([1, model.text_len, heads, head_dim], dtype=dtype, device=device),
        "is_init": torch.tensor(0, dtype=torch.int32, device=device),
    } for _ in range(model.num_layers)]
    return kv_cache, cross


def init_text(model, context, crossattn_cache):
    """Fill the cross-attention cache from the text context once (lingbot_world.py:428). context: [text_len, text_dim]."""
    model.init_crossattn_cache([context], crossattn_cache)


def plucker(rel_poses, Ks, img_h, img_w, lat_h, lat_w):
    """The camera condition as the pipeline builds it for a chunk (lingbot_world.py:477-482): framewise
    relative poses [F, 4, 4] and intrinsics [F, 4] -> the list the DiT takes under dit_cond_dict["c2ws_plucker_emb"]."""
    from einops import rearrange
    _, _, get_plucker_embeddings = import_engine()
    emb = get_plucker_embeddings(rel_poses, Ks, img_h, img_w)                      # [F, img_h, img_w, 6]
    emb = rearrange(emb, "f (h c1) (w c2) c -> (f h w) (c c1 c2)", c1=img_h // lat_h, c2=img_w // lat_w)
    return [rearrange(emb[None], "b (f h w) c -> b c f h w", f=rel_poses.shape[0], h=lat_h, w=lat_w)]


def intrinsics(k, img_h, img_w):
    """fx fy cx cy of the generated frame as the pipeline gets them (lingbot_world.py:376-378): k is [N, 4]
    in pixels of the 480p image the engine's intrinsics.npy describes (every row the same); the pipeline
    transforms them and keeps the first row. Returns [1, 4], the shape get_plucker_embeddings reads."""
    import torch
    import_engine()
    from wan.utils.cam_utils import get_Ks_transformed
    return get_Ks_transformed(torch.as_tensor(k).float(), height_org=480, width_org=832,
                              height_resize=img_h, width_resize=img_w, height_final=img_h, width_final=img_w)[0][None]


def dit_forward(model, x, t, context, y, dit_cond_dict, kv_cache, crossattn_cache, current_start, kv_size,
                cam_cache=None):
    """One call to the DiT, written as the pipeline's loop writes it (lingbot_world.py:483-494 and 512-513).

    x: [16, F, lat_h, lat_w] noisy latents; y: [20, F, lat_h, lat_w]; context: [text_len, text_dim]; t: [1] int64;
    current_start: token offset of this chunk; kv_size: tokens in the window. Returns [16, F, lat_h, lat_w].
    cam_cache is None, so the camera MLP runs on every call instead of being cached per chunk: the cache is
    filled in place, which does not mix with autograd, and it only saves a few small linears.
    """
    f, h, w = x.shape[-3:]
    frame_seqlen = h * w // 4
    out = model(x=[x], t=t, context=[context], seq_len=f * frame_seqlen, y=[y], dit_cond_dict=dit_cond_dict,
                kv_cache=kv_cache, crossattn_cache=crossattn_cache, current_start=current_start,
                max_attention_size=kv_size, frame_seqlen=frame_seqlen, cross_attn_first_call=False,
                cam_cache=cam_cache)
    return out[0]
