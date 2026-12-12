#!/usr/bin/env python3
"""The depth-conditioned adapter (D1): one more conditioning channel for the engine's DiT. The design,
the gates and the estimates are in docs/深度条件训练方案.md.

The DiT concatenates the noisy latents (16 channels) with y (20 channels: the 4-channel mask and the start
image's 16-channel VAE latent) and runs them through `patch_embedding` (lingbot/models/lingbot_world/
transformer.py, forward). This module appends DEPTH_CHANNELS channels of inverse depth to y and replaces
`patch_embedding` by its two halves: the original convolution, frozen and untouched, over the first 36
channels, and a zero-initialised convolution, the only thing that trains, over the depth channels. A
convolution over concatenated channels is the sum of the convolutions over the parts, so this is the same
function as "one 40-channel convolution with the new columns set to zero".

Three properties follow from the linearity and are what the tests check:

- a zero condition gives the base model's output, whatever the new weights are: the added term is
  new weights x depth channels;
- `scale` (alpha, ControlNet's conditioning scale) multiplies the added term; 0 is the base model;
- the depth convolution has no bias, so there is no term that a zero condition would not cancel.

Units. The model's world has a length unit u: the camera's translation is normalised so that full speed
covers 1 u per latent frame (renderer/src/camera/Camera.h, lingbot/play/control.py). Inverse depth q is in
1/u, clipped to [0, Q_MAX] (0.25 u and nearer is flattened; sky is 0; there is no far plane). The four
channels are a function of q averaged over each latent cell, and of nothing else, so the client only ever
has to produce that one average (to_latent_grid, the level-3 mip of a reversed-Z buffer in u):

    0  q                                    how near
    1  sky        1 - q / SKY_Q, in [0, 1]  where q is at the floor (Z > 50 u)
    2  |dq/du|     between neighbouring cells, the last column and row repeating their neighbour's step
    3  |dq/dv|

A cell where the client knows nothing is all zeros in the four channels, which the model reads as "no
information" because zeros never add anything. Occlusion culling in the renderer should use another
reduction of the same pyramid (the largest q in a cell, the nearest surface); the model gets the mean.

The engine is not modified: `pipe.model = DepthAdapter(pipe.model)`. The forward concatenates the depth
channels to y and calls the original forward; every other attribute is looked up on the original model.
Around a model the engine compiled as a whole (its fast preset) it is `OuterDepthAdapter(pipe.model)`:
the convolution goes inside before the first trace, the channels are joined outside it.

The adapter file (.npz) holds only the depth convolution's weights, 24,576 float32 values for the 1.3B
model. It is a derivative of weights licensed CC BY-NC-SA 4.0 and carries the same licence.

The other entry, `entry="cam"` (D1-d). The adapter above only adds a constant to each token's embedding
at layer 0, and what it learned is a texture one token wide (data/metrics/2026-12-13_D1_context). The
engine has a per-layer, multiplicative pathway already: the camera's. Per token the Plücker numbers are
384 channels x 4 latent cells = 1536 numbers; `patch_embedding_wancamctrl` (a Linear 1536 -> dim) and a
two-layer MLP embed them, and every block has its own camera MLP that turns that embedding into a scale
and a shift per token, applied after self-attention (`x = (1 + cam_scale) * x + cam_shift`). So the same
four channels go in beside the camera: `cam_condition` appends them to the camera tensor (384 -> 388
channels, the same (channel, cell) order per token), and `CamDepthAdapter` replaces that Linear by its two
halves: the original, frozen, and a zero-initialised `nn.Linear(16 -> dim)` over the depth numbers, the
only thing that trains (16 x 1536 = 24,576 values, as above). The depth then runs through the whole
pretrained camera pathway, all the blocks' FiLMs. The three properties above hold unchanged, and a
forward without a depth condition does not touch the camera tensor at all.

    CamDepthAdapter(pipe.model)  or  attach(model, "cam");  OuterDepthAdapter(pipe.model, entry="cam")

The files carry the entry in their metadata (`entry`: "cam"; D1's files have none, which reads as "patch").
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEPTH_CHANNELS = 4
Q_MAX = 4.0        # inverse depth is clipped to [0, Q_MAX]: 1 / Q_MAX = 0.25 u is the near plane
SKY_Q = 0.02       # q below this is sky: Z > 1 / SKY_Q = 50 u
VAE_STRIDE = 8     # VAE spatial stride: 832x464 pixels -> 104x58 latent cells
FORMAT = 1
ENTRIES = ("patch", "cam")
CAMERA_CONTROL_DIM = 6   # the Plücker numbers per pixel (wan/utils/cam_utils.py: get_plucker_embeddings)
LICENCE = "CC BY-NC-SA 4.0 (derivative of LingBot-World 2.0 weights)"


def to_latent_grid(q_full: torch.Tensor, factor: int = VAE_STRIDE) -> torch.Tensor:
    """Box-average over factor x factor pixels: [..., H, W] -> [..., H / factor, W / factor].

    This is the one operator shared by training labels and the client's rendering of its height map. H and W
    must be multiples of factor.
    """
    *lead, h, w = q_full.shape
    if h % factor or w % factor:
        raise ValueError(f"{q_full.shape[-2:]} is not a multiple of {factor}")
    grid = F.avg_pool2d(q_full.reshape(-1, 1, h, w), factor)
    return grid.reshape(*lead, h // factor, w // factor)


def depth_channels(q_lat: torch.Tensor, q_max: float = Q_MAX, sky_q: float = SKY_Q) -> torch.Tensor:
    """The four channels from inverse depth at the latent grid: [..., H, W] -> [..., 4, H, W]."""
    q = q_lat.clamp(0.0, q_max)
    sky = (1.0 - q / sky_q).clamp(0.0, 1.0)
    du = (q[..., 1:] - q[..., :-1]).abs()                 # the last column repeats its neighbour's step
    du = torch.cat([du, du[..., -1:]], dim=-1)
    dv = (q[..., 1:, :] - q[..., :-1, :]).abs()
    dv = torch.cat([dv, dv[..., -1:, :]], dim=-2)
    return torch.stack([q, sky, du, dv], dim=-3)


def sequence_condition(q_seq: torch.Tensor) -> torch.Tensor:
    """Inverse depth for a chunk's latents [F, H, W] -> the condition [4, F, H, W], laid out like y."""
    return depth_channels(q_seq).transpose(0, 1)


def zero_region(cond: torch.Tensor, rng, max_fraction: float = 0.5) -> torch.Tensor:
    """A copy of a condition [4, F, H, W] with one region zeroed on every frame: a band of columns (a sector
    of the view) or a rectangle. Training sees this, so that at play time a place the client's map has
    never reached is not something new."""
    out = cond.clone()
    _, _, h, w = out.shape
    if rng.random() < 0.5:
        a = rng.randrange(w)
        out[..., :, a:a + rng.randint(1, max(1, int(w * max_fraction)))] = 0
    else:
        r, c = rng.randrange(h), rng.randrange(w)
        out[..., r:r + rng.randint(1, max(1, int(h * max_fraction))),
            c:c + rng.randint(1, max(1, int(w * max_fraction)))] = 0
    return out


class SplitPatchEmbedding(nn.Module):
    """The frozen convolution over the original channels plus the trainable one over the depth channels."""

    def __init__(self, conv: nn.Conv3d, depth_conv: nn.Conv3d):
        super().__init__()
        self.base_conv = conv
        self.depth_conv = depth_conv
        self.n_base = conv.in_channels

    # The engine reads patch_embedding.weight.device to find its device at the top of every forward.
    # These are the frozen convolution's; widened_weights() is the single equivalent convolution.
    @property
    def weight(self):
        return self.base_conv.weight

    @property
    def bias(self):
        return self.base_conv.bias

    def forward(self, x):
        out = self.base_conv(x[:, :self.n_base])
        if x.shape[1] > self.n_base:
            out = out + self.depth_conv(x[:, self.n_base:])
        return out


class SplitCamEmbedding(nn.Module):
    """The frozen camera Linear over the Plücker numbers plus the trainable one over the depth numbers.
    The DiT hands it [1, tokens, 1536 + 16]; a forward with the bare 1536 runs the frozen half alone."""

    def __init__(self, linear: nn.Linear, depth_linear: nn.Linear):
        super().__init__()
        self.base_linear = linear
        self.depth_linear = depth_linear
        self.n_base = linear.in_features

    @property
    def weight(self):
        return self.base_linear.weight

    @property
    def bias(self):
        return self.base_linear.bias

    def forward(self, x):
        out = self.base_linear(x[..., :self.n_base])
        if x.shape[-1] > self.n_base:
            out = out + self.depth_linear(x[..., self.n_base:])
        return out


def cam_condition(cam: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    """The camera tensor the DiT takes [1, C, F, lat_h, lat_w] with the condition [channels, F, lat_h, lat_w]
    appended as channels. The DiT's rearrange makes a token's vector (channel, cell) with the channels
    outermost, so the token's depth numbers follow its 1536 camera numbers, four a channel."""
    if cond.shape[-3:] != cam.shape[-3:]:
        raise ValueError(f"condition is {tuple(cond.shape)}, the camera tensor {tuple(cam.shape)}")
    return torch.cat([cam, cond.to(device=cam.device, dtype=cam.dtype)[None]], dim=1)


class DepthAdapter(nn.Module):
    ENTRY = "patch"

    def __init__(self, base: nn.Module, channels: int = DEPTH_CHANNELS):
        super().__init__()
        self.channels = channels
        self.base = base
        self._install()
        self.depth = None       # [channels, F, lat_h, lat_w], set before a forward
        self.scale = 1.0        # alpha

    def _install(self):
        """Put the trainable half into the model. The depth weights stay float32 on the base's device: the
        optimiser keeps small updates that bf16 would round away, and autocast casts them to the base's
        dtype in every forward. (On the GPU they have to be created here already: a CPU weight is not cast
        by autocast, and the first real-model run failed on exactly that.)"""
        conv = self.base.patch_embedding
        if not isinstance(conv, nn.Conv3d):
            raise TypeError(f"patch_embedding is {type(conv).__name__}, expected nn.Conv3d")
        if isinstance(conv, SplitPatchEmbedding):
            raise TypeError("the model already carries an adapter")
        depth_conv = nn.Conv3d(self.channels, conv.out_channels, kernel_size=conv.kernel_size,
                               stride=conv.stride, bias=False, device=conv.weight.device)
        nn.init.zeros_(depth_conv.weight)
        self.base.patch_embedding = SplitPatchEmbedding(conv, depth_conv)

    # the condition -------------------------------------------------------------------------

    @property
    def depth_weight(self) -> torch.Tensor:
        return self.base.patch_embedding.depth_conv.weight

    def base_inputs(self) -> int:
        """How many numbers the frozen half reads a token (the depth numbers come after them)."""
        return self.base.patch_embedding.n_base

    def trainable_parameters(self):
        return [self.depth_weight]

    def set_condition(self, cond: torch.Tensor):
        """cond: [channels, F, lat_h, lat_w], the output of sequence_condition or a variant of it."""
        if cond.shape[0] != self.channels:
            raise ValueError(f"condition has {cond.shape[0]} channels, the adapter takes {self.channels}")
        self.depth = cond
        return self

    def set_depth(self, q_seq: torch.Tensor):
        """q_seq: inverse depth at the latent grid [F, lat_h, lat_w]."""
        return self.set_condition(sequence_condition(q_seq))

    def clear(self):
        self.depth = None
        return self

    def _with_depth(self, y):
        depth = self.depth
        if depth is None:
            return y
        return [torch.cat([v, (depth * self.scale).to(device=v.device, dtype=v.dtype)], dim=0) for v in y]

    # the forward ---------------------------------------------------------------------------

    def call(self, model, x, t, *args, **kwargs):
        """model's answer to this forward with the depth channels joined to y. The engine calls
        model(x=[...], t=..., cross_attn_first_call=False, **kwargs) with y among the keywords; y is also
        accepted as the fifth positional argument, where the DiT declares it."""
        if len(args) >= 3:
            args = (*args[:2], self._with_depth(args[2]), *args[3:])
        elif "y" in kwargs:
            kwargs["y"] = self._with_depth(kwargs["y"])
        return model(x, t, *args, **kwargs)

    def forward(self, x, t, *args, **kwargs):
        return self.call(self.base, x, t, *args, **kwargs)

    def __getattr__(self, name):
        # init_crossattn_cache, config, blocks, decoder_stream, ...: everything that is not the adapter's is the
        # base's. The base itself and nn.Module's own lookups go to nn.Module.
        base = self._modules.get("base")
        if base is not None and name != "base":
            return getattr(base, name)
        return super().__getattr__(name)

    def restore(self):
        """Put the original convolution back and return the base model."""
        self.base.patch_embedding = self.base.patch_embedding.base_conv
        return self.base

    # files -----------------------------------------------------------------------------------

    def state(self, **extra) -> dict:
        w = self.depth_weight.detach().float().cpu().numpy()
        meta = dict(format=FORMAT, entry=self.ENTRY, channels=self.channels, q_max=Q_MAX, sky_q=SKY_Q,
                    latent_factor=VAE_STRIDE, base_inputs=self.base_inputs(), licence=LICENCE, **extra)
        return dict(weight=w, meta=np.array(json.dumps(meta, ensure_ascii=False)))

    def save(self, path, **extra):
        np.savez(path, **self.state(**extra))

    def load(self, path_or_state):
        """Load the depth weights from an .npz written by save(). The metadata must match this adapter: a
        file of the other entry is refused (its weights have another shape and another meaning)."""
        state = np.load(path_or_state) if not isinstance(path_or_state, dict) else path_or_state
        meta = json.loads(str(state["meta"]))
        w = torch.from_numpy(np.array(state["weight"], dtype=np.float32))
        if tuple(w.shape) != tuple(self.depth_weight.shape):
            raise ValueError(f"file has weight {tuple(w.shape)}, this adapter takes {tuple(self.depth_weight.shape)}")
        entry = meta.get("entry", "patch")             # D1's files predate the entry
        if entry != self.ENTRY:
            raise ValueError(f"file is of the {entry} entry, this adapter is of the {self.ENTRY} entry")
        for key in ("channels", "q_max", "sky_q", "latent_factor"):
            expected = dict(channels=self.channels, q_max=Q_MAX, sky_q=SKY_Q, latent_factor=VAE_STRIDE)[key]
            if meta.get(key) != expected:
                raise ValueError(f"file has {key}={meta.get(key)!r}, this adapter uses {expected!r}")
        with torch.no_grad():
            self.depth_weight.copy_(w.to(self.depth_weight.device))
        return meta

    @staticmethod
    def read_meta(path) -> dict:
        return json.loads(str(np.load(path)["meta"]))

    @staticmethod
    def read_entry(path) -> str:
        """The entry an adapter file is of: .npz from its metadata; state.pt and .npy from the weight's
        shape (the patch entry's is [dim, 4, 1, 2, 2], the camera entry's [dim, 16])."""
        path = Path(path)
        if path.suffix == ".npz":
            return json.loads(str(np.load(path)["meta"])).get("entry", "patch")
        w = torch.load(path, map_location="cpu", weights_only=True)["weight"] if path.suffix == ".pt" \
            else np.load(path)
        return "cam" if w.ndim == 2 else "patch"

    def widened_weights(self):
        """(weight, bias) of the single convolution that equals this adapter: [dim, 36 + channels, pt, ph, pw]."""
        split = self.base.patch_embedding
        return (torch.cat([split.base_conv.weight, self.depth_weight], dim=1), split.base_conv.bias)


class CamDepthAdapter(DepthAdapter):
    """entry="cam": the condition goes in beside the camera numbers and through every block's camera FiLM
    (the module docstring). Same condition, scale, files and lookups as DepthAdapter; what changes is
    where the model is opened and what the forward hands on."""

    ENTRY = "cam"

    def _install(self):
        linear = self.base.patch_embedding_wancamctrl
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"patch_embedding_wancamctrl is {type(linear).__name__}, expected nn.Linear")
        if isinstance(linear, SplitCamEmbedding):
            raise TypeError("the model already carries an adapter")
        cells = int(np.prod(self.base.patch_size))       # latent cells a token: the depth numbers a token gets
        if linear.in_features != CAMERA_CONTROL_DIM * 64 * cells:
            raise ValueError(f"the camera Linear reads {linear.in_features} numbers a token, the patch has {cells}")
        depth_linear = nn.Linear(self.channels * cells, linear.out_features, bias=False,
                                 device=linear.weight.device)     # float32, on the device: as _install above
        nn.init.zeros_(depth_linear.weight)
        self.base.patch_embedding_wancamctrl = SplitCamEmbedding(linear, depth_linear)

    @property
    def depth_weight(self) -> torch.Tensor:
        return self.base.patch_embedding_wancamctrl.depth_linear.weight

    def base_inputs(self) -> int:
        return self.base.patch_embedding_wancamctrl.n_base

    def _with_camera(self, dit_cond_dict):
        depth = self.depth
        if depth is None or not dit_cond_dict or "c2ws_plucker_emb" not in dit_cond_dict:
            return dit_cond_dict
        cams = dit_cond_dict["c2ws_plucker_emb"]
        if len(cams) != 1:
            raise ValueError(f"the camera condition holds {len(cams)} samples, the adapter has one condition")
        return {**dit_cond_dict, "c2ws_plucker_emb": [cam_condition(cams[0], depth * self.scale)]}

    def call(self, model, x, t, *args, **kwargs):
        """model's answer to this forward with the depth channels appended to the camera tensor. The
        engine passes dit_cond_dict by keyword; it is also the sixth positional argument of the DiT."""
        if len(args) >= 4:
            args = (*args[:3], self._with_camera(args[3]), *args[4:])
        elif "dit_cond_dict" in kwargs:
            kwargs["dit_cond_dict"] = self._with_camera(kwargs["dit_cond_dict"])
        return model(x, t, *args, **kwargs)

    def restore(self):
        """Put the original Linear back and return the base model."""
        self.base.patch_embedding_wancamctrl = self.base.patch_embedding_wancamctrl.base_linear
        return self.base

    def widened_weights(self):
        """(weight, bias) of the single Linear that equals this adapter: [dim, 1536 + 16]."""
        split = self.base.patch_embedding_wancamctrl
        return (torch.cat([split.base_linear.weight, self.depth_weight], dim=1), split.base_linear.bias)


def attach(base: nn.Module, entry: str = "patch", channels: int = DEPTH_CHANNELS) -> DepthAdapter:
    """The adapter of `entry` around the model: "patch" is DepthAdapter, "cam" CamDepthAdapter."""
    if entry == "cam":
        return CamDepthAdapter(base, channels)
    if entry == "patch":
        return DepthAdapter(base, channels)
    raise ValueError(f"no entry {entry!r}: one of {ENTRIES}")


class OuterDepthAdapter(nn.Module):
    """For a model the engine has compiled as a whole: the fast preset does (LINGBOT_TORCH_COMPILE=1, so
    pipe.model is torch.compile's OptimizedModule, and calling the module inside it would run eager code).
The convolution is replaced inside it, before the first trace; the condition is joined to y out
here, so the compiled graph sees the four channels more and the blocks stay compiled. Used as
DepthAdapter: set_depth, set_condition, scale, depth_weight, load; pipe.model = OuterDepthAdapter(pipe.model).
With entry="cam" it is CamDepthAdapter inside (the Linear replaced before the first trace) and the
condition is appended to the camera tensor out here.
"""

    def __init__(self, top: nn.Module, entry: str = "patch"):
        super().__init__()
        if getattr(top, "_orig_mod", None) is None:
            raise TypeError("not a model torch.compile wraps: wrap it with DepthAdapter")
        self.top = top
        self.inner = attach(top._orig_mod, entry)

    def forward(self, x, t, *args, **kwargs):
        return self.inner.call(self.top, x, t, *args, **kwargs)

    @property
    def scale(self):
        return self.inner.scale

    @scale.setter
    def scale(self, value):                 # nn.Module.__setattr__ would keep it out here, where nothing reads it
        self.inner.scale = value

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)                   # top and inner: nn.Module's own lookups
        except AttributeError:
            inner = self._modules.get("inner")
            if inner is not None:
                return getattr(inner, name)                   # set_depth, scale, depth_weight, load, config, ...
            raise
