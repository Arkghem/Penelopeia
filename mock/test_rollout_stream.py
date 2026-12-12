#!/usr/bin/env python3
"""The engine patch bridge/engine_patches/rollout_stream.patch, checked on the CPU: no GPU, no weights.

The patch adds LINGBOT_ROLLOUT_STREAM=1 to the engine's generate() (lingbot/pipelines/lingbot_world.py):
with it a rollout allocates per chunk instead of for the whole rollout, so VRAM does not grow with frame_num
and one rollout can run to the position table's limit. It is the one place this project changes the engine's
source, so it is checked the way the engine checks its own wiring (tests/pipeline_wiring_harness.py: a tiny
random DiT and a mock VAE and T5, the real generate()):

  - the switch off is the unpatched engine, bit for bit: the patch is reversed on a copy of the engine and
    the two run the same case;
  - the switch on is the switch off, bit for bit: same DiT call sequence, same latents into the decoder. The
    mock encoder answers black frames the way the real one does (the latents settle), which is what the patch
    assumes; a long rollout is checked too, since that is the point;
  - the switch on encodes 4 * anchor + 1 frames of the start image, not one frame per frame of the rollout;
  - with an encoder whose latents do not settle in time the patch refuses instead of feeding later chunks a
    conditioning the stock loop never gives them;
  - past the position table it says so before the model fails on a shape error.

Run: python3 -m unittest discover -s mock -p "test_rollout_stream.py" -v
The file is also the probe the tests launch (one process per engine tree, the cases in a JSON list):

  python3 mock/test_rollout_stream.py <engine dir> cases.json out.pt
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "third_party" / "lingbot-world-v2-realtime"
PATCH = ROOT / "bridge" / "engine_patches" / "rollout_stream.patch"
PIPELINE = Path("lingbot") / "pipelines" / "lingbot_world.py"
# lingbot/pipelines/lingbot_world.py at the engine's commit 89e8b7f, before the patch
PRISTINE_SHA1 = "4cc4c8cc306b74123a61743ec0cf94a45d27b9f8"
FLAG = "LINGBOT_ROLLOUT_STREAM"

CFG = dict(model_type="i2v", patch_size=(1, 2, 2), text_len=8, in_dim=36, dim=64, ffn_dim=128, freq_dim=64,
           text_dim=32, out_dim=16, num_heads=2, num_layers=2, local_attn_size=9, sink_size=2, qk_norm=True,
           cross_attn_norm=True, eps=1e-6)                                   # the engine harness's tiny model
PROMPT = "a tiny test world"
H, W = 64, 96


def probe(engine: Path, cases: list[dict], out: Path) -> None:
    """Run generate() once per case on a fresh pipeline and torch.save what flowed through it, in order."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import numpy as np
    import torch
    import torch.nn.functional as F

    torch.cuda.current_device = lambda: 0   # the paper's t5.py evaluates this at import; nothing here touches CUDA
    for p in (engine, engine / "reference"):    # `wan` lives under reference/ until the package is installed
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import lingbot.models.lingbot_world.transformer as M
    import lingbot.pipelines.lingbot_world as I
    from wan.configs import WAN_CONFIGS
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    def sdpa(q, k, v, *args, **kwargs):    # [B, L, H, D]; stands in for FlashAttention/SageAttention on CPU
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).contiguous()

    class MockVAE:
        """Stands in for the encoder. The latent frames come from a fixed generator, so a longer clip extends
        a shorter one, as with an encoder that is causal in time. kind="settling": from latent frame `settle`
        - 1 on every frame is that frame, the response to black frames the real encoder has too."""

        def __init__(self, log, kind, settle):
            self.log, self.kind, self.settle = log, kind, settle

        def encode(self, videos):
            c, f, h, w = videos[0].shape
            self.log.setdefault("vae_encode_in", []).append(list(videos[0].shape))
            n = (f - 1) // 4 + 1
            # drawn frame first, so every latent frame is the same in a longer clip (the real encoder is
            # causal in time); drawn channel first, a longer clip would change every channel but the first
            y = torch.randn(max(n, self.settle), 16, h // 8, w // 8, generator=torch.Generator().manual_seed(11))
            y = y.permute(1, 0, 2, 3)
            if self.kind == "settling":
                y = torch.concat([y[:, :self.settle - 1], y[:, self.settle - 1:self.settle].expand(-1, n - self.settle + 1, -1, -1)],
                                 dim=1)
            return [y[:, :n].contiguous()]

    class MockDecoder:
        def __init__(self, log):
            self.log = log

        def decode(self, z):
            self.log["decoded_latents"] = z.detach().clone()
            t, h, w = z.shape[1:]
            return torch.zeros(3, 1 + 4 * (t - 1), 8 * h, 8 * w) + z.mean()

    cfg = WAN_CONFIGS["i2v-1.3B"]
    action = tempfile.mkdtemp(prefix="rollout_stream_action_")
    np.save(os.path.join(action, "poses.npy"), np.tile(np.eye(4), (4100, 1, 1)))
    shutil.copy(engine / "examples" / "03" / "intrinsics.npy", os.path.join(action, "intrinsics.npy"))
    from PIL import Image
    img = Image.fromarray(np.random.default_rng(5).integers(0, 255, (H, W, 3), dtype=np.uint8))
    os.environ.update({"LINGBOT_DIT_FUSION": "1", "LINGBOT_SYNCFREE": "1"})
    M.attention = M.flash_attention = sdpa
    key = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
    results = []
    for case in cases:
        log, calls = {}, []
        for name in (FLAG, FLAG + "_ANCHOR"):
            os.environ.pop(name, None)
        if case.get("on"):
            os.environ[FLAG] = "1"
        if case.get("anchor") is not None:
            os.environ[FLAG + "_ANCHOR"] = str(case["anchor"])
        torch.manual_seed(0)
        model = M.WanModelFast(**CFG)
        torch.nn.init.normal_(model.head.head.weight, std=0.02)  # init_weights zeroes it
        model.eval().requires_grad_(False)
        forward = model.forward

        def counting_forward(*a, **kw):
            kv = kw["kv_cache"][0]
            calls.append((float(kw["t"].float().reshape(-1)[0]), kw["current_start"], kw.get("cam_first_call"),
                          kv["global_end_int"], kv["local_end_int"]))
            return forward(*a, **kw)
        model.forward = counting_forward
        pipe = object.__new__(I.LingBotWorldPipeline)
        poses = case.get("poses", False)

        def provider(chunk_id, n_latents):   # a slow walk: every latent frame 0.5 forward, OpenCV axes
            rel = np.tile(np.eye(4, dtype=np.float32), (n_latents, 1, 1))
            rel[:, 2, 3] = 0.5
            return rel
        pipe.__dict__.update(
            device=torch.device("cpu"), config=cfg, rank=0, t5_cpu=True, num_train_timesteps=cfg.num_train_timesteps,
            param_dtype=torch.float32, pipe_dtype=torch.float32, local_attn_size=CFG["local_attn_size"],
            sink_size=CFG["sink_size"], vae_stride=cfg.vae_stride, patch_size=cfg.patch_size, model=model,
            scheduler=FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps, shift=1,
                                                  use_dynamic_shifting=False),
            vae=MockVAE(log, case.get("vae", "random"), int(case.get("settle", 1))), frame_sink=None,
            pose_provider=provider if poses else None, chunk_gate=None, _y_cache=None,
            _t5_cache={key: [torch.randn(CFG["text_len"], CFG["text_dim"], generator=torch.Generator().manual_seed(3))]},
            _t5_disk_cache_dir="/nonexistent", text_encoder=None, decoder=MockDecoder(log),
            decoder_device=torch.device("cpu"), split_decoder=False)
        calls_out = []
        try:
            with torch.no_grad():
                video = pipe.generate(PROMPT, img, action, chunk_size=4, max_area=H * W, frame_num=int(case["frames"]),
                                      timesteps_index=[0, 250, 500, 750], shift=5.0, seed=42, offload_model=False,
                                      max_sequence_length=CFG["text_len"])
            log["video"] = video.detach().clone()
            log["error"] = None
        except (RuntimeError, ValueError) as e:
            log["error"] = f"{type(e).__name__}: {e}"
        results.append(dict(case=case, calls=calls, **log))
    torch.save(results, out)


STOCK_CASE = dict(frames=61, vae="random", on=False)                     # the engine harness's own case
SHORT = dict(frames=61, vae="settling", settle=6, poses=True, anchor=17)  # 4 chunks
LONG = dict(SHORT, frames=389)                                          # rounds down to 381 frames: 96 latents, 24 chunks
DEFAULT_ANCHOR_CASE = dict(SHORT, frames=389, on=True, anchor=None)      # the patch's default anchor, whatever it is
CASES = [STOCK_CASE, dict(SHORT, on=False), dict(SHORT, on=True), dict(LONG, on=False), dict(LONG, on=True),
         dict(frames=61, vae="settling", settle=12, poses=True, anchor=9, on=True),   # settles too late for its anchor
         dict(frames=4200, vae="settling", settle=6, poses=True, on=True),            # past the position table
         DEFAULT_ANCHOR_CASE]
STOCK_CASES = [STOCK_CASE, dict(SHORT, on=False)]                        # the switch off, without and with a pose provider


class RolloutStreamTest(unittest.TestCase):
    """The probe runs twice for the whole class, once per engine tree: the imports and the env are per process."""

    @classmethod
    def setUpClass(cls):
        if not (ENGINE / PIPELINE).exists() or importlib.util.find_spec("torch") is None:
            raise unittest.SkipTest("needs the engine source and torch: the pipeline's CPU stand-ins")
        cls._tmp = tempfile.TemporaryDirectory(prefix="rollout_stream_")
        cls.tmp = Path(cls._tmp.name)
        cls.ours = cls.run_probe_static(ENGINE, CASES)
        cls.stock = cls.run_probe_static(cls.unpatched_engine_static(), STOCK_CASES)

    @classmethod
    def unpatched_engine_static(cls) -> Path:
        """A copy of the engine with the patch reversed. Skips when there is nothing to reverse it with."""
        if shutil.which("patch") is None:
            raise unittest.SkipTest("needs the patch command to reverse the engine patch on a copy")
        stock = cls.tmp / "stock"
        if not stock.exists():
            shutil.copytree(ENGINE, stock, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            if sha1(stock / PIPELINE) != PRISTINE_SHA1:
                with open(PATCH, encoding="utf-8") as f:
                    subprocess.run(["patch", "-R", "-p1", "-s"], cwd=stock, stdin=f, check=True)
            if sha1(stock / PIPELINE) != PRISTINE_SHA1:
                raise RuntimeError(f"the copy's {PIPELINE} is not the engine at 89e8b7f after reversing the patch")
        return stock

    @classmethod
    def run_probe_static(cls, engine: Path, cases: list[dict]) -> list[dict]:
        out = cls.tmp / (hashlib.sha1(json.dumps([str(engine), cases]).encode()).hexdigest()[:12] + ".pt")
        case_file = out.with_suffix(".json")
        case_file.write_text(json.dumps(cases))
        # Other tests in this process leave LINGBOT_* variables in os.environ (the stand-in model's switches);
        # the probe sets what its cases need, so it starts without any of them.
        env = {k: v for k, v in os.environ.items() if not k.startswith("LINGBOT_")}
        env["PYTHONWARNINGS"] = "ignore"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(engine), str(case_file), str(out)],
                       check=True, cwd=cls.tmp, env=env, capture_output=True, text=True)
        return torch_load(out)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def assert_same(self, got: dict, ref: dict, what: str, encoder: bool = True):
        """Same DiT call sequence, latents into the decoder and video. encoder: also the same input to the
        encoder, which the switch on deliberately changes (a short clip instead of the whole rollout)."""
        self.assertIsNone(got["error"], f"{what}: {got['error']}")
        self.assertIsNone(ref["error"], f"{what}: {ref['error']}")
        self.assertEqual(got["calls"], ref["calls"], f"{what}: the DiT call sequence changed")
        if encoder:
            self.assertEqual(got["vae_encode_in"], ref["vae_encode_in"], f"{what}: the encoder saw other inputs")
        self.assertTrue(torch_equal(got["decoded_latents"], ref["decoded_latents"]), f"{what}: latents into the decoder changed")
        self.assertTrue(torch_equal(got["video"], ref["video"]), f"{what}: the video changed")

    def test_switch_off_is_the_unpatched_engine(self):
        self.assert_same(self.ours[0], self.stock[0], "switch off, the engine harness's case")
        self.assert_same(self.ours[1], self.stock[1], "switch off, with a pose provider")

    def test_switch_on_is_the_switch_off(self):
        off_s, on_s, off_l, on_l = self.ours[1:5]
        self.assert_same(on_s, off_s, "switch on, 4 chunks", encoder=False)
        self.assert_same(on_l, off_l, "switch on, 24 chunks", encoder=False)
        self.assertEqual(len(on_l["calls"]), 24 * 5, "a DiT call per denoising step and the cache write")

    def test_switch_on_encodes_a_short_clip(self):
        off_l, on_l = self.ours[3:5]
        self.assertEqual(off_l["vae_encode_in"], [[3, 381, H, W]])
        self.assertEqual(on_l["vae_encode_in"], [[3, 4 * 17 + 1, H, W]], "the anchor, whatever the rollout's length")
        # the default anchor is 31 latent frames: on the 1.3B checkpoint the black frames' latent stops
        # changing, to the bit, at latent frame 29 (bridge/rollout_stream_check.py)
        default = self.ours[7]
        self.assertIsNone(default["error"], default["error"])
        self.assertEqual(default["vae_encode_in"], [[3, 4 * 31 + 1, H, W]])

    def test_refuses_when_the_latents_have_not_settled(self):
        got = self.ours[5]
        self.assertIsNotNone(got["error"])
        self.assertIn("LINGBOT_ROLLOUT_STREAM", got["error"])
        self.assertIn("settled", got["error"])
        self.assertNotIn("decoded_latents", got)

    def test_says_so_past_the_position_table(self):
        got = self.ours[6]
        self.assertIsNotNone(got["error"])
        self.assertIn("position table", got["error"])
        self.assertIn("4093", got["error"])
        self.assertNotIn("decoded_latents", got)


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def torch_load(path: Path):
    import torch
    return torch.load(path, weights_only=False)


def torch_equal(a, b) -> bool:
    import torch
    return a.shape == b.shape and torch.equal(a, b)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__.split("Run:")[1])
    probe(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3]))
