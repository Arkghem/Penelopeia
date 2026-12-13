#!/usr/bin/env python3
"""Record raw chunks from the live engine for offline replay (appendix A of protocol/PROTOCOL.md).

Runs on the GPU pod, inside the engine's virtual environment:

    cd lingbot-world-v2-realtime && . .venv/bin/activate
    python /path/to/Penelopeia/bridge/record_chunks.py --out ~/recordings/g1_lake --seconds 120
    python /path/to/Penelopeia/bridge/record_chunks.py --out /tmp/dry --dry     # CPU stand-in, ~10 s

It wires the pipeline the way the non-dry branch of `cmd_play` does in lingbot/cli.py (same
environment, build_pipe, LiveSource, InputState) and taps W on the headless schedule, but instead
of presenting frames it writes them to disk with their timing. The model, the pacing and the input
model are the engine's; only the wiring and the writing are ours.

For the depth adapter's training set (D1, docs/深度条件训练方案.md) three more things can be saved,
each with its switch and each leaving the files above untouched:

    --save-poses    poses.jsonl: for every chunk, the 4 relative poses [4, 4, 4] the model was given
    --save-latents  latents/chunk_NNNNNN.npy: float16 [16, 4, lat_h, lat_w], the x0 the engine decoded
                    and wrote into its KV cache (x0 = x_t - sigma * v, as the pipeline's loop computes it)
    --save-start    start.png: the first frame the rollout starts from, and its size in session.json
                    (with --save-latents) anchor/y_rollout_NNNN.npy: the y of every chunk of the rollout,
                    float16 [20, latents, lat_h, lat_w]

The latents come from a wrapper around pipe.model: the fourth forward of every chunk is the last
denoising step, the fifth writes the cache at t = 0. Both are checked against the schedule, so a
change in the engine's loop ends the recording with an error instead of mislabelling the data.

The y matters as much: the pipeline concatenates the mask with the VAE's encoding of the start image
followed by black frames and slices it per chunk, so a chunk after the first gets the mask's zeros and
large latents, not zeros. Training on x0 with a zero y in their place is not what the engine saw.

--route picks the scripted input (--keys script): the engine's taps of W, a straight walk, a walk
while turning, a look-left-right sweep, a walk of 8 s, a turn of 180 degrees and a look back, the same
walk and turn followed by a walk back along the way, or a walk of 8 s followed by a walk back the way
it came still facing where it was going (G3's revisit protocols: in these scenes the camera is 22 to
26 m up and only sees the ground 47 u ahead, so what a turned-around camera looks at was never seen).

Written against kaarelkaarelson/lingbot-world-v2-realtime at commit 89e8b7f (read on 2026-12-07).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

PROTOCOL_VERSION = 1

# scripted routes: (seconds from the start of the rollout, keys held) until the next entry
ROUTES = {
    "w": "the engine's headless schedule: W for 0.4 s every 2.5 s",
    "forward": "W held: a straight walk",
    "turn": "W and Right held: a walk while turning at full rate",
    "sweep": "W held, looking left and right for 4 s each",
    "lookback": "W for 8 s, Right for 4 s (180 degrees), then standing and looking back",
    "walkback": "W for 8 s, Right for 4 s (180 degrees), then W: walking back the way it came",
    "return": "W for 8 s, then S: back the way it came, still facing where it was going",
    "lookaway": "W for 8 s, Right for 2 s (90 degrees), 3 s still, Left for 2 s, then standing: the view \
comes back after 7 s out of the attention window",
    "none": "no input",
}
LOOKBACK = [(8.0, {"KeyW"}), (12.0, {"ArrowRight"}), (float("inf"), set())]
WALKBACK = LOOKBACK[:2] + [(float("inf"), {"KeyW"})]
RETURN = [(8.0, {"KeyW"}), (float("inf"), {"KeyS"})]
LOOKAWAY = [(8.0, {"KeyW"}), (10.0, {"ArrowRight"}), (13.0, set()), (15.0, {"ArrowLeft"}), (float("inf"), set())]
SWEEP_SECONDS = 4.0


def route_keys(route: str, t: float) -> set:
    """The keys a scripted route holds `t` seconds after the start of a rollout."""
    if route == "w":                                    # lingbot/play/window.py: SCRIPT_TAP_*
        return {"KeyW"} if t >= 0.1 and (t - 0.1) % 2.5 < 0.4 else set()
    if route == "forward":
        return {"KeyW"}
    if route == "turn":
        return {"KeyW", "ArrowRight"}
    if route == "sweep":
        return {"KeyW", "ArrowRight" if int(t / SWEEP_SECONDS) % 2 == 0 else "ArrowLeft"}
    if route == "lookback":
        return next(keys for limit, keys in LOOKBACK if t < limit)
    if route == "walkback":
        return next(keys for limit, keys in WALKBACK if t < limit)
    if route == "return":
        return next(keys for limit, keys in RETURN if t < limit)
    if route == "lookaway":
        return next(keys for limit, keys in LOOKAWAY if t < limit)
    return set()


class X0Tap:
    """Around pipe.model: after the last denoising forward of each chunk, the chunk's x0; at the first
    forward of every chunk, the y the pipeline gave it.

    The pipeline calls the model five times per chunk: four denoising steps at sched['t'][0..3], then
    the cache write at sched['t_zero']. x0 is what the loop computes from the fourth (lingbot/
    pipelines/lingbot_world.py: x0 = x - sigma_x0 * v, in the prediction's dtype), the latent it
    decodes and feeds to the fifth. x0s are queued in generation order, one per chunk.

    The y of chunk 0 carries the start image's latent (it is written to anchor/rollout_NNNN.npy as soon
    as it is seen, and a training sample's KV cache has to start from it, because at play time the
    attention sink always holds those first frames). The y of the chunks after it is the mask's zeros
    over the encoder's latents of black frames: not zero, and different per chunk for the first few.
    Every chunk's y is kept, and a rollout's are written together to anchor/y_rollout_NNNN.npy when the
    rollout ends (rollouts are counted here the way LiveSource counts them).
    """

    def __init__(self, model, anchor_dir):
        import numpy as np
        import torch
        self.torch, self.np, self.model, self.anchor_dir = torch, np, model, anchor_dir
        self.forward_in_chunk = 0
        self.rollouts = -1
        self.ys = []            # the y of the rollout in progress, one [20, chunk, lat_h, lat_w] per chunk
        self.sigma_last = self.t_last = self.t_zero = None
        self.queue: queue.Queue = queue.Queue()
        self.error: str | None = None

    def set_schedule(self, sched):
        self.sigma_last, self.t_last, self.t_zero = sched["sigma_x0"][-1], sched["t"][-1], sched["t_zero"]

    def flush(self):
        """Write the y of every chunk of the rollout that has ended: anchor/y_rollout_NNNN.npy, float16
        [20, latents, lat_h, lat_w]. Called when the next rollout starts and when the recording ends."""
        np, torch = self.np, self.torch
        if self.ys and self.rollouts >= 0:
            self.anchor_dir.mkdir(exist_ok=True)
            np.save(self.anchor_dir / f"y_rollout_{self.rollouts:04d}.npy", torch.cat(self.ys, dim=1).numpy())
        self.ys = []

    def __call__(self, x, t, **kwargs):
        torch, np = self.torch, self.np
        out = self.model(x, t, **kwargs)
        k, self.forward_in_chunk = self.forward_in_chunk, (self.forward_in_chunk + 1) % 5
        if self.error is None:
            if k == 0:
                y = kwargs["y"][0].to(torch.float16).cpu()
                if kwargs.get("current_start", 0) == 0:      # the first forward of a rollout
                    self.flush()                              # the one that ended
                    self.rollouts += 1
                    self.anchor_dir.mkdir(exist_ok=True)
                    np.save(self.anchor_dir / f"rollout_{self.rollouts:04d}.npy", y.numpy())
                self.ys.append(y)
            if k == 3:
                if self.sigma_last is None:
                    self.error = "no schedule: the pipeline's _schedule did not go through the recorder's"
                elif not torch.equal(t, self.t_last):
                    self.error = f"the fourth forward of a chunk ran at t={t.tolist()}, expected the last denoising step"
                else:
                    x0 = (x[0].double() - self.sigma_last * out[0].double()).to(out[0].dtype)
                    self.queue.put(x0.to(torch.float16).cpu())   # bf16 values are exact in float16
            elif k == 4 and not torch.equal(t, self.t_zero):
                self.error = f"the fifth forward of a chunk ran at t={t.tolist()}, expected the cache write at 0"
        return out

    def __getattr__(self, name):
        return getattr(self.model, name)       # config, init_crossattn_cache, decoder_stream, ...


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", required=True, help="recording directory (see PROTOCOL.md appendix A)")
    p.add_argument("--scene", default="lake", help="one of the engine's example scenes")
    p.add_argument("--image", default=None, help="first frame (default: the scene's image.jpg)")
    p.add_argument("--prompt", default=None, help="default: the scene's prompt.txt")
    p.add_argument("--preset", choices=("fast", "exact"), default="fast")
    p.add_argument("--seconds", type=float, default=120.0, help="recording length after the warm-up")
    p.add_argument("--chunk_size", type=int, default=4, help="latents per chunk (4 = 16 frames)")
    p.add_argument("--frame_num", type=int, default=361, help="frames per rollout, as lingbot play")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input-mode", choices=("history", "hold"), default="history")
    p.add_argument("--local_attn_size", type=int, default=18)
    p.add_argument("--sink_size", type=int, default=6)
    p.add_argument("--decoder_gpu", type=int, default=None)
    p.add_argument("--quality", type=int, default=90, help="JPEG quality")
    p.add_argument("--max_chunks_queued", type=int, default=32,
                   help="chunks the source may queue before dropping (lingbot play uses 2)")
    p.add_argument("--keys", choices=("script", "none"), default="script",
                   help="script: the route below; none: no input")
    p.add_argument("--route", choices=tuple(ROUTES), default="w", help="; ".join(f"{k}: {v}" for k, v in ROUTES.items()))
    p.add_argument("--save-poses", action="store_true", help="poses.jsonl: the 4 relative poses of every chunk")
    p.add_argument("--save-latents", action="store_true",
                   help="latents/chunk_NNNNNN.npy: every chunk's x0, float16 [16, 4, lat_h, lat_w] (not with --dry)")
    p.add_argument("--save-start", action="store_true", help="start.png: the first frame of every rollout")
    p.add_argument("--dry", action="store_true", help="CPU stand-in model: checks the wiring, no GPU")
    return p


def ns(t: float) -> int:
    return int(t * 1e9)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out).expanduser()
    (out / "frames").mkdir(parents=True, exist_ok=True)
    if args.save_latents:
        (out / "latents").mkdir(exist_ok=True)
        if args.dry:
            sys.exit("record_chunks: --save-latents needs the real model; the CPU stand-in has no DiT")

    # Late imports: --help must work without the engine, which lives in its own venv.
    from lingbot import cli  # the engine repository, installed editable

    if args.scene not in cli.SCENES:
        sys.exit(f"record_chunks: unknown scene {args.scene!r}; choose from {sorted(cli.SCENES)}")
    # The environment cmd_play sets (cli._env): the Inductor cache and CUDA on the PATH.
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(cli.REPO, ".inductor_cache"))
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
    scene = os.path.join(cli.REPO, cli.SCENES[args.scene])
    image = args.image or os.path.join(scene, "image.jpg")
    prompt = args.prompt or open(os.path.join(scene, "prompt.txt"), encoding="utf-8").read().strip()

    import numpy as np
    import torch
    from PIL import Image
    from lingbot.play.control import InputState
    from lingbot.play.live import DryPipe, LiveSource, build_pipe, output_size
    from lingbot.play.window import POLL_HZ

    control = InputState(mode=args.input_mode)
    t_process = time.monotonic()
    if args.dry:  # the dry branch of cmd_play, for a wiring check without a GPU
        for k, v in {"LINGBOT_VAE_FUSED": "1", "LINGBOT_VAE_STREAM": "1", "LINGBOT_DECODE_FIRST": "1",
                     "LINGBOT_WARM_CHUNKS": "0"}.items():
            os.environ.setdefault(k, v)
        width, height, img = 832, 464, None
        pipe = DryPipe(n_chunks=3, chunk_seconds=0.3, h=height, w=width, decode_first=True)
    else:
        img = Image.open(image).convert("RGB")
        width, height = output_size(*img.size)
        pipe = build_pipe(os.path.join(cli.REPO, cli.CKPT_DIR), os.path.join(cli.REPO, cli.ASSETS_DIR),
                          preset=args.preset, local_attn_size=args.local_attn_size,
                          sink_size=args.sink_size, decoder_device_id=args.decoder_gpu)
    build_s = time.monotonic() - t_process

    src = LiveSource(pipe, img, scene, prompt, frame_num=args.frame_num, chunk_size=args.chunk_size,
                     seed=args.seed, timing_tsv=str(out / "timing.tsv"), width=width, height=height,
                     loop=not args.dry, control=control, max_chunks_queued=args.max_chunks_queued)
    stop = threading.Event()

    # Poses: the engine's provider is asked once per chunk, before the chunk is generated. Wrap it
    # the same way bridge.py does, after LiveSource has installed it.
    poses_q: queue.Queue = queue.Queue()
    if args.save_poses:
        engine_provider = pipe.pose_provider

        def pose_tap(chunk_id, n_latents):
            poses = engine_provider(chunk_id, n_latents)
            poses_q.put([np.asarray(p, dtype=np.float32).reshape(-1).tolist() for p in poses])
            return poses

        pipe.pose_provider = pose_tap
        intrinsics = Path(scene) / "intrinsics.npy"       # what the engine turns into Plucker rays for this scene
        if intrinsics.is_file():
            np.save(out / "intrinsics.npy", np.load(intrinsics))

    # Latents: around the model and the schedule. LiveSource has started generating by now; the
    # first chunk takes seconds to compile with the real model, so the taps are in place in time.
    tap = None
    if args.save_latents:
        tap = X0Tap(pipe.model, out / "anchor")
        pipe.model = tap
        engine_schedule = pipe._schedule

        def schedule_tap(timesteps):
            sched = engine_schedule(timesteps)
            tap.set_schedule(sched)
            return sched

        pipe._schedule = schedule_tap

    def feed_input():
        """Poll the route into InputState at the rate lingbot play does. The route's clock restarts with
        every rollout, as the camera does, and starts at the end of the warm-up, as in play_loop."""
        t0, seq, prev, rollout = None, 0, set(), src.rollouts
        while not stop.wait(1.0 / POLL_HZ):
            if t0 is None:
                if not src.ready.is_set():
                    control.update(set())
                    continue
                t0, rollout = time.monotonic(), src.rollouts
            if src.rollouts != rollout:
                t0, rollout = time.monotonic(), src.rollouts
            held = route_keys(args.route, time.monotonic() - t0)
            if held and not prev:
                seq += 1
            control.update(held, 0.0, 0.0, seq=seq)
            prev = held

    if args.keys == "script":
        threading.Thread(target=feed_input, name="scripted-input", daemon=True).start()

    def vram():
        if not torch.cuda.is_available():
            return 0, 0, 0
        free, total = torch.cuda.mem_get_info()
        return int((total - free) / 2**20), int(torch.cuda.max_memory_allocated() / 2**20), int(total / 2**20)

    session = dict(
        protocol_version=PROTOCOL_VERSION, width=width, height=height, fps=src.fps,
        frames_per_chunk=src.frames_per_chunk, codec="jpeg", scene=args.scene, prompt=prompt,
        source="stand-in" if args.dry else "engine",
        engine="kaarelkaarelson/lingbot-world-v2-realtime",
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        preset="dry" if args.dry else args.preset, local_attn_size=args.local_attn_size,
        sink_size=args.sink_size, chunk_size=args.chunk_size, frame_num=args.frame_num, seed=args.seed,
        input_mode=args.input_mode, warm_chunks=src.warm_chunks, keys=args.keys, route=args.route,
        build_s=round(build_s, 3), started_unix_ms=int(time.time() * 1000), argv=sys.argv[1:])
    if args.save_start and img is not None:
        img.save(out / "start.png")
        session["start_image"] = dict(file="start.png", width=img.size[0], height=img.size[1], source=image)
    if args.save_latents:
        session["latents"] = dict(dir="latents", dtype="float16", shape=[16, args.chunk_size, height // 8, width // 8],
                                  meaning="the chunk's x0: x_t - sigma * v at the last denoising step",
                                  anchor="anchor/rollout_NNNN.npy: the y of chunk 0, float16 [20, 4, lat_h, lat_w]")
    (out / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False))

    chunks_f = open(out / "chunks.jsonl", "w", encoding="utf-8")
    poses_f = open(out / "poses.jsonl", "w", encoding="utf-8") if args.save_poses else None
    cur, n_frames = None, 0
    missing = 0          # chunks that closed before their pose or latent arrived: data would be mislabelled
    t_first = t_steady = steady_s = None

    def take(q):
        nonlocal missing
        if q.empty():     # a chunk is never closed before the generation thread has produced its extras
            missing += 1
            return None
        return q.get()

    def close_chunk(c: dict):
        row = next((r for r in src.timing_rows if r["chunk"] == c["chunk"]), None)
        used, peak, total = vram()
        c.update(
            t_dit_end_ns=ns(row["dit_end"]) if row else None,
            t_decode_end_ns=ns(row["decode_end"]) if row else None,
            s_per_chunk=row["s_per_chunk"] if row and row["s_per_chunk"] == row["s_per_chunk"] else None,
            dropped_chunks=src.dropped_chunks, vram_used_mb=used, vram_alloc_peak_mb=peak, vram_total_mb=total)
        chunks_f.write(json.dumps(c) + "\n")
        chunks_f.flush()
        if poses_f is not None:
            poses_f.write(json.dumps(dict(chunk=c["chunk"], rollout=c["rollout"], poses=take(poses_q))) + "\n")
            poses_f.flush()
        if tap is not None:
            x0 = take(tap.queue)
            if x0 is None:
                return
            expected = (16, args.chunk_size, height // 8, width // 8)
            if tuple(x0.shape) != expected:
                tap.error = tap.error or f"chunk {c['chunk']}: x0 has shape {tuple(x0.shape)}, expected {expected}"
                return
            np.save(out / "latents" / f"chunk_{c['chunk']:06d}.npy", x0.numpy())

    try:
        for f in src.frames():
            if src.error is not None:
                break
            if tap is not None and tap.error is not None:
                break
            if cur is None or f.chunk != cur["chunk"]:      # chunk ids keep counting across rollouts
                if cur is not None:
                    close_chunk(cur)
                cur = dict(chunk=f.chunk, rollout=src.rollouts, warm=f.chunk < src.warm_chunks, frames=0,
                           t_gen_start_ns=ns(f.chunk_gen_start), t_ready_ns=[], t_write_ns=[])
            Image.fromarray(f.rgb).save(out / "frames" / f"chunk_{f.chunk:06d}_f{f.idx:02d}.jpg",
                                        quality=args.quality)
            cur["frames"] += 1
            cur["t_ready_ns"].append(ns(f.t_ready))
            cur["t_write_ns"].append(ns(time.monotonic()))
            n_frames += 1
            if t_first is None:
                t_first = time.monotonic()
            if src.ready.is_set() and not cur["warm"]:
                if t_steady is None:
                    t_steady = time.monotonic()
                elif time.monotonic() - t_steady >= args.seconds:
                    break
    finally:
        stop.set()
        src.close()
        if cur is not None:
            close_chunk(cur)
        if tap is not None:
            tap.flush()                 # the last rollout's y (src.close has joined the generation thread)
        chunks_f.close()
        if poses_f is not None:
            poses_f.close()
        if t_steady is not None:
            steady_s = time.monotonic() - t_steady
        used, peak, total = vram()
        chunks = (src.timing_rows[-1]["chunk"] + 1) if src.timing_rows else (cur["chunk"] + 1 if cur else 0)
        session.update(chunks=chunks, frames=n_frames,
                       first_frame_s=round(t_first - t_process, 3) if t_first else None,
                       steady_s=round(steady_s, 3) if steady_s is not None else None,
                       dropped_chunks=src.dropped_chunks, vram_used_mb=used, vram_alloc_peak_mb=peak,
                       vram_total_mb=total, missing_extras=missing,
                       error=str(src.error) if src.error else (tap.error if tap is not None and tap.error else None))
        (out / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False))

    print(f"RECORDED chunks={session['chunks']} frames={n_frames} steady={session['steady_s']}s "
          f"build={build_s:.1f}s first_frame={session['first_frame_s']}s "
          f"vram peak {session['vram_used_mb']} MB on the card, {session['vram_alloc_peak_mb']} MB allocated "
          f"-> {out}")
    if src.error is not None:
        print(f"record_chunks: the source failed: {src.error}", file=sys.stderr)
        return 1
    if tap is not None and tap.error is not None:
        print(f"record_chunks: {tap.error}", file=sys.stderr)
        return 1
    if missing:
        print(f"record_chunks: {missing} chunk(s) closed without their pose or latent", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
