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

Written against kaarelkaarelson/lingbot-world-v2-realtime at commit 89e8b7f (read on 2026-12-07).
Not yet run on a GPU: it is the optional step of the G1 checklist.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

PROTOCOL_VERSION = 1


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
                   help="script: W for 0.4 s every 2.5 s, the headless schedule of lingbot play")
    p.add_argument("--dry", action="store_true", help="CPU stand-in model: checks the wiring, no GPU")
    return p


def ns(t: float) -> int:
    return int(t * 1e9)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out).expanduser()
    (out / "frames").mkdir(parents=True, exist_ok=True)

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

    import torch
    from PIL import Image
    from lingbot.play.control import InputState
    from lingbot.play.live import DryPipe, LiveSource, build_pipe, output_size
    from lingbot.play.window import POLL_HZ, ScriptedKeys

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

    def feed_input():
        """Poll the scripted keys into InputState at the rate lingbot play does. The taps count
        from the end of the warm-up, as in play_loop."""
        script, seq, prev = None, 0, set()
        while not stop.wait(1.0 / POLL_HZ):
            if script is None:
                if not src.ready.is_set():
                    control.update(set())
                    continue
                script = ScriptedKeys(time.monotonic())
            held, reset, _, dx, dy = script.poll()
            if held and not prev:
                seq += 1
            control.update(held, dx, dy, seq=seq, reset=reset)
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
        input_mode=args.input_mode, warm_chunks=src.warm_chunks, keys=args.keys, build_s=round(build_s, 3),
        started_unix_ms=int(time.time() * 1000), argv=sys.argv[1:])
    (out / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False))

    chunks_f = open(out / "chunks.jsonl", "w", encoding="utf-8")
    cur, n_frames = None, 0
    t_first = t_steady = steady_s = None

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

    try:
        for f in src.frames():
            if src.error is not None:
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
        chunks_f.close()
        if t_steady is not None:
            steady_s = time.monotonic() - t_steady
        used, peak, total = vram()
        chunks = (src.timing_rows[-1]["chunk"] + 1) if src.timing_rows else (cur["chunk"] + 1 if cur else 0)
        session.update(chunks=chunks, frames=n_frames,
                       first_frame_s=round(t_first - t_process, 3) if t_first else None,
                       steady_s=round(steady_s, 3) if steady_s is not None else None,
                       dropped_chunks=src.dropped_chunks, vram_used_mb=used, vram_alloc_peak_mb=peak,
                       vram_total_mb=total, error=str(src.error) if src.error else None)
        (out / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False))

    print(f"RECORDED chunks={session['chunks']} frames={n_frames} steady={session['steady_s']}s "
          f"build={build_s:.1f}s first_frame={session['first_frame_s']}s "
          f"vram peak {session['vram_used_mb']} MB on the card, {session['vram_alloc_peak_mb']} MB allocated "
          f"-> {out}")
    if src.error is not None:
        print(f"record_chunks: the source failed: {src.error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
