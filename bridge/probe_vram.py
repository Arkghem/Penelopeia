#!/usr/bin/env python3
"""Long-run VRAM probe on the live engine (allocated vs reserved across rollouts).

Runs on the GPU pod inside the engine's venv (or on Mac with --dry):

    cd ~/lingbot-world-v2-realtime && . .venv/bin/activate
    python ~/probe_vram.py --out ~/vram5m --seconds 300 --empty-cache-seconds 90
    PYTHONPATH=third_party/lingbot-world-v2-realtime python3 bridge/probe_vram.py --out /tmp/vram_dry --dry

Uses only the engine's `pipe.chunk_gate` hook (does not modify engine source):
  Phase 1 (`baseline`, default 300 s after warm-up): untouched engine across ~13 rollouts,
      recording per-chunk torch.cuda memory_allocated / memory_reserved / peak stats and card used VRAM.
  Phase 2 (`empty_cache`, default 90 s in the same warm process): calls `torch.cuda.empty_cache()`
      inside `chunk_gate(0)` at each rollout start and logs the cost and effect.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", required=True, help="output directory for vram_chunks.csv, timing.tsv, summary.json")
    p.add_argument("--scene", default="lake")
    p.add_argument("--preset", choices=("fast", "exact"), default="fast")
    p.add_argument("--seconds", type=float, default=300.0,
                   help="Phase 1 (baseline, untouched) duration in seconds after warm-up")
    p.add_argument("--empty-cache-seconds", type=float, default=90.0,
                   help="Phase 2 (empty_cache at chunk 0 of each rollout) duration in seconds; 0 to skip")
    p.add_argument("--chunk_size", type=int, default=4)
    p.add_argument("--frame_num", type=int, default=361)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local_attn_size", type=int, default=18)
    p.add_argument("--sink_size", type=int, default=6)
    p.add_argument("--keys", choices=("script", "none"), default="script")
    p.add_argument("--dry", action="store_true", help="CPU DryPipe wiring check on Mac")
    return p


def mb(nbytes: int) -> float:
    return round(nbytes / (1024 * 1024), 1)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    from lingbot import cli
    if args.scene not in cli.SCENES:
        sys.exit(f"probe_vram: unknown scene {args.scene!r}")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(cli.REPO, ".inductor_cache"))
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
    scene = os.path.join(cli.REPO, cli.SCENES[args.scene])
    image_path = os.path.join(scene, "image.jpg")
    prompt = open(os.path.join(scene, "prompt.txt"), encoding="utf-8").read().strip()

    import torch
    from PIL import Image
    from lingbot.play.control import InputState
    from lingbot.play.live import DryPipe, LiveSource, build_pipe, output_size
    from lingbot.play.window import POLL_HZ, ScriptedKeys

    has_cuda = torch.cuda.is_available() and not args.dry
    control = InputState(mode="history")
    t_process = time.monotonic()

    if args.dry:
        for k, v in {"LINGBOT_VAE_FUSED": "1", "LINGBOT_VAE_STREAM": "1",
                     "LINGBOT_DECODE_FIRST": "1", "LINGBOT_WARM_CHUNKS": "0"}.items():
            os.environ.setdefault(k, v)
        width, height, img = 832, 464, None
        pipe = DryPipe(n_chunks=3, chunk_seconds=0.1, boundary_seconds=0.05,
                       h=height, w=width, decode_first=True)
        phase1_s = min(args.seconds, 1.5)
        phase2_s = min(args.empty_cache_seconds, 1.0) if args.empty_cache_seconds > 0 else 0.0
    else:
        img = Image.open(image_path).convert("RGB")
        width, height = output_size(*img.size)
        pipe = build_pipe(os.path.join(cli.REPO, cli.CKPT_DIR),
                          os.path.join(cli.REPO, cli.ASSETS_DIR),
                          preset=args.preset, local_attn_size=args.local_attn_size,
                          sink_size=args.sink_size)
        phase1_s = args.seconds
        phase2_s = args.empty_cache_seconds

    build_s = time.monotonic() - t_process
    print(f"probe_vram: pipe built in {build_s:.1f}s ({width}x{height}, cuda={has_cuda}, "
          f"phase1={phase1_s}s, phase2={phase2_s}s)", flush=True)

    def cuda_snap() -> tuple[float, float, float, float, float, float]:
        if not has_cuda:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        alloc = mb(torch.cuda.memory_allocated())
        resv = mb(torch.cuda.memory_reserved())
        p_alloc = mb(torch.cuda.max_memory_allocated())
        p_resv = mb(torch.cuda.max_memory_reserved())
        free, total = torch.cuda.mem_get_info()
        return alloc, resv, p_alloc, p_resv, mb(total - free), mb(total)

    csv_path = out / "vram_chunks.csv"
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f, lineterminator="\n")
    writer.writerow([
        "phase", "wall_time", "t_mono_s", "rollout", "chunk_in_rollout", "global_chunk", "warm",
        "alloc_mb", "reserved_mb", "peak_alloc_mb", "peak_reserved_mb",
        "card_used_mb", "card_total_mb", "empty_cache_ms", "reserved_after_mb", "card_after_mb",
    ])
    csv_f.flush()

    state = {
        "phase": "warmup",
        "global_chunk": 0,
        "phase1_start": None,
        "phase2_start": None,
        "rows": [],
    }
    lock = threading.Lock()

    src = LiveSource(pipe, img, scene, prompt, frame_num=args.frame_num, chunk_size=args.chunk_size,
                     seed=args.seed, timing_tsv=str(out / "timing.tsv"), width=width, height=height,
                     loop=True, control=control, max_chunks_queued=4)
    orig_gate = pipe.chunk_gate

    def gated_chunk(chunk_id: int):
        now = time.monotonic()
        alloc, resv, p_alloc, p_resv, card_used, card_total = cuda_snap()
        with lock:
            phase = state["phase"]
            gchunk = state["global_chunk"]
            state["global_chunk"] += 1
        rollout = src.rollouts
        warm = 1 if not src.ready.is_set() else 0

        empty_ms = ""
        resv_after = ""
        card_after = ""
        if phase == "empty_cache" and chunk_id == 0:
            t_ec = time.monotonic()
            if has_cuda:
                torch.cuda.empty_cache()
            empty_ms = round((time.monotonic() - t_ec) * 1000.0, 2)
            _, r2, _, _, c2, _ = cuda_snap()
            resv_after = r2
            card_after = c2

        wall = time.strftime("%Y/%m/%d %H:%M:%S")
        row = [
            phase, wall, round(now - t_process, 3), rollout, chunk_id, gchunk, warm,
            alloc, resv, p_alloc, p_resv, card_used, card_total,
            empty_ms, resv_after, card_after,
        ]
        writer.writerow(row)
        csv_f.flush()
        with lock:
            state["rows"].append(row)

        if chunk_id == 0 or gchunk % 10 == 0:
            extra = f" empty_cache={empty_ms}ms->resv={resv_after}/card={card_after}" if empty_ms != "" else ""
            print(f"[{phase}] t={now - t_process:6.1f}s r={rollout:2d} c={chunk_id:2d} (g={gchunk:3d}) "
                  f"alloc={alloc:.0f} resv={resv:.0f} peak_a={p_alloc:.0f} peak_r={p_resv:.0f} "
                  f"card={card_used:.0f}/{card_total:.0f} MiB{extra}", flush=True)

        if has_cuda:
            torch.cuda.reset_peak_memory_stats()
        return orig_gate(chunk_id)

    pipe.chunk_gate = gated_chunk

    stop = threading.Event()

    def feed_input():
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

    frames_seen = 0
    t_first = None
    try:
        for f in src.frames():
            if src.error is not None:
                break
            frames_seen += 1
            now = time.monotonic()
            if t_first is None:
                t_first = now
            if src.ready.is_set() and f.chunk >= src.warm_chunks:
                with lock:
                    if state["phase"] == "warmup":
                        state["phase"] = "baseline"
                        state["phase1_start"] = now
                        print(f"=== Phase 1 (baseline) started at t={now - t_process:.1f}s, "
                              f"rollout={src.rollouts}, chunk={f.chunk} ===", flush=True)
                    elif state["phase"] == "baseline":
                        if now - state["phase1_start"] >= phase1_s:
                            if phase2_s > 0:
                                state["phase"] = "empty_cache"
                                state["phase2_start"] = now
                                print(f"=== Phase 2 (empty_cache) started at t={now - t_process:.1f}s, "
                                      f"rollout={src.rollouts}, chunk={f.chunk} ===", flush=True)
                            else:
                                break
                    elif state["phase"] == "empty_cache":
                        if now - state["phase2_start"] >= phase2_s:
                            break
    finally:
        stop.set()
        src.close()
        csv_f.close()

    def summarize_phase(name: str) -> dict:
        rows = [r for r in state["rows"] if r[0] == name]
        if not rows:
            return {"chunks": 0}
        ec_ms = [r[13] for r in rows if r[13] != ""]
        return {
            "chunks": len(rows),
            "rollouts": sorted({r[3] for r in rows}),
            "duration_s": round(rows[-1][2] - rows[0][2], 2) if len(rows) > 1 else 0.0,
            "alloc_min_mb": min(r[7] for r in rows),
            "alloc_max_mb": max(r[7] for r in rows),
            "reserved_min_mb": min(r[8] for r in rows),
            "reserved_max_mb": max(r[8] for r in rows),
            "peak_alloc_max_mb": max(r[9] for r in rows),
            "peak_reserved_max_mb": max(r[10] for r in rows),
            "card_used_min_mb": min(r[11] for r in rows),
            "card_used_max_mb": max(r[11] for r in rows),
            "empty_cache_calls": len(ec_ms),
            "empty_cache_ms_max": max(ec_ms) if ec_ms else None,
        }

    summary = {
        "dry": args.dry,
        "gpu": torch.cuda.get_device_name(0) if has_cuda else "cpu",
        "scene": args.scene,
        "preset": args.preset,
        "frame_num": args.frame_num,
        "build_s": round(build_s, 3),
        "first_frame_s": round(t_first - t_process, 3) if t_first else None,
        "total_s": round(time.monotonic() - t_process, 2),
        "frames_seen": frames_seen,
        "rollouts_total": src.rollouts,
        "dropped_chunks": src.dropped_chunks,
        "error": repr(src.error) if src.error else None,
        "phases": {
            "warmup": summarize_phase("warmup"),
            "baseline": summarize_phase("baseline"),
            "empty_cache": summarize_phase("empty_cache"),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 1 if src.error is not None else 0


if __name__ == "__main__":
    sys.exit(main())
