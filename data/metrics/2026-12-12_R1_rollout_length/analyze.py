#!/usr/bin/env python3
"""Summarise the R1 recordings (docs/sessions/R1-一轮的长度.md) into the tables and figures of this directory.

    python3 data/metrics/2026-12-12_R1_rollout_length/analyze.py            # everything, about a minute
    python3 data/metrics/2026-12-12_R1_rollout_length/analyze.py --no-frames  # without decoding the frames

Reads the recordings under data/recordings/ (not in git) and vram_200ms.csv from here, and writes here:

  switch_psnr.csv           per frame of the first rollout: the PSNR between two recordings of the same case
  switch_psnr_per_chunk.csv ... its median per chunk
  switch_summary.txt        two runs with the switch off against each other (what the GPU path varies by itself),
                            and the switch on against each of them
  long_run_chunks.csv       the 256 chunks of the 4 min 16 s rollout: memory on the card, peak allocated, the
                            DiT's time, the decoder's time, the time to the next chunk
  card_memory.csv           memory on the whole card sampled every 200 ms, with the run each sample belongs to
  long_run_frames.csv       the 4093 frames: brightness, contrast, sharpness, change from the frame before, saturation,
                            the share of teal pixels (the start picture has almost none; the streaks are teal)
  stock_run_frames.csv      the same for a stock-length rollout with the switch off
  long_run_quality.png      the six over time
  contact_sheet.png         a frame every 8 s
  glitches.png              before and after the largest jumps in the picture
  frame_0016.jpg ...        three frames at full size
  summary.txt               the numbers quoted in RESULTS.md

numpy, Pillow and matplotlib only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
RECORDINGS = ROOT / "data" / "recordings"

SHORT = dict(off="r1_off_361", off_c="r1_off_361c", off_b="r1_off_361b", on="r1_on_361")   # in the order they ran
LONG = "r1_on_4093"
PAIRS = [("off_c", "off"), ("off_b", "off"), ("off_b", "off_c"), ("on", "off"), ("on", "off_c"), ("on", "off_b")]
WARM_CHUNKS = 6        # the first chunks are generated as fast as the pipeline goes; from here the source keeps its clock
RUNS = ["r1_off_361", "r1_off_361c", "r1_off_361b", "r1_stock_4093", "r1_on_361", LONG]   # the runs on the card, in order
WHAT = dict(r1_off_361="361 frames, switch off", r1_off_361c="361 frames, switch off", r1_off_361b="361 frames, switch off",
            r1_stock_4093="4093 frames, STOCK engine: out of memory before its first chunk",
            r1_on_361="361 frames, switch on", **{LONG: "4093 frames, switch on"})
WINDOWS = [(0, 22), (22, 60), (60, 120), (120, 180), (180, 256)]
SERIES = [("luma_mean", "mean luminance (0-255)"), ("luma_std", "standard deviation of luminance"),
          ("lap_var", "sharpness: variance of the Laplacian"), ("diff_prev", "mean |change| from the frame before"),
          ("sat_mean", "mean colour saturation (0-1)"), ("cyan_frac", "teal and green pixels (% of the frame)")]
# The start picture is a blue sky, white clouds, a green tree and brown mountains: under 1% of it is teal. Later the
# picture grows teal curtains of vertical streaks and rainbow patches, so their share says how much of that there is.
TEAL = lambda r, g, b: (g > 130) & (b > 150) & (r < 0.6 * g)
GLITCHES = [(800, 802), (3088, 3093), (3888, 3894)]      # frame before and after the three largest jumps after the first 22 s


def chunks_of(rec: Path, rollout: int = 0) -> list[dict]:
    return [json.loads(l) for l in (rec / "chunks.jsonl").read_text().splitlines() if json.loads(l)["rollout"] == rollout]


def frames_of(rec: Path, rollout: int = 0) -> list[tuple[int, int, Path]]:
    """(chunk, idx, file) of a recording's rollout, in play order."""
    return [(c["chunk"], idx, rec / "frames" / f"chunk_{c['chunk']:06d}_f{idx:02d}.jpg")
            for c in chunks_of(rec, rollout) for idx in range(c["frames"])]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def quant(values: list[float], digits: int = 4) -> str:
    v = sorted(values)
    return (f"min {v[0]:.{digits}f}, median {statistics.median(v):.{digits}f}, p99 {v[math.ceil(0.99 * len(v)) - 1]:.{digits}f}, "
            f"max {v[-1]:.{digits}f}")


def med(values: list[float], digits: int = 3) -> str:
    return f"{statistics.median(values):.{digits}f}"


# ---- 1. the switch on against the switch off, on the GPU path ----------------------------------------
def compare(key_a: str, key_b: str) -> tuple[list[dict], list[dict], dict]:
    fa, fb = frames_of(RECORDINGS / SHORT[key_a]), frames_of(RECORDINGS / SHORT[key_b])
    n = min(len(fa), len(fb))
    rows = []
    for (ca, ia, pa), (cb, ib, pb) in zip(fa[:n], fb[:n]):
        assert (ca, ia) == (cb, ib), "the two recordings do not have the same chunks"
        same = pa.read_bytes() == pb.read_bytes()
        value = math.inf if same else psnr(np.asarray(Image.open(pa).convert("RGB")), np.asarray(Image.open(pb).convert("RGB")))
        rows.append(dict(a=SHORT[key_a], b=SHORT[key_b], chunk=ca, idx=ia, identical=int(same),
                         psnr_db="" if math.isinf(value) else f"{value:.3f}"))
    per_chunk = []
    for c in sorted({r["chunk"] for r in rows}):
        vals = [float(r["psnr_db"]) for r in rows if r["chunk"] == c and r["psnr_db"]]
        per_chunk.append(dict(a=SHORT[key_a], b=SHORT[key_b], chunk=c, identical=sum(r["identical"] for r in rows if r["chunk"] == c),
                              psnr_median_db=f"{statistics.median(vals):.2f}" if vals else "inf"))
    finite = [float(r["psnr_db"]) for r in rows if r["psnr_db"]]
    at = {c: per_chunk[c]["psnr_median_db"] for c in (0, 2, 7, 21)}
    part = next((p["chunk"] for p in per_chunk if p["psnr_median_db"] != "inf" and float(p["psnr_median_db"]) < 30), None)
    return rows, per_chunk, dict(frames=n, identical=sum(r["identical"] for r in rows), at=at, parts_from=part,
                                 all=f"median {statistics.median(finite):.2f}, least {min(finite):.2f}, most {max(finite):.2f}" if finite else "all identical")


def switch(out: list[str]) -> None:
    rows, per_chunk, lines = [], [], [
        "The first rollout of each recording (361-frame rollouts: 22 chunks, 349 frames; seed 42; route forward), frame by frame,",
        "JPEG quality 90 on both sides. The recordings ran in this order: r1_off_361, r1_off_361c, r1_off_361b, r1_on_361.",
        "",
        "PSNR in dB of the median frame of a chunk; 'parts from' is the first chunk whose median is under 30 dB, where the two",
        "recordings stop being much the same picture. Which chunk that is depends on when the route's key lands relative to the",
        "chunks, which differs from run to run; the three runs with the switch off do not agree among themselves either.",
        "",
        "  recording against   what                    chunk 0   chunk 2   chunk 7   chunk 21   parts from   over all 349 frames            identical files"]
    for a, b in PAIRS:
        r, p, s = compare(a, b)
        rows, per_chunk = rows + r, per_chunk + p
        kind = "switch off / switch off" if a.startswith("off") else "switch on  / switch off"
        lines.append(f"  {SHORT[a]:12s} {SHORT[b]:12s}  {kind}   {float(s['at'][0]):7.2f}   {float(s['at'][2]):7.2f}   "
                     f"{float(s['at'][7]):7.2f}   {float(s['at'][21]):7.2f}   {s['parts_from']:10d}  {s['all']:38s}  {s['identical']}")
    write_csv(HERE / "switch_psnr.csv", rows)
    write_csv(HERE / "switch_psnr_per_chunk.csv", per_chunk)
    (HERE / "switch_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out += ["1. the switch against the stock engine, same seed and route (switch_summary.txt, switch_psnr_per_chunk.csv)"] + lines[8:] + [""]


# ---- 2. the long rollout, chunk by chunk ----------------------------------------------------------------
def timed(rec: Path, rollout: int = 0) -> list[dict]:
    """The recording's chunks with the times in seconds: the DiT's, the decoder's, and the gap to the next chunk's start."""
    cs = chunks_of(rec, rollout)
    for c, prev in zip(cs, [None] + cs[:-1]):
        c["dit_s"] = (c["t_dit_end_ns"] - c["t_gen_start_ns"]) / 1e9
        c["decode_s"] = (c["t_decode_end_ns"] - c["t_dit_end_ns"]) / 1e9
        c["to_next_s"] = "" if prev is None else f"{(c['t_gen_start_ns'] - prev['t_gen_start_ns']) / 1e9:.4f}"
    return cs


def long_run(out: list[str]) -> None:
    rec = RECORDINGS / LONG
    chunks, nxt = timed(rec), timed(rec, 1)
    sess = json.loads((rec / "session.json").read_text())
    write_csv(HERE / "long_run_chunks.csv", [{k: c.get(k) for k in (
        "chunk", "frames", "warm", "dit_s", "decode_s", "to_next_s", "s_per_chunk", "vram_used_mb", "vram_alloc_peak_mb", "dropped_chunks")} for c in chunks])
    steady = chunks[WARM_CHUNKS:-1]                 # chunk 255's row is written after the next rollout has begun
    used = Counter(c["vram_used_mb"] for c in steady)
    first, second = chunks[0], chunks[1]
    frames = sum(c["frames"] for c in chunks)
    out += [
        f"2. the long rollout ({LONG}: LINGBOT_ROLLOUT_STREAM=1, frame_num {sess['frame_num']}, route {sess['route']}, seed {sess['seed']})",
        f"  its first rollout: {len(chunks)} chunks, {frames} frames = {frames / 16:.3f} s at 16 fps; error {sess['error']}, "
        f"dropped chunks {sess['dropped_chunks']}",
        f"  the whole recording: {sess['chunks']} chunks, {sess['frames']} frames, {sess['steady_s']} s after the warm-up (the next "
        f"rollout had begun); the process was {sess['first_frame_s']} s old at its first frame, {sess['build_s']} s of that building the pipeline",
        f"  chunk 0: the DiT took {first['dit_s']:.2f} s (the first forward is compiled there); chunk 1: {second['dit_s']:.2f} s "
        f"(compiled again for four latent frames); chunk 4: {chunks[4]['dit_s']:.2f} s",
        f"  per chunk from chunk {WARM_CHUNKS} to {len(steady) + WARM_CHUNKS}, the DiT: {quant([c['dit_s'] for c in steady], 3)} s; "
        f"the decoder: {quant([c['decode_s'] for c in steady], 3)} s",
        f"    the DiT's median in chunks {WARM_CHUNKS} to 105: {med([c['dit_s'] for c in steady if c['chunk'] <= 105])} s, in chunks 126 to 254: "
        f"{med([c['dit_s'] for c in steady if c['chunk'] >= 126])} s; in the next rollout's chunks 5 to 20: {med([c['dit_s'] for c in nxt[5:21]])} s",
        f"    the decoder's median over the same three: {med([c['decode_s'] for c in steady if c['chunk'] <= 105])}, "
        f"{med([c['decode_s'] for c in steady if c['chunk'] >= 126])}, {med([c['decode_s'] for c in nxt[5:21]])} s",
        f"  from one chunk's start to the next's (the source's own clock, not the pipeline's speed), the same chunks: "
        f"{quant([float(c['to_next_s']) for c in steady])} s; in blocks of 16 chunks: "
        + ", ".join(f"{statistics.median(float(c['to_next_s']) for c in steady if WARM_CHUNKS + 16 * i <= c['chunk'] < WARM_CHUNKS + 16 * (i + 1)):.3f}"
                    for i in range(len(steady) // 16)),
        f"  the engine's own s_per_chunk over the same chunks: median {med([c['s_per_chunk'] for c in steady])} s",
        f"  memory on the whole card when a chunk's frames were written, chunks {steady[0]['chunk']} to {steady[-1]['chunk']}: "
        + "; ".join(f"{v} MB in {n} chunks" for v, n in used.most_common())
        + f"; chunk 255's row, written after the next rollout began: {chunks[-1]['vram_used_mb']} MB",
        f"  the most PyTorch ever had allocated at once in the process: {max(c['vram_alloc_peak_mb'] for c in chunks)} MB",
        f"  when the next rollout began (chunk {nxt[0]['chunk']}): the DiT took "
        + ", ".join(f"{c['dit_s']:.3f}" for c in nxt[:6]) + " s in its first six chunks, then 0.445 s", ""]
    out.append("  for comparison, 361-frame rollouts with the switch off and on: the most PyTorch had allocated at once, "
               "and per chunk from chunk 6 the DiT, the decoder, the gap to the next chunk (medians)")
    for k, v in SHORT.items():
        cs = timed(RECORDINGS / v)[WARM_CHUNKS:]
        out.append(f"    {v}: {max(c['vram_alloc_peak_mb'] for c in timed(RECORDINGS / v))} MB; DiT {med([c['dit_s'] for c in cs])} s, "
                   f"decoder {med([c['decode_s'] for c in cs])} s, to the next {med([float(c['to_next_s']) for c in cs])} s ({len(cs)} chunks)")
    out.append("")


# ---- 3. memory on the whole card -----------------------------------------------------------------------
def card_memory(out: list[str]) -> None:
    """Every 200 ms sample, with the run it belongs to: the stretches with something on the card, separated by idle gaps."""
    samples = []
    for line in (HERE / "vram_200ms.csv").read_text().splitlines():
        if line.strip():
            stamp, used, total = [x.strip() for x in line.split(",")[:3]]
            samples.append((stamp[11:], int(used), int(total)))
    runs, cur = [], []
    for s in samples:
        if s[1] > 1000:
            cur.append(s)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    assert len(runs) == len(RUNS), f"{len(runs)} stretches with memory on the card, {len(RUNS)} runs"
    owner = {id(s): name for name, run in zip(RUNS, runs) for s in run}
    write_csv(HERE / "card_memory.csv", [dict(time_utc=s[0], used_mb=s[1], total_mb=s[2], run=owner.get(id(s), "")) for s in samples])
    lines = ["  run            first      last       the most on the card   what it settled on after that (how long)   what it was"]
    for name, run in zip(RUNS, runs):
        top = max(run, key=lambda s: s[1])
        after = [s for s in run if s[0] > top[0]]
        if after:
            mode, count = Counter(s[1] for s in after).most_common(1)[0]
            span = f"{mode} MB for {count * 0.2:.0f} s"
        else:
            span = "it ended there"
        lines.append(f"  {name:14s} {run[0][0][:8]}  {run[-1][0][:8]}   {top[1]} MB at {top[0][:8]}   {span:36s}  {WHAT[name]}")
    peak, total = max(s[1] for s in samples), samples[0][2]
    last_run = runs[-1]
    plateau = Counter(s[1] for s in last_run).most_common(1)[0][0]
    on = [i for i, s in enumerate(last_run) if s[1] == plateau]
    stretch = last_run[on[0]:on[-1] + 1]
    out += ["3. memory on the whole card (card_memory.csv, vram_200ms.csv), sampled by nvidia-smi every 200 ms; nothing else was on the pod's card",
            f"  the most any run put there: {peak} MB of {total} MB, {(total - peak) / 1024:.2f} GiB left. Every run does it, the three with the "
            f"stock engine included, in the seconds around its first frame",
            "  that peak is G1b's (data/metrics/2026-12-08_G1b_vram/RESULTS.md): every rollout decodes on a new CUDA stream and the allocator cannot "
            "hand it what the last one freed, so the card climbs until PyTorch flushes its cache to stay alive. The recorder never calls "
            "empty_cache(); the bridge does at chunk 0 of every rollout and stayed under 24022 MiB in G2. Switch on over the bridge: not measured",
            f"  {LONG}: from its first to its last sample on the plateau, {stretch[0][0][:8]} to {stretch[-1][0][:8]}, there are "
            f"{len(stretch)} samples and {sum(s[1] != plateau for s in stretch)} of them read something else; the card then went to "
            f"{last_run[-1][1]} MB, where it stayed until the process exited (the next rollout had begun)"] + lines + [""]


# ---- 4. what the picture does over four minutes ---------------------------------------------------------
def frame_metrics(rec: Path) -> list[dict]:
    """Brightness, contrast, sharpness, colour and change, on the frame at 416x232, per frame."""
    rows, prev = [], None
    for n, (chunk, idx, path) in enumerate(frames_of(rec)):
        rgb = np.asarray(Image.open(path).convert("RGB").resize((416, 232), Image.BILINEAR), dtype=np.float64)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        gray = rgb.mean(axis=2)
        lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
        top = rgb.max(axis=2)
        rows.append(dict(frame=n, chunk=chunk, idx=idx, t_s=f"{n / 16:.3f}", luma_mean=f"{gray.mean():.3f}",
                         luma_std=f"{gray.std():.3f}", lap_var=f"{lap.var():.1f}",
                         diff_prev="" if prev is None else f"{np.abs(gray - prev).mean():.3f}",
                         sat_mean=f"{((top - rgb.min(axis=2)) / np.maximum(top, 1))[top > 30].mean():.4f}",
                         cyan_frac=f"{100 * TEAL(r, g, b).mean():.3f}"))
        prev = gray
    return rows


def quality(out: list[str]) -> None:
    frames = frame_metrics(RECORDINGS / LONG)
    stock = frame_metrics(RECORDINGS / SHORT["off"])
    write_csv(HERE / "long_run_frames.csv", frames)
    write_csv(HERE / "stock_run_frames.csv", stock)

    def xy(rows, key, lo=0.0, hi=1e9):
        """(time, value) of the frames in [lo, hi) that have the value (the first frame has no diff_prev)."""
        return np.array([(float(r["t_s"]), float(r[key])) for r in rows if r[key] and lo <= float(r["t_s"]) < hi]).reshape(-1, 2).T

    def col(rows, key, lo=0.0, hi=1e9):
        return xy(rows, key, lo, hi)[1]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(SERIES), 1, figsize=(10, 2.3 * len(SERIES)), sharex=True)
    for ax, (key, label) in zip(axes, SERIES):
        ax.plot(*xy(frames, key), lw=0.8, color="#1f77b4", label="4093 frames in one rollout, switch on")
        ax.plot(*xy(stock, key), lw=0.8, color="#d62728", alpha=0.85, label="349 frames, switch off")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("seconds since the first frame of the rollout (16 fps)")
    fig.suptitle("r1_on_4093, a straight walk: what the picture does over 4 min 16 s (RTX 5090, pod)", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "long_run_quality.png", dpi=110)

    out.append("4. what the picture does (long_run_frames.csv, long_run_quality.png, contact_sheet.png)")
    out.append("  mean per time window in seconds:   " + "  ".join(f"[{a:3d},{b:3d})" for a, b in WINDOWS) + "   trend per minute from 22 s on")
    for key, label in SERIES:
        means = [col(frames, key, a, b).mean() for a, b in WINDOWS]
        t, v = xy(frames, key, 22.0)
        out.append(f"    {label:40s}" + "  ".join(f"{m:8.2f}" for m in means) + f"   {float(np.polyfit(t, v, 1)[0]) * 60:+8.2f}")
    out.append(f"    the same means for the stock-length rollout with the switch off, its 22 s: "
               + "  ".join(f"{col(stock, key).mean():8.2f}" for key, _ in SERIES))
    out.append(f"    frames whose luminance has a standard deviation under 5 (a flat picture): "
               f"{int((col(frames, 'luma_std') < 5).sum())} of {len(frames)}; over 60 (a very busy one): {int((col(frames, 'luma_std') > 60).sum())}")
    late = [int(r["frame"]) for r in frames if r["diff_prev"] and float(r["diff_prev"]) > 6 and int(r["frame"]) >= 352]
    out.append(f"    after the first 22 s, the frames that differ from the one before by more than 6 on average: {late} "
               f"(before and after each is in glitches.png)")
    out.append("")

    # a frame every 8 s, three at full size, and the largest jumps after the first 22 s
    all_frames = frames_of(RECORDINGS / LONG)
    picks = [16] + list(range(128, 4093, 128))
    tw, th = 208, 116
    sheet = Image.new("RGB", (8 * tw, math.ceil(len(picks) / 8) * th), "black")
    draw = ImageDraw.Draw(sheet)
    for i, n in enumerate(picks):
        x0, y0 = (i % 8) * tw, (i // 8) * th
        sheet.paste(Image.open(all_frames[n][2]).convert("RGB").resize((tw, th), Image.BILINEAR), (x0, y0))
        draw.rectangle([x0, y0, x0 + 46, y0 + 13], fill="black")
        draw.text((x0 + 2, y0 + 1), f"{n / 16:.1f} s", fill="white")
    sheet.save(HERE / "contact_sheet.png")
    for n in (16, 2080, 4080):
        Image.open(all_frames[n][2]).convert("RGB").save(HERE / f"frame_{n:04d}.jpg", quality=92)
    sheet = Image.new("RGB", (2 * tw, len(GLITCHES) * th), "black")
    draw = ImageDraw.Draw(sheet)
    for i, pair in enumerate(GLITCHES):
        for k, n in enumerate(pair):
            sheet.paste(Image.open(all_frames[n][2]).convert("RGB").resize((tw, th), Image.BILINEAR), (k * tw, i * th))
            draw.rectangle([k * tw, i * th, k * tw + 86, i * th + 13], fill="black")
            draw.text((k * tw + 2, i * th + 1), f"frame {n}  {n / 16:.2f} s", fill="white")
    sheet.save(HERE / "glitches.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--no-frames", action="store_true", help="skip the parts that decode frames")
    args = p.parse_args()
    out: list[str] = []
    switch(out)
    long_run(out)
    card_memory(out)
    if not args.no_frames:
        quality(out)
    (HERE / "summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
