#!/usr/bin/env python3
"""G4 (docs/深度条件训练方案.md): what the depth adapter costs in the live pipeline. The bridge on the
real model (bridge/bridge.py), scripted keys, twice on the same GPU and scene: without the adapter and
with it, fed by a recording's labels. Reads the two runs' bridge_chunks.jsonl, timing.tsv and
summary.json (train/g4_bridge.sh writes them) and prints one line per arm and the ratio:

    python train/g4_summary.py ~/d1/g4 --out ~/d1/g4/summary.json

Steady state is the chunks of the second rollout on (the first has the trace): the DiT's seconds per
chunk, from gen_start to dit_end, and the time between two chunks. The first chunk is reported apart:
with the fast preset it is where the DiT is traced. G4's gate is on the time between two chunks, the
bridge's own number (the plan: at most 1.05 s a chunk); the DiT's time is the host's view of the four
denoising steps and moves with whatever the host does between them, so its ratio is reported, not gated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def stats(values):
    v = sorted(values)
    if not v:
        return None
    return dict(n=len(v), median=round(v[len(v) // 2], 4), mean=round(sum(v) / len(v), 4),
                p10=round(v[len(v) // 10], 4), p90=round(v[min(len(v) - 1, 9 * len(v) // 10)], 4),
                min=round(v[0], 4), max=round(v[-1], 4))


def read_chunks(folder: Path) -> list:
    rows = []
    for line in (folder / "bridge_chunks.jsonl").read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def arm(folder: Path) -> dict:
    """One run: the first chunk's seconds, the steady-state DiT time and period, the VRAM."""
    rows = read_chunks(folder)
    if not rows:
        raise ValueError(f"{folder}: no chunks in bridge_chunks.jsonl")
    first = next((r for r in rows if r["chunk"] == 0), rows[0])
    steady = [r for r in rows if r.get("rollout", 0) >= 1 and r.get("t_dit_end_ns") and r.get("t_gen_start_ns")]
    dit = [(r["t_dit_end_ns"] - r["t_gen_start_ns"]) / 1e9 for r in steady]
    starts = sorted(r["t_gen_start_ns"] for r in steady)
    period = [(b - a) / 1e9 for a, b in zip(starts, starts[1:]) if 0 < (b - a) / 1e9 < 5]   # a stop is not a period
    summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").is_file() else {}
    vram = [r["vram_used_mb"] for r in rows if r.get("vram_used_mb")]
    return dict(
        chunks=len(rows), rollouts=max(r.get("rollout", 0) for r in rows) + 1,
        first_chunk_s=round((first["t_dit_end_ns"] - first["t_gen_start_ns"]) / 1e9, 3),
        build_s=summary.get("build_s"), error=summary.get("error"),
        dit_s=stats(dit), period_s=stats(period),
        bridge_s_per_chunk_median=round(summary["s_per_chunk_median"], 4) if summary.get("s_per_chunk_median") else None,
        vram_used_mb_max=max(vram) if vram else None)


G4_MAX_PERIOD_S = 1.05     # the plan's gate: at most this many seconds between two chunks with the adapter


def compare(base: dict, adapter: dict) -> dict:
    """Adapter over base: the ratio of the DiT's and of the period's medians, and the gate on the period."""
    out = {}
    for key in ("dit_s", "period_s"):
        a, b = adapter.get(key), base.get(key)
        if a and b and b["median"] > 0:
            out[key + "_ratio"] = round(a["median"] / b["median"], 4)
    period = adapter.get("period_s")
    if period:
        out["g4_pass"] = period["median"] <= G4_MAX_PERIOD_S
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("folder", help="train/g4_bridge.sh's output: base/ and adapter/ in it")
    p.add_argument("--out", default=None, help="the JSON to write")
    args = p.parse_args(argv)
    root = Path(args.folder).expanduser()
    out = {name: arm(root / name) for name in ("base", "adapter")}
    out["adapter_over_base"] = compare(out["base"], out["adapter"])
    for name in ("base", "adapter"):
        a = out[name]
        print(f"{name:7s}: {a['chunks']} chunks in {a['rollouts']} rollouts, first chunk {a['first_chunk_s']} s, "
              f"DiT {a['dit_s']['median'] if a['dit_s'] else None} s a chunk (n={a['dit_s']['n'] if a['dit_s'] else 0}), "
              f"a chunk every {a['period_s']['median'] if a['period_s'] else None} s, "
              f"VRAM {a['vram_used_mb_max']} MB, build {a['build_s']} s")
    print("G4 " + json.dumps(out["adapter_over_base"]))
    if args.out:
        Path(args.out).expanduser().write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
