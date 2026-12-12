#!/usr/bin/env python3
"""G4's two runs (train/g4_bridge.sh -> bridge/bridge.py's bridge_chunks.jsonl) chunk by chunk: per rollout
the DiT's seconds of its first chunk and of its last ten (median), and the time between two chunks. The
first chunk of a rollout is denoised into a cache that holds only the sink, so it is the short one; the
last ten all see the full window.

    python3 per_rollout.py            # prints the table, writes per_rollout.json
"""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = (("run1_host_condition", "第一遍：条件留在主机上"), ("run2_condition_on_card", "第二遍：条件每个 chunk 上卡一次"))

out = {}
for run, title in RUNS:
    print(f"## {title}（`{run}/`）")
    print("| 臂 | rollout | chunk 数 | 第一个 chunk 的 DiT（秒） | 最后十个的 DiT 中位（秒） | 每 chunk 的秒数（中位） | 显存（MB） |")
    print("|---|---|---|---|---|---|---|")
    out[run] = {}
    for arm in ("base", "adapter"):
        rows = [json.loads(line) for line in (HERE / run / arm / "bridge_chunks.jsonl").read_text().splitlines() if line.strip()]
        by = {}
        for r in rows:
            by.setdefault(r["rollout"], []).append(r)
        table = []
        for rollout in sorted(by):
            rr = by[rollout]
            dit = [(r["t_dit_end_ns"] - r["t_gen_start_ns"]) / 1e9 for r in rr]
            tail = dit[-10:]
            periods = sorted(r["s_per_chunk"] for r in rr[1:])
            table.append(dict(rollout=rollout, chunks=len(rr), first_s=round(dit[0], 4),
                              last10_median_s=round(statistics.median(tail), 4),
                              period_median_s=round(periods[len(periods) // 2], 4), vram_mb=rr[-1]["vram_used_mb"]))
            print(f"| {'不带适配器' if arm == 'base' else '带适配器'} | {rollout} | {len(rr)} | {dit[0]:.3f} | "
                  f"{statistics.median(tail):.4f} | {periods[len(periods) // 2]:.4f} | {rr[-1]['vram_used_mb']} |")
        out[run][arm] = table
    print()
(HERE / "per_rollout.json").write_text(json.dumps(out, indent=1))
