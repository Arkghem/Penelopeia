#!/usr/bin/env python3
"""What a recording holds for training, at a glance: per rollout its usable chunks in each depth mode,
the files that are there, and what session.json says about missing extras.

    python train/rec_info.py --recording '~/d1/recordings/*'
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--recording", nargs="+", required=True, help="recordings (directories or globs)")
    args = p.parse_args(argv)
    import dataset

    paths = dataset.recording_paths(args.recording)
    if not paths:
        sys.exit(f"no recording (a directory with session.json) under {args.recording}")
    total = Counter()
    for path in paths:
        rec = dataset.Recording(path)
        rows = Counter(r["rollout"] for r in rec.chunks)
        s = rec.session
        print(f"{rec.dir.name}: {s['width']}x{s['height']} scene={s.get('scene')} route={s.get('route')} "
              f"seed={s.get('seed')} preset={s.get('preset')} source={s.get('source')}")
        print(f"  prompt: {rec.prompt[:90]!r}")
        print(f"  chunks={len(rec.chunks)} frames={s.get('frames')} steady={s.get('steady_s')}s "
              f"missing_extras={s.get('missing_extras')} dropped={s.get('dropped_chunks')} error={s.get('error')}")
        for depth in ("none", "raw", "gauge"):
            try:
                usable = [e for e in rec.rollouts(depth)]
            except FileNotFoundError as e:
                print(f"  {depth}: REFUSED ({str(e).splitlines()[0][:110]})")
                continue
            print(f"  {depth}: {len(usable)} rollouts, {sum(len(e['chunks']) for e in usable)} chunks "
                  f"{[len(e['chunks']) for e in usable]}")
            total[depth] += sum(len(e['chunks']) for e in usable)
        for rollout in sorted(rows):
            files = [len(list((rec.dir / d).glob("chunk_*.npy"))) if (rec.dir / d).is_dir() else 0
                     for d in ("latents", "depth")]
            y = rec.y_file(rollout)
            yshape = np.load(y, mmap_mode="r").shape if y.is_file() else None
            print(f"  rollout {rollout}: {rows[rollout]} chunks in chunks.jsonl, latents={files[0]} depth={files[1]} "
                  f"y={yshape} gauge={'yes' if str(rollout) in rec.gauge else 'no'}")
    print(f"TOTAL usable chunks: {dict(total)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
