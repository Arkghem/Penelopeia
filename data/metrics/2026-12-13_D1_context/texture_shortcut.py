#!/usr/bin/env python3
"""Is "texture where it is near" a shortcut the training data offers? The adapter's pictures are a texture
whose strength goes with the inverse depth (lattice.md); one reason could be that in the recordings near
cells carry more high-frequency energy than far ones, so that would be a cheap way down the denoising loss.
For the chunks of a few recordings this reads, per latent cell, the label's inverse depth q and the
latent's high-frequency energy (the mean over the 16 channels of the absolute Laplacian), and their rank
correlation over the cells of a frame.

Three readings hold in check that it is depth and not the place in the picture (near is low in a picture,
and the ground is more detailed than the sky):

- within bands: the correlation inside each of six bands of rows, where the rows' own difference is out;
- no sky: the correlation over the cells above the 15th percentile of q (the sky is smooth and far);
- another frame: the correlation of this frame's q with the energy, at the same cells, of another chunk's
  frame (the ground is low in both, the structure is not shared).

And the correlation of the energy with the row of the cell, for scale.

    python3 texture_shortcut.py <recordings root> <recording>...      # writes texture_shortcut.json next to itself
    python3 texture_shortcut.py --table                                 # ... and texture_shortcut.md from that JSON

Run on the pod, where the recordings are (CPU: numpy and scipy); --table anywhere. The first chunk of a
rollout (13 frames, warm) is left out. What comes out is the median over the frames of a recording.

What came out (texture_shortcut.md): the link is weak, +0.16 to +0.25, and mostly the place in the picture:
within bands of rows +0.02 to +0.09, against another frame's energy +0.12 to +0.21. It does not explain the
texture; RESULTS.md explains it from the adapter's form instead.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
BANDS = 6


def laplacian(x):
    """x [C, H, W] -> [H - 2, W - 2]: the mean over the channels of the absolute four-neighbour Laplacian."""
    return np.abs(x[:, 1:-1, 2:] + x[:, 1:-1, :-2] + x[:, 2:, 1:-1] + x[:, :-2, 1:-1] - 4 * x[:, 1:-1, 1:-1]).mean(axis=0)


def rho(a, b):
    return float(spearmanr(a.ravel(), b.ravel()).correlation)


def frames(folder, row):
    """[(q, e)] of a chunk: the label's q and the latent's energy, per frame, over the inner cells."""
    x = np.load(folder / "latents" / f"chunk_{row['chunk']:06d}.npy")
    d = np.load(folder / "depth_metric" / f"chunk_{row['chunk']:06d}.npy")
    x = np.moveaxis(x, list(x.shape).index(16), 0)            # [16, F, H, W]
    return [(d[i][1:-1, 1:-1], laplacian(x[:, i])) for i in range(min(x.shape[1], d.shape[0]))]


def readings(q, e):
    h = q.shape[0]
    bands = [rho(q[r0:r1], e[r0:r1]) for r0, r1 in ((b * h // BANDS, (b + 1) * h // BANDS) for b in range(BANDS))]
    keep = q > np.percentile(q, 15)
    rows = np.broadcast_to(np.arange(h)[:, None], q.shape)
    return dict(all=rho(q, e), bands=float(np.median(bands)), no_sky=rho(q[keep], e[keep]), row=float(rho(rows, e)),
                energy=float(e.mean()))


def one(folder):
    rows = [r for r in (json.loads(line) for line in (folder / "chunks.jsonl").read_text().splitlines() if line) if not r.get("warm")]
    rows = [r for r in rows if (folder / "latents" / f"chunk_{r['chunk']:06d}.npy").is_file() and (folder / "depth_metric" / f"chunk_{r['chunk']:06d}.npy").is_file()]
    chunks = [frames(folder, r) for r in rows]
    out = []
    for j, chunk in enumerate(chunks):
        other = chunks[(j + 1) % len(chunks)]
        for i, (q, e) in enumerate(chunk):
            r = readings(q, e)
            r["another_frame"] = rho(q, other[min(i, len(other) - 1)][1])
            out.append(r)
    med = lambda k: float(np.median([r[k] for r in out]))
    return dict(frames=len(out), all=med("all"), bands=med("bands"), no_sky=med("no_sky"), another_frame=med("another_frame"), row=med("row"),
                energy=med("energy"))


def main(argv=None):
    argv = argv or sys.argv
    root = Path(argv[1]).expanduser()
    out = {}
    for name in argv[2:]:
        if (root / name / "depth_metric").is_dir():
            out[name] = one(root / name)
            print(name, json.dumps(out[name]))
    (HERE / "texture_shortcut.json").write_text(json.dumps(out, indent=1))
    table()


def table():
    out = json.loads((HERE / "texture_shortcut.json").read_text())
    head = ["录制", "帧", "q 对能量", "同一条带里", "去掉天空", "对另一帧的能量", "行号对能量"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, r in out.items():
        cells = [name, str(r["frames"])] + [f"{r[k]:+.2f}".replace("-", "\u2212") for k in ("all", "bands", "no_sky", "another_frame", "row")]
        lines.append("| " + " | ".join(cells) + " |")
    (HERE / "texture_shortcut.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    table() if "--table" in sys.argv else main()
