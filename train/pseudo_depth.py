#!/usr/bin/env python3
"""Inverse-depth pseudo-labels for the D1 recordings: a monocular estimator on the recorded frames, one
map per latent frame, on the latent grid. The labels are relative (the estimator's own disparity); one
affine per rollout puts them into the model's length unit later (train/depth_units.py).

    python train/pseudo_depth.py --fetch                        # once: the estimator from ModelScope
    python train/pseudo_depth.py --recording '~/d1/recordings/*'

Writes depth/chunk_NNNNNN.npy, float32 [4, lat_h, lat_w], next to the latents, and depth_meta.json next
to session.json. --tag writes depth<tag>/ instead, for the metric model's cross-check. For each latent frame the frame that ends it is used (frames 0, 4, 8, 12 of a chunk:
the VAE is causal, latent k covers frames up to 4k, and the pose of latent k is the camera at its end),
box-averaged 8x8 by the same function the client will use for its height map (depth_adapter.to_latent_grid).

The estimator is Depth Anything V2 Small. Its raw output is used, not the per-image min-max
normalisation of the transformers pipeline: that one changes the scale with whatever is farthest and
nearest in view, and the calibration fits one affine for a whole rollout. --units meters is for the
metric variants (they predict depth, this stores its inverse); the metric outdoor model is the optional
cross-check of the calibration.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from depth_adapter import to_latent_grid  # noqa: E402

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
METRIC = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
# ModelScope served the weights at 11.7 MB/s on 2026-12-12 where hf-mirror.com gave 0.23 and
# huggingface.co 0.05 (the pod's outbound network; AGENTS.md, 云端 pod 连接)
MIRROR = "https://www.modelscope.cn/models/{model}/resolve/master/{file}"
FILES_API = "https://www.modelscope.cn/api/v1/models/{model}/repo/files"
FRAMES_PER_LATENT = 4
FORMAT = 1


def frame_of_latent(k: int) -> int:
    """The frame of a chunk that ends latent frame k: 0, 4, 8, 12. The first chunk of a rollout has 13
    frames (its first latent is the start image), the others 16; the indices are the same in both."""
    return FRAMES_PER_LATENT * k


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(model: str, root: Path) -> Path:
    """Download the estimator's three files from ModelScope into root/<model name>; each file is skipped
    when it is there with the hash ModelScope lists (or, when the listing cannot be had, any file)."""
    import urllib.request
    out = root / model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    expected = {}
    try:
        with urllib.request.urlopen(FILES_API.format(model=model), timeout=30) as r:
            listing = json.loads(r.read())
        for f in listing["Data"]["Files"]:
            expected[f["Path"]] = f.get("Sha256", "").lower()
    except Exception as e:                                   # the listing is a nicety, the files are the point
        print(f"fetch: no file listing from ModelScope ({e}); downloading without a hash to check against")
    for name in FILES:
        path = out / name
        if path.is_file() and (not expected.get(name) or sha256(path) == expected[name]):
            continue
        url = MIRROR.format(model=model, file=name)
        print(f"fetch {url}", flush=True)
        t0 = time.monotonic()
        with urllib.request.urlopen(url, timeout=600) as r, open(path, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        digest = sha256(path)
        if expected.get(name) and digest != expected[name]:
            sys.exit(f"fetch: {path} has sha256 {digest}, ModelScope lists {expected[name]}")
        print(f"  {path.stat().st_size / 2**20:.1f} MB in {time.monotonic() - t0:.1f} s, sha256 {digest[:16]}", flush=True)
    (out / "source.json").write_text(json.dumps(dict(model=model, mirror=MIRROR, files=expected), indent=1))
    return out


class DepthEstimator:
    """Images -> inverse depth at the frame's resolution, float32. `model_dir` is a local directory."""

    def __init__(self, model_dir, device, units="disparity", batch=4):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_dir).to(self.device).eval()
        self.units, self.batch, self.model_dir = units, batch, Path(model_dir)

    def __call__(self, images) -> np.ndarray:
        """images: list of PIL images, one frame each. Returns [n, H, W] float32 inverse depth."""
        out = []
        for i in range(0, len(images), self.batch):
            inputs = self.processor(images=list(images[i:i + self.batch]), return_tensors="pt").to(self.device)
            with torch.no_grad():
                predicted = self.model(**inputs).predicted_depth          # at the processor's size: 924x518
            size = [images[0].size[1], images[0].size[0]]                  # for 832x464, not the frame's
            predicted = torch.nn.functional.interpolate(predicted.unsqueeze(1), size=size, mode="bicubic",
                                                         align_corners=False)[:, 0]      # as the pipeline does
            d = predicted.float()
            out.append((1.0 / d.clamp(min=1e-3) if self.units == "meters" else d).cpu().numpy())
        return np.concatenate(out)

    def describe(self) -> dict:
        cfg = json.loads((self.model_dir / "config.json").read_text())
        return dict(model_dir=str(self.model_dir), model_type=cfg.get("model_type"), units=self.units,
                    config_sha256=sha256(self.model_dir / "config.json"),
                    weights_sha256=sha256(self.model_dir / "model.safetensors"))


def frames_dir(rec: Path) -> Path:
    return rec / "frames"


def chunk_is_complete(row: dict, rec: Path, first_of_rollout: bool) -> bool:
    n = 4 * (FRAMES_PER_LATENT - 1) + 1 if first_of_rollout else 16
    return row["frames"] == n and all(
        (frames_dir(rec) / f"chunk_{row['chunk']:06d}_f{idx:02d}.jpg").is_file() for idx in (0, 4, 8, 12))


def label_recording(rec: Path, estimator, overwrite=False, tag="") -> dict:
    """depth<tag>/chunk_NNNNNN.npy for every complete chunk of the recording."""
    from PIL import Image
    rec = Path(rec).expanduser()
    session = json.loads((rec / "session.json").read_text())
    rows = [json.loads(line) for line in (rec / "chunks.jsonl").read_text().splitlines() if line]
    (rec / f"depth{tag}").mkdir(exist_ok=True)
    stats, done, skipped = [], 0, 0
    for i, row in enumerate(rows):
        first = i == 0 or rows[i - 1]["rollout"] != row["rollout"]
        if not chunk_is_complete(row, rec, first):
            continue
        out = rec / f"depth{tag}" / f"chunk_{row['chunk']:06d}.npy"
        if out.is_file() and not overwrite:
            skipped += 1
            continue
        images = [Image.open(frames_dir(rec) / f"chunk_{row['chunk']:06d}_f{frame_of_latent(k):02d}.jpg").convert("RGB")
                  for k in range(FRAMES_PER_LATENT)]
        d = estimator(images)                                        # [4, H, W] inverse depth
        lat = to_latent_grid(torch.from_numpy(d)).numpy().astype(np.float32)     # [4, H / 8, W / 8]
        lat_h, lat_w = session["height"] // 8, session["width"] // 8
        if lat.shape != (FRAMES_PER_LATENT, lat_h, lat_w):
            sys.exit(f"{out}: got {lat.shape}, expected {(FRAMES_PER_LATENT, lat_h, lat_w)}")
        if not np.isfinite(lat).all():
            sys.exit(f"{out}: the estimator returned values that are not finite")
        np.save(out, lat)
        done += 1
        stats.append([float(lat.min()), float(lat.max()), float(lat.mean())])
    return dict(chunks_labelled=done, chunks_already_done=skipped, chunks_in_recording=len(rows),
                inverse_depth_min=min(s[0] for s in stats) if stats else None,
                inverse_depth_max=max(s[1] for s in stats) if stats else None,
                inverse_depth_mean=float(np.mean([s[2] for s in stats])) if stats else None)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", default=MODEL, help="the estimator (a ModelScope model id, or a local directory)")
    p.add_argument("--models-dir", default="~/models", help="where --fetch puts it / where to look it up")
    p.add_argument("--units", choices=("disparity", "meters"), default="disparity",
                   help="disparity: the relative models' raw output is stored as it is; meters: the metric "
                        "models predict depth and its inverse is stored")
    p.add_argument("--fetch", action="store_true", help="download the model and exit")
    p.add_argument("--recording", nargs="*", default=[], help="recordings (directories or globs)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--tag", default="", help="a suffix for the files: depth<tag>/ and depth_meta<tag>.json")
    args = p.parse_args(argv)

    model_dir = Path(args.model) if Path(args.model).expanduser().is_dir() else fetch(args.model, Path(args.models_dir).expanduser())
    if args.fetch:
        print(f"FETCHED {model_dir}", flush=True)
        return 0
    import dataset
    paths = dataset.recording_paths(args.recording)
    if not paths:
        sys.exit(f"no recording under {args.recording}")
    estimator = DepthEstimator(model_dir, args.device, args.units, args.batch)
    for rec in paths:
        t0 = time.monotonic()
        summary = label_recording(rec, estimator, args.overwrite, args.tag)
        meta = dict(format=FORMAT, file=f"depth{args.tag}/chunk_NNNNNN.npy", dtype="float32",
                    shape=[FRAMES_PER_LATENT, "lat_h", "lat_w"],
                    meaning="the estimator's inverse depth d at the latent grid, uncalibrated: "
                            "train/depth_units.py fits q = a * d + b per rollout",
                    frame_of_latent=[frame_of_latent(k) for k in range(FRAMES_PER_LATENT)],
                    estimator=estimator.describe(), recording=rec.name, **summary)
        (rec / f"depth_meta{args.tag}.json").write_text(json.dumps(meta, indent=1))
        print(f"DEPTH {rec.name}: " + json.dumps(summary) + f" in {time.monotonic() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
