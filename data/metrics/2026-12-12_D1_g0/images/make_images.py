#!/usr/bin/env python3
"""The images of data/metrics/2026-12-12_D1_g0/images/ that were made here on the Mac from the recorded
frames (not in git), with the Mac's Python 3.12 (Pillow, OpenCV 5.0.0), 2026-12-12:

    sheet_lake_forward_s101_chunks6to27.jpg   the lake, chunks 6 to 27 every second one, two frames a
                                              chunk (f00 and f08: every second latent), half size, with the
                                              share of pixels darker than 70 and than 110. Chunk 21 is the
                                              last of rollout 0, chunk 22 the first of rollout 1 (which
                                              starts from the start image again)
    sheet_lake_forward_s101_rollout1.jpg      rollout 1 of the lake (chunks 22 to 43), the first frame of
                                              every chunk, half size, with the chunk and the latent
    lake_flow_chunk8_9.jpg, lake_flow_chunk12_13.jpg   a frame, the DIS flow into the frame two latents
                                              later (speed 0 to 8 px at a quarter resolution, blue to red),
                                              and the pixels where the flow passes its forward-backward
                                              check; the numbers are printed
    sheet_lake_forward_r1.jpg, sheet_wall_forward_s102.jpg, depth_lake.jpg, wall_pair.jpg,
    lake_r1_label_cells.png (train/g0_approach.py --mask-image) were made the same day another way; what
    they show is written in RESULTS.md.

    python3 make_images.py <frames of chunks 6..27, f00 and f08> <frames of chunks 21..43, f00> <output directory>
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw


def sheet(frames, out, step, cols, label):
    names = sorted(n for n in os.listdir(frames) if n.startswith("chunk_") and n.endswith(".jpg"))[::step]
    ims = [Image.open(f"{frames}/{n}").convert("L") for n in names]
    w, h = ims[0].size
    tw, th = w // 2, h // 2
    page = Image.new("L", (cols * tw, ((len(ims) + cols - 1) // cols) * (th + 16)), 255)
    dr = ImageDraw.Draw(page)
    for i, (n, im) in enumerate(zip(names, ims)):
        x, y = (i % cols) * tw, (i // cols) * (th + 16)
        page.paste(im.resize((tw, th)), (x, y + 16))
        dr.text((x + 4, y + 2), label(n, np.asarray(im)), fill=0)
    page.save(out, quality=88)


def flow_look(frames, a_name, b_name, out, s=4):
    a = cv2.imread(f"{frames}/{a_name}", cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(f"{frames}/{b_name}", cv2.IMREAD_GRAYSCALE)
    h, w = a.shape
    a = cv2.resize(a, (w // s, h // s), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (w // s, h // s), interpolation=cv2.INTER_AREA)

    def dis(x, y):
        f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        f.setFinestScale(1)
        f.setUseSpatialPropagation(True)
        return f.calc(np.ascontiguousarray(x), np.ascontiguousarray(y), None)

    f, back = dis(a, b), dis(b, a)
    mag = np.linalg.norm(f, axis=2)
    vv, uu = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float64)
    x, y = (uu + f[..., 0] + 0.5).astype(np.float32), (vv + f[..., 1] + 0.5).astype(np.float32)
    err = np.hypot(f[..., 0] + cv2.remap(back[..., 0], x, y, cv2.INTER_LINEAR, borderValue=np.nan),
                   f[..., 1] + cv2.remap(back[..., 1], x, y, cv2.INTER_LINEAR, borderValue=np.nan))
    trusted = (err <= 1.0 + 0.05 * mag) & np.isfinite(err)
    print(f"{a_name} -> {b_name}: trusted {100 * trusted.mean():.1f} %; speed all: median {np.median(mag):.2f}, "
          f"p90 {np.percentile(mag, 90):.2f}; trusted: median {np.median(mag[trusted]):.2f}, "
          f"p90 {np.percentile(mag[trusted], 90):.2f}, max {mag[trusted].max():.2f}")
    jet = cv2.applyColorMap(np.clip(mag / 8 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    rows = [cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST) for img in
            (cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), jet, cv2.cvtColor((trusted * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    frames, frames1, out = sys.argv[1], sys.argv[2], sys.argv[3]
    sheet(frames, f"{out}/sheet_lake_forward_s101_chunks6to27.jpg", 4, 3,
          lambda n, a: f"chunk {int(n[6:12])} f{n[15:17]}  dark<70: {100 * (a < 70).mean():.1f}%  "
                       f"<110: {100 * (a < 110).mean():.1f}%")
    sheet(frames1, f"{out}/sheet_lake_forward_s101_rollout1.jpg", 1, 4,
          lambda n, a: f"{n[6:12]} f00   rollout 1, chunk {int(n[6:12]) - 22}, latent {4 * (int(n[6:12]) - 22)}")
    flow_look(frames, "chunk_000008_f08.jpg", "chunk_000009_f00.jpg", f"{out}/lake_flow_chunk8_9.jpg")
    flow_look(frames, "chunk_000012_f08.jpg", "chunk_000013_f00.jpg", f"{out}/lake_flow_chunk12_13.jpg")
