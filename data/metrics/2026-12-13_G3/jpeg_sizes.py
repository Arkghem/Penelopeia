#!/usr/bin/env python3
"""同一批真帧（留图里的 PNG）用 libjpeg 按 4:2:0 重编，每个质量量每张多少 KB。估计桥接的码率用。

  python3 jpeg_sizes.py <PNG>... 
"""
import io
import statistics
import sys

from PIL import Image

pictures = [Image.open(p).convert("RGB") for p in sys.argv[1:]]
print("%d 张真帧，%dx%d；JPEG 4:2:0" % (len(pictures), pictures[0].width, pictures[0].height))
for quality in (75, 60, 50, 40, 30, 20):
    sizes = []
    for im in pictures:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality, subsampling=2)
        sizes.append(len(buf.getvalue()) / 1024.0)
    mid = statistics.median(sizes)
    print("质量 %2d：每张 %5.1f 到 %5.1f KB，中位数 %5.1f KB，16 帧每秒是 %.2f MB/s"
          % (quality, min(sizes), max(sizes), mid, mid * 1024 * 16 / 1e6))
