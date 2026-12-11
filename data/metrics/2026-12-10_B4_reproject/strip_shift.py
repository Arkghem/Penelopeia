#!/usr/bin/env python3
"""量两张截图之间的横向位移：同一时刻、同一帧，一张做了重投影、一张没做。

重投影之后画面整体向转向的反方向移，中线上移 fx·tan(差角) 个神经帧像素（只有偏航时）。位移随列略变
（正切的非线性），所以只取中线附近窄窄的一条：竖直中线附近的 48 行、横向中线附近的 120 列。对每一个
候选位移把没做重投影的那张沿横向平移（双线性），和做了重投影的那张比平均差，取最小的那个。

usage: strip_shift.py 做了重投影的.png 没做的.png 差角(度)
"""
import math
import sys

import numpy as np
from PIL import Image

FX = 415.52978515625          # lake 场景的内参，神经帧的像素单位（camera/Reproject.h）
CX, CY = 415.7778625488281, 231.78519337972006
NEURAL_WIDTH = 832


def shift_x(img: np.ndarray, s: float) -> np.ndarray:
    """沿横向平移 s 像素（双线性），出界的部分钳到边缘。"""
    w = img.shape[1]
    x = np.arange(w) + s
    x0 = np.floor(x).astype(np.int64)
    t = (x - x0)[None, :, None]
    x0 = np.clip(x0, 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    return img[:, x0] * (1 - t) + img[:, x1] * t


def best_shift(on: np.ndarray, off: np.ndarray, deg: float, half: int = 60):
    """返回 (量到的位移像素, 平移之后的平均差, 不平移的平均差)。"""
    w = on.shape[1]
    scale = w / NEURAL_WIDTH
    rows = slice(int(CY * scale) - 24, int(CY * scale) + 24)
    centre = int(CX * scale)
    cols = slice(centre - half, centre + half)
    want = FX * scale * math.tan(math.radians(deg))
    best, best_s = None, None
    for s in np.arange(want - 12 * scale, want + 12 * scale + 1e-9, 0.25):
        # 做了重投影的第 x 列就是没做的那张的第 x + s 列
        d = np.abs(on[rows, cols] - shift_x(off[rows], s)[:, cols]).mean()
        if best is None or d < best:
            best, best_s = d, s
    same = np.abs(on[rows, cols] - off[rows, cols]).mean()
    return best_s, best, same


def main():
    on = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.float64)
    off = np.asarray(Image.open(sys.argv[2]).convert("RGB"), dtype=np.float64)
    deg = float(sys.argv[3])
    if on.shape != off.shape:
        sys.exit(f"两张截图不一样大：{on.shape} 和 {off.shape}")
    s, residual, same = best_shift(on, off, deg)
    scale = on.shape[1] / NEURAL_WIDTH
    print(f"截图 {on.shape[1]}x{on.shape[0]}（神经帧的 {scale:g} 倍）")
    print(f"  解析的位移 {scale:g}·fx·tan({deg:g}°)：{FX * scale * math.tan(math.radians(deg)):.1f} 像素")
    print(f"  平移匹配量到的：{s:.2f} 像素（平均差 {residual:.2f}）；不平移时两张的平均差 {same:.2f}")


if __name__ == "__main__":
    main()
