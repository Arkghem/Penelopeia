#!/usr/bin/env python3
"""按内参算的几何量（不是实测）：旋转的重投影里，输出画面有多少像素取自原画面之外，以及把边缘推出屏幕
要放大多少倍。之外的那部分渲染器钳到边缘，是从边界像素拉出来的条纹（失败案例分析用）。

usage: python3 outside_fraction.py      打印一张表
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference_warp import FX, FY, CX, CY, reference     # noqa: E402

WIDTH, HEIGHT = 832, 464


def zoom_to_hide(yaw_deg: float) -> float:
    """把画面放大 s 倍（焦距乘 s）之后，转向 yaw_deg 露出的那一侧刚好出屏的最小的 s。
    输出的右边缘在放大后的相机里偏 φ = atan(x / (fx·s))，换回没放大的源帧是 fx·tan(θ + φ) + cx。"""
    def outside(s: float) -> float:
        x = WIDTH - CX
        return FX * math.tan(math.radians(yaw_deg) + math.atan(x / (FX * s))) + CX - WIDTH
    low, high = 1.0, 8.0
    for _ in range(80):
        mid = (low + high) / 2
        if outside(mid) > 0:
            low = mid
        else:
            high = mid
    return high


def main():
    blank = np.zeros((HEIGHT, WIDTH, 3))
    print("纯偏航：")
    print("  差角    画面之外    中线上从第几列起取自画面之外    中线的位移      把边缘推出屏幕要放大")
    for deg in (2.5, 5, 10, 15, 20, 30, 45):
        _, inside, _, _ = reference(blank, (0.0, 0.0), (float(deg), 0.0))
        row = HEIGHT // 2
        first = int(np.argmax(~inside[row]))
        zoom = zoom_to_hide(deg)
        zoom_text = f"{zoom:.2f} 倍" if zoom < 7.99 else "放多大都不够"
        print(f"  {deg:5.1f}°  {(~inside).mean() * 100:6.2f}%     {first:>4}（共 {WIDTH} 列）"
              f"                 {FX * math.tan(math.radians(deg)):7.1f} 像素      {zoom_text}")
    print("只俯仰：")
    for deg in (10, 15):
        _, inside, _, _ = reference(blank, (0.0, 0.0), (0.0, float(deg)))
        print(f"  {deg:5.1f}°  {(~inside).mean() * 100:6.2f}%")


if __name__ == "__main__":
    main()
