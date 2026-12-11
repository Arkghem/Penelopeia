#!/usr/bin/env python3
"""解析参照：把录制的原始帧按渲染器实际用的旋转重采样，和渲染器的截图逐像素比。

纯旋转的重投影是确定的：给出上屏的这一帧生成时相机的朝向、玩家此刻相机的朝向和内参，每个输出像素
取自原始帧的哪个位置可以解析地算出来（renderer/src/camera/Reproject.h）。这里用 numpy 的双线性采样
加钳边另算一遍，不经过 GPU、o-5M 和渲染器的代码，当作参照。

朝向的约定同客户端相机（camera/Camera.cpp 的 compose）：c2w 的旋转是 Ry(偏航)·Rx(−俯仰)，OpenCV 的轴
（x 右、y 下、z 前），偏航正值向右，俯仰正值向下。内参是神经帧的像素单位，像素中心在 +0.5。截图要和
神经帧一样大（832x464）：warp 通道就是在截图的每个像素中心反算神经帧里的位置，参照照同一个映射算。
放大过的截图多一层插值，只给 strip_shift.py 量位移用。

usage: reference_warp.py 原始帧.jpg 截图.png 帧偏航 帧俯仰 相机偏航 相机俯仰 输出前缀
打印画面内、画面外两组像素的差，以及中线上的横向位移；存 参照图 和 差值图（放大 8 倍）。
"""
import math
import sys

import numpy as np
from PIL import Image

# 引擎 lake 场景的内参，832x464 的像素单位（camera/Reproject.h，取自上游 examples/03/intrinsics.npy）
FX, FY, CX, CY = 415.52978515625, 401.83579305013023, 415.7778625488281, 231.78519337972006


def rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """没有滚转的 c2w 旋转：三列依次是相机的 x（右）、y（下）、z（前）轴在世界里的方向。"""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.array([
        [math.cos(y), -math.sin(y) * math.sin(p), math.sin(y) * math.cos(p)],
        [0.0, math.cos(p), math.sin(p)],
        [-math.sin(y), -math.cos(y) * math.sin(p), math.cos(y) * math.cos(p)],
    ])


def sample_bilinear_clamp(src: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """src 是 H×W×C 的浮点图；x、y 是像素序号（像素中心在整数上），画面之外钳到边缘。"""
    h, w = src.shape[:2]
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = (x - x0)[..., None]
    ty = (y - y0)[..., None]
    top = src[y0, x0] * (1 - tx) + src[y0, x1] * tx
    bottom = src[y1, x0] * (1 - tx) + src[y1, x1] * tx
    return top * (1 - ty) + bottom * ty


def reference(raw: np.ndarray, frame_look, camera_look):
    """返回 (参照图, 画面内的掩码, 源像素序号 sx、sy)。"""
    h, w = raw.shape[:2]
    m = rotation(*frame_look).T @ rotation(*camera_look)      # 帧相机 <- 玩家相机
    uu, vv = np.meshgrid((np.arange(w) + 0.5 - CX) / FX, (np.arange(h) + 0.5 - CY) / FY)
    d = np.stack([uu, vv, np.ones_like(uu)], axis=-1) @ m.T   # 每个输出像素的射线，换到帧相机里
    front = d[..., 2] > 0                                    # 落在帧相机背后的是无效的
    z = np.where(front, d[..., 2], 1.0)
    sx = FX * d[..., 0] / z + CX - 0.5                       # 像素中心在 +0.5，所以序号是坐标减 0.5
    sy = FY * d[..., 1] / z + CY - 0.5
    inside = front & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    return sample_bilinear_clamp(raw, sx, sy), inside, sx, sy


def turn_deg(a, b) -> float:
    """两个朝向之间的转角，同 cam::rotationBetweenDeg。"""
    r = rotation(*a).T @ rotation(*b)
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))))


def main():
    raw_path, shot_path = sys.argv[1], sys.argv[2]
    frame_look = (float(sys.argv[3]), float(sys.argv[4]))
    camera_look = (float(sys.argv[5]), float(sys.argv[6]))
    out = sys.argv[7]
    raw = np.asarray(Image.open(raw_path).convert("RGB"), dtype=np.float64)
    shot = np.asarray(Image.open(shot_path).convert("RGB"), dtype=np.float64)
    if shot.shape != raw.shape:
        sys.exit(f"截图 {shot.shape[1]}x{shot.shape[0]} 和原始帧 {raw.shape[1]}x{raw.shape[0]} 不一样大；"
                 "逐像素的比要在 832x464 上做")
    ref, inside, sx, sy = reference(raw, frame_look, camera_look)
    diff = np.abs(ref - shot).max(axis=-1)
    print(f"截图 {shot.shape[1]}x{shot.shape[0]}；帧的朝向 ({frame_look[0]:.3f}, {frame_look[1]:.3f}) 度，"
          f"玩家的 ({camera_look[0]:.3f}, {camera_look[1]:.3f}) 度，相差 {turn_deg(frame_look, camera_look):.3f} 度")
    print(f"取自原始画面之内的像素：{inside.mean() * 100:.2f}%；之外的是钳到边缘的")
    for name, mask in (("画面内", inside), ("画面外", ~inside)):
        d = diff[mask]
        print(f"  {name}：{mask.sum():7d} 个像素，平均差 {d.mean():.3f}，p99 {np.percentile(d, 99):.1f}，"
              f"最大 {d.max():.0f}（满量程 255）；超过 2 的 {(d > 2).mean() * 100:.2f}%，"
              f"超过 8 的 {(d > 8).mean() * 100:.2f}%")
    print(f"  画面内的系统偏差（截图 − 参照，三个通道一起）：{(shot - ref)[inside].mean():+.4f}")
    row, centre = int(CY), int(CX)
    print(f"  中线上输出的第 {centre} 列取自原始帧的第 {sx[row, centre] + 0.5:.2f} 列，"
          f"位移 {sx[row, centre] - centre:+.2f} 像素")
    Image.fromarray(np.clip(ref, 0, 255).astype(np.uint8)).save(out + "_ref.png")
    Image.fromarray(np.clip(diff * 8, 0, 255).astype(np.uint8)).save(out + "_diff_x8.png")


if __name__ == "__main__":
    main()
