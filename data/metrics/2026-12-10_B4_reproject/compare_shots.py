#!/usr/bin/env python3
"""比对截图：同一时刻（相机已经转到 10 度、上屏的这一帧位姿还是 0）、同一帧，开着重投影和关着的两张。

usage（在仓库根目录）：python3 data/metrics/2026-12-10_B4_reproject/compare_shots.py data/metrics/2026-12-10_B4_reproject

读 shot_on、shot_off、shot2x_on、shot2x_off 四个子目录的 renderer.out（截图上是哪一帧）和
client_frames.csv（那一帧的位姿、玩家的朝向），然后：
  - 832x464：拿录制的原始帧按同样的旋转重采样（reference_warp.py 的算法），和开了重投影的截图逐像素
    比；关着重投影的那张直接和原始帧比，应当完全相同（不重投影的拍不重采样）；
  - 1664x928：量两张截图中线附近的横向位移（strip_shift.py 的算法），和 2·fx·tan(差角) 比。
四张截图上的帧不一样时提示重跑（那几次运行差了一个帧边界，比不了）。
"""
import csv
import math
import os
import re
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
from reference_warp import FX, reference, turn_deg     # noqa: E402
from strip_shift import best_shift                     # noqa: E402

SHOTS = ("shot_on", "shot_off", "shot2x_on", "shot2x_off")


def shot_frame(run_dir):
    """截图上是哪一帧：从 renderer.out 的“截图已保存”一行里读 chunk 和 idx。"""
    text = open(f"{run_dir}/renderer.out", encoding="utf-8").read()
    m = re.search(r"截图已保存：.*?c(\d+) f(\d+)", text)
    if not m:
        sys.exit(f"{run_dir}/renderer.out 里没有“截图已保存”一行")
    return int(m.group(1)), int(m.group(2))


def looks(run_dir, chunk, idx):
    """截图那一刻帧的朝向（同一个隐帧的行位姿相同）和玩家的朝向（最后一行）。"""
    rows = list(csv.DictReader(open(f"{run_dir}/client_frames.csv", encoding="utf-8")))
    same = [r for r in rows if int(r["chunk"]) == chunk and int(r["idx"]) == idx and r["frame_yaw_deg"] != ""]
    if not same:
        sys.exit(f"{run_dir}/client_frames.csv 里没有 chunk {chunk} idx {idx} 的位姿")
    last = rows[-1]
    return ((float(same[-1]["frame_yaw_deg"]), float(same[-1]["frame_pitch_deg"])),
            (float(last["cam_yaw_deg"]), float(last["cam_pitch_deg"])))


def stats(diff, mask, name):
    d = diff[mask]
    return (f"  {name}：{mask.sum():7d} 个像素，平均差 {d.mean():.3f}，p99 {np.percentile(d, 99):.1f}，"
            f"最大 {d.max():.0f}（满量程 255）；超过 2 的 {(d > 2).mean() * 100:.2f}%，"
            f"超过 8 的 {(d > 8).mean() * 100:.2f}%")


def main():
    out = sys.argv[1].rstrip("/")
    frames = {name: shot_frame(f"{out}/{name}") for name in SHOTS}
    if len(set(frames.values())) != 1:
        print(f"⚠ 四张截图上的帧不一样：{frames}。那几次运行差了一个帧边界。")
    chunk, idx = frames["shot_on"]
    frame_look, camera_look = looks(f"{out}/shot_on", chunk, idx)
    raw = np.asarray(Image.open(f"{ROOT}/data/recordings/g1_lake/frames/"
                                f"chunk_{chunk:06d}_f{idx:02d}.jpg").convert("RGB"), dtype=np.float64)
    deg = turn_deg(frame_look, camera_look)
    print(f"截图上的帧：chunk {chunk} idx {idx}；它的位姿是朝向 ({frame_look[0]:.3f}, {frame_look[1]:.3f}) 度，"
          f"玩家此刻 ({camera_look[0]:.3f}, {camera_look[1]:.3f}) 度，相差 {deg:.3f} 度")

    print("== 832x464，逐像素")
    ref, inside, _, _ = reference(raw, frame_look, camera_look)
    print(f"取自原始画面之内的像素：{inside.mean() * 100:.2f}%；之外的是钳到边缘的")
    on = np.asarray(Image.open(f"{out}/shot_on.png").convert("RGB"), dtype=np.float64)
    print("开了重投影的截图，和“原始帧按同样的旋转重采样”的参照比：")
    diff = np.abs(ref - on).max(axis=-1)
    print(stats(diff, inside, "画面内"))
    print(stats(diff, ~inside, "画面外"))
    Image.fromarray(np.clip(diff * 8, 0, 255).astype(np.uint8)).save(f"{out}/shot_on_diff_x8.png")
    if len(set(frames.values())) != 1:
        sys.exit("四张截图上的帧不一样：关着重投影的那两张和位移都比不了。重跑 run.sh。")

    off = np.asarray(Image.open(f"{out}/shot_off.png").convert("RGB"), dtype=np.float64)
    d = np.abs(raw - off).max(axis=-1)
    print(f"关着重投影的截图，和原始帧比：平均差 {d.mean():.3f}，最大 {d.max():.0f}"
          f"{'（完全相同）' if d.max() == 0 else ''}；不重投影的拍不重采样")

    print("== 1664x928，中线附近的横向位移")
    on2 = np.asarray(Image.open(f"{out}/shot2x_on.png").convert("RGB"), dtype=np.float64)
    off2 = np.asarray(Image.open(f"{out}/shot2x_off.png").convert("RGB"), dtype=np.float64)
    s, residual, same = best_shift(on2, off2, deg)
    print(f"  两张截图都是 {on2.shape[1]}x{on2.shape[0]}，神经帧的 2 倍")
    print(f"  解析的位移 2·fx·tan({deg:.3f}°)：{2 * FX * math.tan(math.radians(deg)):.1f} 像素")
    print(f"  平移匹配量到的：{s:.2f} 像素（平移后两张的平均差 {residual:.2f}；不平移是 {same:.2f}）")


if __name__ == "__main__":
    main()
