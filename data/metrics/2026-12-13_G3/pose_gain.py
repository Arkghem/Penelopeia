#!/usr/bin/env python3
"""模型有没有按给它的位姿转：拿留图量“转了多少度”，不和 PSNR 比（G3，2026-12-13）。

  python3 pose_gain.py <指标目录> --dump <留图目录> [--axis yaw|pitch] [--out 结果.json] [--csv 逐帧的表]
  python3 pose_gain.py --selftest

为什么要这个量：长城满屏是树叶，PSNR 对纹理重合成极敏感。接上那一拍，新帧的构图和旧帧被重投影转过去的那张
重合，PSNR 却只有 14 分贝（树叶重新长了一遍）；事先定的“落差 8 到 12 分贝”在这个场景里量的是纹理，不是转角。
所以这里不看像素差多少，看两张图要转多少度才对得上。

做法：两张图都转成亮度、高斯模糊（压掉纹理），然后拿针孔模型的旋转把第一张重新采样（和渲染器的重投影同一条
数学，内参也是同一份），在角度上找归一化互相关最大的那一个。先四分之一分辨率粗找，再半分辨率细找。
**重投影只有旋转、没有补全**：相机转过去以后，新帧上屏时照样被转，转出画面的那一条是拉伸的条纹。对齐的时候
这一条不算画面（每张图带一张有效位，只在两张都有效的地方比）。第一版没有剔，俯仰 15 度那一遍“底噪”量出 −30 度，
就是拿条纹对出来的。
**符号**：相机的约定是偏航右转为正、俯仰向下看为正，`warp_applied_deg` 只有大小。第二版转回去的时候不分方向、俯仰
还按反的符号转，“底噪”量出 −20.9 度；现在方向从“相机的朝向减去帧的朝向”来，另外拿真实的数据查一遍自洽
（下面的第 4 项）。

量三样（偏航那一遍；俯仰同理，换成绕横轴的角）：
  1. 接上那一拍连不连：上屏的图（接上前一拍，带着重投影）和上屏的图（接上那一拍）之间对得最好的转角。
     模型照着位姿转了，是 0 度上下；没照着，是负的“接上前一拍的差角”（画面跳回去）。
  2. 一共转了多少：转向以前的一帧（当作 0 度）到接上那一拍的转角，对着声明的角。
  3. 每一张换了神经帧的拍：帧声明的朝向（client_frames.csv 的 frame_yaw，来自 ACK 的回显）和量出来的
     转角。量出来的 ≈ 声明的，增益是 1；一直是 0，模型没理位姿。转向以前声明的都是 0 度，那一段量出来的是
     底噪，也是“相机不动的时候模型自己转不转”。
  4. 自洽：同一张神经帧、重投影的角度不同的相邻两拍，各自转回去应该对得上（转角是 0）。
第 3 项有两种量法：直接（对着参照）和链式（对着上一张再累加，`chained_deg`）。转得多的时候参照和这一张重叠得少，
直接量法的互相关掉下去（r60 是 0.206），那时看链式的；转 20 度的几遍上两种对得上，链式才可信。

声明朝向相同的帧之间模型自己也会动（前后帧不是同一张画），所以这里的数有底噪，看第 3 项里 0 度那一段。
留图要配 --no-hud。要 numpy、Pillow 和 scipy。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

FX, FY, CX, CY = 415.530, 401.836, 415.778, 231.785      # 832x464 的像素，渲染器启动时打印的那一组
BLUR = 2.0                                               # 压掉纹理用的模糊，像素


def bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """按下标坐标 (u, v) 双线性采样，出了数组钳到边缘。"""
    h, w = img.shape
    u0 = np.clip(np.floor(u), 0, w - 1).astype(np.intp)
    v0 = np.clip(np.floor(v), 0, h - 1).astype(np.intp)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    fu = np.clip(u - u0, 0.0, 1.0)
    fv = np.clip(v - v0, 0.0, 1.0)
    top = img[v0, u0] * (1.0 - fu) + img[v0, u1] * fu
    bottom = img[v1, u0] * (1.0 - fu) + img[v1, u1] * fu
    return top * (1.0 - fv) + bottom * fv


def rotate(img: np.ndarray, yaw: float = 0.0, pitch: float = 0.0, scale: float = 1.0,
           keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """把画面按“玩家向右转 yaw 度、向下看 pitch 度”重新采样。返回（新图，有效位）。

    相机的约定和 client_frames.csv 一致：偏航右转为正，俯仰向下看为正。输出像素 (u, v) 取源画面里方向
    R·(X, Y, 1) 上的值，X = (u−cx)/fx、Y = (v−cy)/fy；所以向右转 θ 以后画面中心的来源是 u = cx + fx·tan θ，
    向下看 p 以后是 v = cy + fy·tan p（画面往上挪）。出了源画面的地方钳到边缘
    （和渲染器一样），有效位标出哪些像素是真的从源画面内部、并且是 keep 标出来的那一部分取的。scale 是这张图相对
    832x464 的缩放，内参跟着缩。
    """
    h, w = img.shape
    fx, fy, cx, cy = FX * scale, FY * scale, CX * scale, CY * scale
    x = ((np.arange(w, dtype=np.float32) + 0.5) - cx) / fx
    y = ((np.arange(h, dtype=np.float32) + 0.5) - cy) / fy
    grid_x, grid_y = np.meshgrid(x, y)
    cy_, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    x1 = cy_ * grid_x + sy                 # 先绕竖直轴转 yaw
    z1 = -sy * grid_x + cy_
    y2 = cp * grid_y + sp * z1             # 再绕横轴转 pitch（向下看：正）
    z2 = -sp * grid_y + cp * z1
    u = cx + fx * x1 / z2 - 0.5             # 连续像素坐标换成数组下标（下标 i 的格子的中心在 i + 0.5）
    v = cy + fy * y2 / z2 - 0.5
    edge = 4.0 * scale
    valid = (u >= edge) & (u <= w - 1.0 - edge) & (v >= edge) & (v <= h - 1.0 - edge)
    if keep is not None:
        valid &= bilinear(keep.astype(np.float32), u, v) > 0.999
    # 每重采样一次，条纹沿着边缘渗进一个像素：有效位往里收 2 个像素
    valid = binary_erosion(valid, structure=np.ones((5, 5), bool))
    return bilinear(img, u, v), valid


def full_like(img: np.ndarray) -> np.ndarray:
    return np.ones(img.shape, bool)


def luminance(rgba: np.ndarray, blur: float = BLUR) -> np.ndarray:
    gray = (0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]).astype(np.float32)
    return gaussian_filter(gray, blur, mode="reflect")


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) < 200:                # 转得太多、两张图没有重叠的地方：这个角度不作数
        return -1.0
    x = a[mask]
    y = b[mask]
    x = x - x.mean()
    y = y - y.mean()
    den = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
    return float(np.dot(x, y)) / den if den > 0.0 else 0.0


def shrink(img: np.ndarray, factor: int) -> np.ndarray:
    h, w = img.shape[0] // factor * factor, img.shape[1] // factor * factor
    return img[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def shrink_keep(keep: np.ndarray, factor: int) -> np.ndarray:
    h, w = keep.shape[0] // factor * factor, keep.shape[1] // factor * factor
    return keep[:h, :w].reshape(h // factor, factor, w // factor, factor).all(axis=(1, 3))


def best_angle(src: np.ndarray, keep_src: np.ndarray, dst: np.ndarray, keep_dst: np.ndarray,
               axis: str = "yaw", centre: float = 0.0, span: float = 50.0) -> tuple[float, float]:
    """把 src 转多少度才和 dst 最像，只在两张图的有效位都成立的地方比（重投影出画的条纹不算画面）。
    粗找在四分之一分辨率上，细找在半分辨率上。返回（角度，互相关）。"""
    def score(a: float, factor: int, scale: float) -> float:
        warped, mask = rotate(shrink(src, factor), scale=scale, keep=shrink_keep(keep_src, factor), **{axis: a})
        return ncc(warped, shrink(dst, factor), mask & shrink_keep(keep_dst, factor))

    coarse_angles = np.arange(centre - span, centre + span + 0.5, 1.0)
    c = float(coarse_angles[int(np.argmax([score(float(a), 4, 0.25) for a in coarse_angles]))])
    fine_angles = np.arange(c - 1.5, c + 1.51, 0.1)
    fine = [score(float(a), 2, 0.5) for a in fine_angles]
    k = int(np.argmax(fine))
    value = float(fine_angles[k])
    if 0 < k < len(fine) - 1:                 # 抛物线插值，压到 0.1 度以下
        d = (fine[k - 1] - 2.0 * fine[k] + fine[k + 1])
        if d < 0.0:
            value += float(0.1 * 0.5 * (fine[k - 1] - fine[k + 1]) / d)
    return value, float(fine[k])


def load(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def analyze(metrics_dir: str, dump_dir: str, axis: str) -> dict:
    with open(os.path.join(metrics_dir, "client_frames.csv"), newline="") as f:
        frames = [r for r in csv.DictReader(f)]
    with open(os.path.join(dump_dir, "beats.csv"), newline="") as f:
        beats = list(csv.DictReader(f))
    by_time = {r["t_submit_ns"]: i for i, r in enumerate(frames)}
    for b in beats:
        b["frame"] = frames[by_time[b["t_submit_ns"]]]
        b["n"] = int(b["beat"])
    declared_of = lambda b: float(b["frame"][f"frame_{axis}_deg"]) if b["frame"][f"frame_{axis}_deg"] else None
    applied_of = lambda b: float(b["warp_applied_deg"])
    # 接上那一拍：pose_delta_deg 峰值以后第一次落回 0.01 度以下（和 analyze_turn.py 一样）
    delta = [(i, float(r["pose_delta_deg"])) for i, r in enumerate(frames) if r["pose_delta_deg"]]
    rise = next(i for i, d in delta if d >= 1.0)
    peak = max((d, -i) for i, d in delta if i >= rise)[1] * -1      # 并列时取最早的那一拍
    caught = next(i for i, d in delta if i > peak and d < 0.01)
    dumped = {b["n"]: b for b in beats}

    def displayed(n: int) -> np.ndarray:
        return luminance(load(os.path.join(dump_dir, dumped[n]["file"])))

    def warp_of(n: int) -> float:
        """这一拍重投影转了多少度，带符号（相机相对这一帧往哪边转）。warp_applied_deg 只有大小，方向从
        “相机的朝向减去帧的朝向”来。"""
        f = dumped[n]["frame"]
        a = applied_of(dumped[n])
        way = float(f[f"cam_{axis}_deg"]) - float(f[f"frame_{axis}_deg"])
        return math.copysign(a, way) if way != 0.0 else a

    def native(n: int) -> tuple[np.ndarray, np.ndarray]:
        """这一拍上屏的神经帧本身（重投影过的，转回去），和它哪些像素是真的：转向以后新帧上屏时相机已经转过去了，
        重投影照样把它转，转出画面的那一条是拉伸的条纹，不算画面。"""
        a = warp_of(n)
        if a == 0.0:
            return displayed(n), full_like(displayed(n))
        return rotate(displayed(n), **{axis: -a})

    def shown(n: int) -> tuple[np.ndarray, np.ndarray]:
        """这一拍上屏的画面（带着重投影），和它哪些像素取自神经帧内部。"""
        a = warp_of(n)
        if a == 0.0:
            return displayed(n), full_like(displayed(n))
        return displayed(n), rotate(np.ones_like(displayed(n)), **{axis: a})[1]

    # 1. 接上那一拍连不连
    out = {"metrics": metrics_dir, "dump": dump_dir, "axis": axis, "catchup": caught, "rise": rise, "peak": peak}
    if caught in dumped and caught - 1 in dumped:
        before, keep_before = shown(caught - 1)
        after, keep_after = native(caught)
        a, c = best_angle(before, keep_before, after, keep_after, axis, centre=0.0, span=20.0)
        out["continuity_deg"] = a
        out["continuity_ncc"] = c
        out["delta_before_deg"] = float(dumped[caught - 1]["frame"]["pose_delta_deg"])
        out["streak_share_before"] = 1.0 - float(keep_before.mean())       # 接上前一拍画面里出画的条纹占多少
        both = rotate(np.ones_like(before), keep=keep_before, **{axis: a})[1] & keep_after
        out["continuity_valid_share"] = float(both.mean())
        # 对照：同一张旧帧，不转（重投影放开）直接和新帧比
        out["continuity_ncc_unrotated"] = ncc(before, after, keep_before & keep_after)
    # 2. 一共转了多少：参照是留图里第一张换了神经帧、没重投影的拍
    ref = next(b for b in beats if b["upload"] == "1" and applied_of(b) == 0.0 and declared_of(b) is not None)
    ref_img, ref_keep = native(ref["n"])
    ref_declared = declared_of(ref)
    out["reference_beat"] = ref["n"]
    out["reference_declared_deg"] = ref_declared
    if caught in dumped:
        want = (declared_of(dumped[caught]) or 0.0) - ref_declared
        a, c = best_angle(ref_img, ref_keep, displayed(caught), full_like(ref_img), axis, centre=want, span=30.0)
        out["total_deg"] = a
        out["total_declared_deg"] = want
        out["total_ncc"] = c
    # 3. 每一张换了神经帧的拍。两种量法：
    #    直接：对着参照量（搜索的中心跟着声明的转角走：模型照着转的，峰在中心附近；没理位姿的，峰落在离中心
    #          “声明的转角”的地方）。转得多的时候参照和这一张重叠得少，互相关掉下去，这个数不可靠。
    #    链式：每张对着上一张上屏的帧量，再从参照一路累加。相邻两张重叠得多，转 60 度也靠得住；误差会一路累加，
    #          所以在转 20 度的几遍上拿它和直接的对过再信。
    rows = []
    prev = None
    for b in beats:
        if b["upload"] != "1" or declared_of(b) is None:
            continue
        img, keep = native(b["n"])
        declared = declared_of(b) - ref_declared
        a, c = best_angle(ref_img, ref_keep, img, keep, axis, centre=declared, span=25.0)
        if prev is None:
            chained, pair_ncc = 0.0, 1.0
        else:
            step, pair_ncc = best_angle(prev[0], prev[1], img, keep, axis, centre=declared - prev[2], span=20.0)
            chained = prev[3] + step
        prev = (img, keep, declared, chained)
        rows.append({"beat": b["n"], "chunk": int(b["chunk"]), "idx": int(b["idx"]),
                     "declared_deg": declared, "measured_deg": a, "ncc": c, "chained_deg": chained, "pair_ncc": pair_ncc,
                     "streak_share": 1.0 - float(keep.mean()), "clamped": "1" if b["frame"]["warp_clamped"] == "1" else "0"})
    # 4. 自洽：同一张神经帧、重投影的角度不同的相邻两拍，各自转回去应该对得上。转回去的方向弄反了，
    #    这里会差出两倍的转角差（第一版俯仰的符号反了，就是从这里看出来的）
    checks = []
    for b, nxt in zip(beats, beats[1:]):
        if nxt["upload"] != "0" or abs(warp_of(nxt["n"]) - warp_of(b["n"])) < 0.5 \
                or nxt["frame"]["frame_id"] != b["frame"]["frame_id"]:
            continue
        p, q = native(b["n"]), native(nxt["n"])
        checks.append(best_angle(p[0], p[1], q[0], q[1], axis, centre=0.0, span=10.0)[0])
    out["selfcheck_n"] = len(checks)
    if checks:
        out["selfcheck_mean_deg"] = float(np.mean(checks))
        out["selfcheck_max_abs_deg"] = float(np.max(np.abs(checks)))
    out["frames"] = rows
    zero = [r["measured_deg"] for r in rows if abs(r["declared_deg"]) < 0.5 and r["beat"] != ref["n"]]
    out["floor_n"] = len(zero)
    if zero:
        out["floor_mean_deg"] = float(np.mean(zero))
        out["floor_max_abs_deg"] = float(np.max(np.abs(zero)))
    turned = [(r["declared_deg"], r["measured_deg"]) for r in rows if abs(r["declared_deg"]) >= 5.0]
    out["turned_n"] = len(turned)
    if turned:
        d, m = np.array([t[0] for t in turned]), np.array([t[1] for t in turned])
        out["turned_declared_median_deg"] = float(np.median(d))
        out["turned_measured_median_deg"] = float(np.median(m))
        out["turned_measured_min_deg"], out["turned_measured_max_deg"] = float(m.min()), float(m.max())
        m2 = np.array([r["chained_deg"] for r in rows if abs(r["declared_deg"]) >= 5.0])
        out["turned_chained_median_deg"] = float(np.median(m2))
        out["turned_chained_min_deg"], out["turned_chained_max_deg"] = float(m2.min()), float(m2.max())
        out["turned_ncc_min"] = float(min(r["ncc"] for r in rows if abs(r["declared_deg"]) >= 5.0))
    at = [r for r in rows if r["beat"] == caught]
    if at:
        out["total_chained_deg"] = at[0]["chained_deg"]
        out["total_chained_pair_ncc"] = at[0]["pair_ncc"]
    return out


def show(out: dict) -> None:
    print("轴：%s；接上那一拍是第 %d 拍（转向第 %d 拍开始，第 %d 拍峰值）" % (out["axis"], out["catchup"], out["rise"], out["peak"]))
    print("自洽：同一张神经帧、重投影角度不同的相邻两拍 %d 对，各自转回去以后对得上的转角平均 %+.2f 度，离 0 最远 %.2f 度"
          % (out["selfcheck_n"], out["selfcheck_mean_deg"], out["selfcheck_max_abs_deg"]))
    if "continuity_deg" in out:
        print("1. 接上那一拍连不连：上屏的图（接上前一拍）到上屏的图（接上那一拍），对得最好的转角 %.2f 度（互相关 %.3f）；"
              "不转直接比是 %.3f。接上前一拍的差角是 %.2f 度：模型没理位姿的话这里是 −%.2f 度"
              % (out["continuity_deg"], out["continuity_ncc"], out["continuity_ncc_unrotated"],
                 out["delta_before_deg"], out["delta_before_deg"]))
        print("   接上前一拍的画面里，重投影出画的条纹占 %.0f%%；比的时候两张图都有效的像素占 %.0f%%"
              % (100.0 * out["streak_share_before"], 100.0 * out["continuity_valid_share"]))
    if "total_deg" in out:
        print("2. 一共转了多少：参照（第 %d 拍）到接上那一拍，量出来 %.2f 度，声明的是 %.2f 度（互相关 %.3f）"
              % (out["reference_beat"], out["total_deg"], out["total_declared_deg"], out["total_ncc"]))
    if out["floor_n"]:
        print("3. 底噪：声明朝向和参照相同的 %d 张，量出来平均 %+.2f 度，离 0 最远 %.2f 度"
              % (out["floor_n"], out["floor_mean_deg"], out["floor_max_abs_deg"]))
    if out["turned_n"]:
        print("   转过以后：声明 %.2f 度的 %d 张，量出来中位数 %.2f 度（最小 %.2f，最大 %.2f）"
              % (out["turned_declared_median_deg"], out["turned_n"], out["turned_measured_median_deg"],
                 out["turned_measured_min_deg"], out["turned_measured_max_deg"]))
        print("   链式：接上那一拍量出来 %+.2f 度；转过以后中位数 %+.2f 度（%+.2f 到 %+.2f）；直接量法的互相关最低 %.3f"
              % (out.get("total_chained_deg", float("nan")), out["turned_chained_median_deg"],
                 out["turned_chained_min_deg"], out["turned_chained_max_deg"], out["turned_ncc_min"]))


def selftest() -> int:
    """拿合成的画面试：转已知的角再量回来；两张同一朝向、纹理不同的画面量出来是 0；带着重投影的条纹也量得对。"""
    rng = np.random.default_rng(3)
    w, h = 832, 464
    # 一张有结构的图：渐变的天、几座“烽火台”、一道坡；外面再铺一层噪声当纹理
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.zeros((h, w, 3), np.float32)
    base[..., 2] = 255 - yy / h * 100
    base[..., 1] = np.clip((yy - 200 - 0.35 * xx) * 2, 0, 200)
    for cx, cyw, cw, ch in ((300, 150, 40, 60), (620, 230, 70, 90), (450, 90, 30, 40)):
        base[int(cyw - ch):int(cyw), int(cx - cw / 2):int(cx + cw / 2)] = (180, 180, 180)

    def picture() -> np.ndarray:
        texture = gaussian_filter(rng.normal(0, 40, (h, w, 3)).astype(np.float32), (1.2, 1.2, 0))
        return luminance(np.clip(base + texture, 0, 255).astype(np.uint8))

    ref = picture()
    failures = 0

    def expect(label, ok, detail=""):
        nonlocal failures
        print("%s %s%s" % ("[PASS]" if ok else "[FAIL]", label, "：" + detail if detail else ""))
        failures += not ok

    for true in (0.0, 4.72, 9.13, 20.0, -6.0):
        a, c = best_angle(ref, full_like(ref), rotate(picture(), yaw=true)[0], full_like(ref), "yaw", centre=0.0, span=50.0)
        expect("偏航 %.2f 度量回来" % true, abs(a - true) < 0.3, "量出 %.2f 度，互相关 %.3f" % (a, c))
    for true in (0.0, 4.72, 15.0):
        a, c = best_angle(ref, full_like(ref), rotate(picture(), pitch=true)[0], full_like(ref), "pitch", centre=0.0, span=50.0)
        expect("俯仰 %.2f 度量回来" % true, abs(a - true) < 0.3, "量出 %.2f 度，互相关 %.3f" % (a, c))
    # 符号的约定照渲染器文档里的自检：向右转 θ，画面中心的来源是 u = cx + fx·tan θ；向下看 p，是 v = cy + fy·tan p
    marks = np.zeros((h, w), np.float32)
    marks[:, int(CX + FX * math.tan(math.radians(9.0)))] = 1.0            # 中心偏右的一条竖线
    marks[int(CY + FY * math.tan(math.radians(9.0))), :] = 1.0            # 中心偏下的一条横线
    right = rotate(marks, yaw=9.0)[0]
    down = rotate(marks, pitch=9.0)[0]
    expect("向右转 9 度：画面中心取到偏右 9 度的那条竖线（画面往左挪）", right[int(CY), int(CX)] > 0.5, "%.2f" % right[int(CY), int(CX)])
    expect("向下看 9 度：画面中心取到偏下 9 度的那条横线（画面往上挪）", down[int(CY), int(CX)] > 0.5, "%.2f" % down[int(CY), int(CX)])
    expect("向右转的方向不是反的：中心偏左 9 度的地方才是空的", right[int(CY), int(CX)] > right[int(CY), int(CX - FX * math.tan(math.radians(9.0)))])
    expect("向下看的方向不是反的：中心偏上 9 度的地方才是空的", down[int(CY), int(CX)] > down[int(CY - FY * math.tan(math.radians(9.0))), int(CX)])
    fresh = picture()
    back, back_keep = rotate(rotate(fresh, pitch=15.0)[0], pitch=-15.0)
    # 向下看 15 度，源画面顶上 124 个像素没进画面；只比转回来还有效的中间那一块
    both = back_keep[150:400, 40:792]
    err = np.abs(back[150:400, 40:792] - fresh[150:400, 40:792])[both]
    expect("转回去：向下看 15 度的那张，用 −15 度转回来等于原来的", bool(err.mean() < 0.5 and np.percentile(err, 99) < 2.0),
           "比了 %d 个像素，平均差 %.2f，99%% 分位 %.2f" % (len(err), err.mean(), np.percentile(err, 99)))
    # 真模型上拍到的情形：相机转过去 1.5 到 2.3 秒以后新帧才到，这一拍新帧照样被重投影，转出画面的那一条是条纹
    for axis, true in (("yaw", 20.0), ("pitch", 15.0)):
        clean = rotate(picture(), **{axis: 0.0})[0]
        raw, inside = rotate(clean, **{axis: true})
        streaked = raw.copy()
        streaked[~inside] = rng.normal(120, 60, raw.shape).astype(np.float32)[~inside]
        native_img, native_keep = rotate(streaked, **{axis: -true})
        expect("%s：转回去以后，无效的像素和当初出画的一样多" % axis,
               abs((1.0 - native_keep.mean()) - (1.0 - inside.mean())) < 0.02,
               "条纹占 %.0f%%" % (100.0 * (1.0 - native_keep.mean())))
        back, back_keep = rotate(native_img, keep=native_keep, **{axis: true})
        # 来回双线性重采样两次，合成图里“烽火台”的直边上有几个像素对不齐：看平均差和 99% 分位，不看最大值
        both = back_keep & inside
        err = np.abs(back[both] - raw[both])
        expect("%s：有效位的像素转回去等于渲染器当初上屏的" % axis,
               bool(err.mean() < 0.5 and np.percentile(err, 99) < 2.0),
               "比了 %d 个像素，平均差 %.2f，99%% 分位 %.2f" % (int(both.sum()), err.mean(), np.percentile(err, 99)))
        a, c = best_angle(ref, full_like(ref), native_img, native_keep, axis, centre=0.0, span=50.0)
        expect("%s 带着条纹：对着参照量出来是 0 度上下" % axis, abs(a) < 0.3, "量出 %.2f 度，互相关 %.3f" % (a, c))
        a, c = best_angle(streaked, inside, rotate(picture(), **{axis: true})[0], full_like(ref), axis, centre=0.0, span=20.0)
        expect("%s 带着条纹：上屏的两张同朝向的图量出来是 0 度上下" % axis, abs(a) < 0.3, "量出 %.2f 度，互相关 %.3f" % (a, c))
    print("%s pose_gain 自检" % ("[PASS]" if failures == 0 else "[FAIL]"))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="模型有没有按给它的位姿转：拿留图量转角")
    parser.add_argument("metrics", nargs="?", help="渲染器的 --metrics-dir")
    parser.add_argument("--dump", help="--dump-beats 的目录")
    parser.add_argument("--axis", default="yaw", choices=("yaw", "pitch"))
    parser.add_argument("--out", help="结果写成 JSON；默认是 <指标目录>/pose_gain_<轴>.json")
    parser.add_argument("--csv", help="每一张换了神经帧的拍写成 CSV；默认是 <指标目录>/pose_gain_<轴>.csv")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.metrics or not args.dump:
        parser.error("要给指标目录和 --dump")
    out = analyze(args.metrics, args.dump, args.axis)
    show(out)
    rows = out.pop("frames")
    path = args.out or os.path.join(args.metrics, f"pose_gain_{args.axis}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(args.csv or os.path.join(args.metrics, f"pose_gain_{args.axis}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("结果写进了 %s，逐帧的表在它旁边" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
