#!/usr/bin/env python3
"""C19 的表：三遍 30 秒的曲线、悬停那一段相邻神经帧的差、解算的时间、带不带交替的节拍。

    python3 analyze.py <目录>

目录是 run_c19.sh 的输出（runs/、ab/、shots/）。只用标准库；打出来的是给 RESULTS.md 抄的几段。
每个神经帧取它上屏的头一拍（frame_id 变了的那一拍），脚本的时间从第一个神经帧上屏那一拍起算（FlightScript 也是）；
连上以后 0.6 秒上下 FIRST 到了、飞行重新开始，只取那以后的拍。
"""
from __future__ import annotations

import csv
import math
import os
import re
import sys

HOVER = (0.2, 1.9)        # 脚本的头两秒是悬停；头 0.2 秒不要（解算还没跟上）
TURN = (11.0, 20.0)       # 左转半圈
LIGHT = ("light_env_lum", "light_env1_lum", "light_sun_x", "light_sun_y", "light_sun_z", "light_sun_lum", "light_conc", "light_ms")


def percentile(values, p):
    ordered = sorted(values)
    rank = min(len(ordered) - 1, max(0, math.ceil(p / 100.0 * len(ordered)) - 1))
    return ordered[rank]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(row, name):
    return float(row[name]) if row.get(name) else float("nan")


def neural_frames(rows):
    """每个神经帧上屏的头一拍，取最后一次飞行重新开始以后的。"""
    last_reset = -1
    for i in range(1, len(rows)):
        if rows[i]["flight_t"] and rows[i - 1]["flight_t"] and float(rows[i]["flight_t"]) < float(rows[i - 1]["flight_t"]):
            last_reset = i
    out, seen = [], None
    for r in rows[max(last_reset, 0):]:
        if not r["t_submit_ns"] or not r["frame_id"] or r["frame_id"] == seen or not r["light_env_lum"]:
            continue
        seen = r["frame_id"]
        out.append(r)
    return out


def script_time(rows):
    t0 = float(rows[0]["flight_t"])
    return [float(r["flight_t"]) - t0 for r in rows]


def angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))))


def stability(frames, times, span):
    """这一段里相邻神经帧之间 env0 的亮度变的比例（最大、p95），方向光一秒内最多转多少度（只算有方向光的拍）。
    方向是给定的，后一个数应当是 0：12 月 15 日试跑时方向取亮斑的质心，悬停那一段一秒内转了 86 度，才改掉的。"""
    idx = [i for i, t in enumerate(times) if span[0] <= t <= span[1]]
    changes = [abs(num(frames[b], "light_env_lum") - num(frames[a], "light_env_lum"))
               / max(num(frames[a], "light_env_lum"), num(frames[b], "light_env_lum"), 1e-12)
               for a, b in zip(idx, idx[1:])]
    turn = 0.0
    for a in idx:
        if num(frames[a], "light_sun_lum") <= 0.0:
            continue
        for b in idx:
            if a < b and times[b] - times[a] <= 1.0 and num(frames[b], "light_sun_lum") > 0.0:
                turn = max(turn, angle([num(frames[a], k) for k in ("light_sun_x", "light_sun_y", "light_sun_z")],
                                       [num(frames[b], k) for k in ("light_sun_x", "light_sun_y", "light_sun_z")]))
    return (len(idx), max(changes) if changes else float("nan"), percentile(changes, 95) if changes else float("nan"), turn)


def bins(frames, times, width=0.5):
    out = []
    i = 0
    while i < len(frames):
        j = i
        while j < len(frames) and times[j] < times[i] + width:
            j += 1
        group = frames[i:j]
        mean = lambda k: sum(num(r, k) for r in group) / len(group)
        x, y, z = mean("light_sun_x"), mean("light_sun_y"), mean("light_sun_z")
        n = math.sqrt(x * x + y * y + z * z)
        out.append({
            "t": (times[i] + times[j - 1]) / 2, "n": j - i,
            "env": mean("light_env_lum"), "env1": mean("light_env1_lum"), "sun": mean("light_sun_lum"), "conc": mean("light_conc"),
            "yaw": float("nan") if n < 1e-9 else math.degrees(math.atan2(x, z)),
            "pitch": float("nan") if n < 1e-9 else -math.degrees(math.asin(max(-1.0, min(1.0, y / n)))),
            "cam_yaw": mean("cam_yaw_deg"),
        })
        i = j
    return out


def solved(out_dir, rel):
    with open(os.path.join(out_dir, rel, "stdout.txt"), encoding="utf-8") as f:
        m = re.search(r"工作线程解算 (\d+) 张，排队里顶掉 (\d+) 张", f.read())
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def pacing(session):
    return (f"{float(session['fps_mean']):.2f}", f"{session['frame_ms_p50']} / {session['frame_ms_p95']}", session["underruns"],
            session["gpu_upload_ms_p50"], session["gpu_warp_ms_p50"], session["gpu_scene_ms_p50"], session["gpu_composite_ms_p50"],
            session["gpu_frame_ms_p50"])


def main():
    out_dir = sys.argv[1]
    print("## 解算的光随时间（runs/image_30s，30 秒，按 0.5 秒）\n")
    rows = [r for r in read(os.path.join(out_dir, "runs", "image_30s", "client_frames.csv")) if r["t_submit_ns"]]
    frames = neural_frames(rows)
    times = script_time(frames)
    table = bins(frames, times)
    print("| t 秒 | 环境光 | 一阶项 | 方向光 | 集中度 | 方向光 方位/俯仰 度 | 相机偏航 度 |")
    print("|---|---|---|---|---|---|---|")
    for b in table:
        direction = "—" if math.isnan(b["yaw"]) else f"{b['yaw']:.1f} / {b['pitch']:.1f}"
        print(f"| {b['t']:.2f} | {b['env']:.3f} | {b['env1']:.3f} | {b['sun']:.3f} | {b['conc']:.2f} | {direction} | {b['cam_yaw']:.1f} |")
    with open(os.path.join(out_dir, "curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("t_s", "frames", "env_lum", "env1_lum", "sun_lum", "conc", "sun_yaw_deg", "sun_pitch_deg", "cam_yaw_deg"))
        for b in table:
            w.writerow((f"{b['t']:.3f}", b["n"], f"{b['env']:.5f}", f"{b['env1']:.5f}", f"{b['sun']:.5f}", f"{b['conc']:.4f}",
                        "" if math.isnan(b["yaw"]) else f"{b['yaw']:.2f}", "" if math.isnan(b["pitch"]) else f"{b['pitch']:.2f}",
                        f"{b['cam_yaw']:.2f}"))
    envs = [num(r, "light_env_lum") for r in frames]
    print(f"\n神经帧 {len(frames)} 个。环境光的亮度 {min(envs):.3f} 到 {max(envs):.3f}，一阶项 "
          f"{min(num(r, 'light_env1_lum') for r in frames):.3f} 到 {max(num(r, 'light_env1_lum') for r in frames):.3f}。")
    for name, span in (("悬停", HOVER), ("转半圈", TURN)):
        n, worst, p95, turn = stability(frames, times, span)
        print(f"{name}（{span[0]} 到 {span[1]} 秒，{n} 个神经帧）：相邻两帧环境光的亮度变的最大 {worst * 100:.2f}%、p95 {p95 * 100:.2f}%；"
              f"方向光一秒内最多转 {turn:.3f} 度。")
    spots = sum(1 for r in frames if num(r, "light_conc") >= 0.35)
    print(f"画面里有集中的亮斑的神经帧 {spots} 个（集中度到 0.35），其余 {len(frames) - spots} 个没有；方向光的方向是给定的，"
          f"亮斑只影响它的强度和颜色。")

    print("\n## 解算的时间（工作线程上，毫秒）\n")
    print("| 运行 | 流 | 停留的拍 | 中位数 | p95 | 最大 |")
    print("|---|---|---|---|---|---|")
    for rel, stream in (("runs/image_30s", "832x464（湖的回放）"), ("runs/big_stream_14s", "1664x928（测试卡）")):
        allrows = [r for r in read(os.path.join(out_dir, rel, "client_frames.csv")) if r["t_submit_ns"] and r["light_ms"]]
        # 和会话的汇总一样只算预热（头 2 秒）以后的拍
        t0 = float(next(r for r in allrows)["t_submit_ns"])
        ms = [float(r["light_ms"]) for r in allrows if float(r["t_submit_ns"]) - t0 >= 2e9]
        print(f"| {rel.split('/')[-1]} | {stream} | {len(ms)} | {percentile(ms, 50):.3f} | {percentile(ms, 95):.3f} | {max(ms):.3f} |")

    print("\n## 30 秒的三遍\n")
    print("| 运行 | 构建 | 光照 | 帧率 | 间隔 p50 / p95 毫秒 | 欠载 | 拍 | 解算 / 顶掉 张 |")
    print("|---|---|---|---|---|---|---|---|")
    for name in ("image_30s", "fixed_30s", "sun_30s"):
        s = read(os.path.join(out_dir, "runs", name, "client_session.csv"))[0]
        solved_n, dropped = solved(out_dir, f"runs/{name}")
        print(f"| {name} | {s['client_build']} | {s['light_source']} | {float(s['fps_mean']):.2f} | {s['frame_ms_p50']} / {s['frame_ms_p95']} | "
              f"{s['underruns']} | {s['presented_frames']} | {'—' if s['light_source'] == 'fixed' else f'{solved_n} / {dropped}'} |")

    print("\n## 节拍：开着解算和 --no-image-light 交替各三遍（14 秒，832x464）\n")
    print("| 运行 | 构建 | 帧率 | 间隔 p50 / p95 毫秒 | 欠载 | 上传 | 重投影 | 景 | 合 | 整拍 GPU p50 毫秒 | 解算 p50 毫秒 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for i in (1, 2, 3):
        for kind in ("image", "fixed"):
            s = read(os.path.join(out_dir, "ab", f"{kind}_{i}", "client_session.csv"))[0]
            cells = pacing(s)
            print(f"| {kind}_{i} | {s['client_build']} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | {cells[5]} | {cells[6]} | {cells[7]} | "
                  f"{s['light_ms_p50'] or '—'} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
