#!/usr/bin/env python3
"""核对 2026-12-14_manual_wall_1/RESULTS.md 中的全部实测数字。最后一行应是 MISSING: 0。"""
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASTLE = os.path.abspath(os.path.join(HERE, "..", "2026-12-14_manual_castle_1"))

missing = []


def need(what, ok):
    if not ok:
        missing.append(what)


def pct(vals, p):
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, math.ceil(p / 100.0 * len(s)) - 1))
    return s[idx]


def main():
    text = open(os.path.join(HERE, "RESULTS.md"), encoding="utf-8").read()
    with open(os.path.join(HERE, "client_session.csv"), newline="") as f:
        ws = list(csv.DictReader(f))[0]
    with open(os.path.join(CASTLE, "client_session.csv"), newline="") as f:
        cs = list(csv.DictReader(f))[0]
    with open(os.path.join(HERE, "client_frames.csv"), newline="") as f:
        wf = list(csv.DictReader(f))

    deltas = [float(r["pose_delta_deg"]) for r in wf if r["pose_delta_deg"] != ""]
    clamped = sum(1 for r in wf if r["warp_clamped"] == "1")
    ys = [float(r["cam_y"]) for r in wf if r["cam_y"] != ""]
    fpitches = [float(r["frame_pitch_deg"]) for r in wf if r["frame_pitch_deg"] != ""]
    cpitches = [float(r["cam_pitch_deg"]) for r in wf if r["cam_pitch_deg"] != ""]

    best = (0, 0, 0)
    cur = None
    for i, r in enumerate(wf):
        ok = r["pose_delta_deg"] != "" and float(r["pose_delta_deg"]) > 5.0
        if ok and cur is None:
            cur = i
        elif not ok and cur is not None:
            if i - cur > best[0]:
                best = (i - cur, cur, i - 1)
            cur = None
    if cur is not None and len(wf) - cur > best[0]:
        best = (len(wf) - cur, cur, len(wf) - 1)
    run_s = (int(wf[best[2]]["t_submit_ns"]) - int(wf[best[1]]["t_submit_ns"])) / 1e9

    tokens = [
        ("构建号", f"`{ws['client_build']}`"),
        ("wall 时长", f"{ws['duration_s']} 秒"),
        ("wall 帧率", ws["fps_mean"]),
        ("wall 欠载/重复", f"{ws['underruns']} / {ws['repeats']}"),
        ("wall 丢块/丢帧", f"{ws['dropped_chunks_srv']} / {ws['dropped_frames_client']}"),
        ("wall net/rtt", f"{ws['net_ms_p50']} / {ws['rtt_ms_p50']} ms"),
        ("wall gen/buf", f"{ws['gen_ms_p50']} / {ws['buffer_ms_p50']} ms"),
        ("wall 内参", f"`{ws['fx']}, {ws['fy']}`"),
        ("castle 时长", f"{cs['duration_s']} 秒"),
        ("castle 内参", f"`{cs['fx']}, {cs['fy']}`"),
        ("总行数", f"{len(wf):,} 拍"),
        ("已知位姿行数", f"{len(deltas):,} 拍"),
        ("pose_delta p50", f"`{pct(deltas, 50):.2f}°`"),
        ("pose_delta p90", f"`{pct(deltas, 90):.2f}°`"),
        ("pose_delta p99", f"`{pct(deltas, 99):.2f}°`"),
        ("pose_delta max", f"`{max(deltas):.2f}°`"),
        ("钳制比例", f"{100.0 * clamped / len(wf):.1f}% 的拍（{clamped:,} / {len(wf):,}）"),
        ("最长 >5° 段", f"{run_s:.2f} 秒（{best[0]:,} 拍）"),
        ("cam_pitch 范围", f"`[{min(cpitches):.2f}°, +{max(cpitches):.2f}°]`"),
        ("frame_pitch 范围", f"`{min(fpitches):.2f}°` 到 `+{max(fpitches):.2f}°`"),
        ("cam_y 范围", f"`{min(ys):.2f} u` 到 `+{max(ys):.2f} u`"),
        ("cam_y 跨度", f"{max(ys) - min(ys):.2f} u"),
        ("chunk 145 跳变低值", "`8.93941°`"),
        ("chunk 145 跳变高值", "`21.5906°`"),
        ("平均缓冲深度", f"`{ws['buffer_depth_mean']}`"),
    ]
    for label, tok in tokens:
        need(f"{label}: {tok}", tok in text)

    for m in missing:
        print("MISSING:", m)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
