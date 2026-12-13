#!/usr/bin/env python3
"""核对 2026-12-14_C2_C13_C14_gameplay/RESULTS.md 的全部实测数字与截图。最后一行应是 MISSING: 0。"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = (
    "warp_clamp_10deg.jpg",
    "warp_fade_10deg.jpg",
    "scope_2x.jpg",
    "gameplay_fix_pulse.jpg",
    "gameplay_low_time.jpg",
    "gameplay_lost.jpg",
    "gameplay_won.jpg",
)

missing = []


def need(what, ok):
    if not ok:
        missing.append(what)


def main():
    text = open(os.path.join(HERE, "RESULTS.md"), encoding="utf-8").read()
    state = open(os.path.join(HERE, "machine_state.txt"), encoding="utf-8").read()
    need("machine_state 含电量与负载", "%;" in state and "load averages" in state)

    for run_name, want_phase in (("win_run", "2"), ("lost_run", "3")):
        rdir = os.path.join(HERE, run_name)
        with open(os.path.join(rdir, "client_session.csv"), newline="") as f:
            s = list(csv.DictReader(f))[0]
        with open(os.path.join(rdir, "client_frames.csv"), newline="") as f:
            fr = list(csv.DictReader(f))
        with open(os.path.join(rdir, "game_session.csv"), newline="") as f:
            gr = list(csv.DictReader(f))
        max_y = max(abs(float(r["cam_y"])) for r in fr if r["cam_y"] != "")
        need(f"{run_name} 构建号在正文", f"`{s['client_build']}`" in text)
        need(f"{run_name} 帧率在正文", s["fps_mean"] in text)
        need(f"{run_name} 欠载=0", int(s["underruns"]) == 0)
        need(f"{run_name} 结局 phase={want_phase}", gr[-1]["phase"] == want_phase)
        need(f"{run_name} 用时在正文", f"{float(gr[-1]['elapsed_s']):.3f} 秒" in text)
        need(f"{run_name} 步距在正文", f"{float(gr[-1]['distance_walked']):.2f} u" in text)
        need(f"{run_name} 缓冲深度在正文", s["buffer_depth_mean"] in text)
        need(f"{run_name} 丢帧在正文", f"| {s['dropped_frames_client']} |" in text)
        need(f"{run_name} cam_y 恒为 0", max_y < 1e-9)

    for name in IMAGES:
        p = os.path.join(HERE, "images", name)
        need(f"images/{name} 存在且是 JPEG", os.path.exists(p) and open(p, "rb").read(3) == b"\xff\xd8\xff")
        need(f"RESULTS.md 提及 {name}", name in text)

    for m in missing:
        print("MISSING:", m)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
