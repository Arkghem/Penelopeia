#!/usr/bin/env python3
"""B3b（起步的缓冲）每遍的读数：起步顺不顺、上屏的第一帧属于哪一块、剩帧丢了多少、代价是多少。

读 run_b3b.sh 的产物：runs/<名字>/client/ 里的 client_frames.csv、client_acks.csv、client_session.csv 和
renderer.log，bridge/ 里的 bridge_chunks.jsonl。写 summary.md 到 stdout（重定向进文件）。只用标准库。"""
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ACK_FIRST = 1 << 1


def read(path, *parts):
    with open(os.path.join(path, *parts), encoding="utf-8", errors="replace") as f:
        return f.read()


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def one(name, root):
    d = os.path.join(root, "runs", name)
    out = {"name": name}
    frames = rows(os.path.join(d, "client", "client_frames.csv"))
    beats = [r for r in frames if r["t_submit_ns"] and r["frame_id"]]
    out["beats"] = len(beats)
    t0 = int(beats[0]["t_submit_ns"])
    presented, prev = [], None
    for r in beats:
        if prev is None or r["frame_id"] != prev["frame_id"]:
            presented.append(r)
        prev = r
    first = presented[0]
    first_recv = min(int(r["t_recv_ns"]) for r in beats if r["t_recv_ns"])
    out["first_shown"] = (int(first["chunk"]), int(first["idx"]))
    out["first_shown_s"] = (int(first["t_submit_ns"]) - first_recv) / 1e9       # 从收到第一帧到第一帧上屏
    controls = rows(os.path.join(d, "client", "client_controls.csv"))
    connect_ns = int(controls[0]["t_client_ns"]) if controls else None
    out["connect_shown_s"] = (int(first["t_submit_ns"]) - connect_ns) / 1e9 if connect_ns else None   # 从连上到第一帧上屏
    acks = rows(os.path.join(d, "client", "client_acks.csv"))
    firsts = [a for a in acks if a["flags"] and int(a["flags"]) & ACK_FIRST]
    out["first_ack_chunk"] = int(firsts[0]["chunk"]) if firsts else None
    out["first_ack_matches"] = out["first_ack_chunk"] is not None and out["first_shown"][0] == out["first_ack_chunk"]
    log = read(os.path.join(d, "renderer.log"))
    m = re.search(r"播放：上屏 (\d+) 神经帧（[\d.]+ fps），收到 (\d+)，解出 (\d+)，失败 (\d+)；"
                  r"欠载 (\d+)，欠载重复 (\d+)，跳过 (\d+)，缓冲溢出 (\d+)，重开 (\d+)，剩帧 (\d+)", log)
    out["play"] = m.groups() if m else None
    m = re.search(r"渲染：(\d+) 拍，([\d.]+) 秒，平均 ([\d.]+) 帧/秒", log)
    out["loop"] = m.groups() if m else None
    session = rows(os.path.join(d, "client", "client_session.csv"))[0]
    out["session"] = session
    # 剩帧丢在哪：解码线程里丢的没有单独的数，会话里是总数；对照（不丢剩帧）是 0
    # 桥接的 chunk：客户端 RESET 换来的新一轮首块的迟到（anchor 的生成起点对它前面一块的生成起点）
    # 和稳态的生成间隔中位数。anchor = rollout 号增大的第一块
    path = os.path.join(d, "bridge", "bridge_chunks.jsonl")
    chunks = [json.loads(l) for l in read(path).splitlines() if l.strip()] if os.path.exists(path) else []
    gaps = [(b["t_gen_start_ns"] - a["t_gen_start_ns"]) / 1e9 for a, b in zip(chunks, chunks[1:])]
    boundary = [(b["t_gen_start_ns"] - a["t_gen_start_ns"]) / 1e9
                for a, b in zip(chunks, chunks[1:]) if b["rollout"] != a["rollout"]]
    steady = gaps[4:] if len(gaps) > 6 else gaps            # 头几块在预热里，不算稳态
    out["chunks"] = len(chunks)
    out["boundary_gap_s"] = boundary[0] if boundary else None
    out["gap_median_s"] = sorted(steady)[len(steady) // 2] if steady else None
    return out


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    names = sys.argv[2:] or sorted(n for n in os.listdir(os.path.join(root, "runs")))
    lines = ["# B3b（起步的缓冲）每遍的读数，由 analyze.py 生成", ""]
    lines.append("| 运行 | 上屏的第一帧 | 带 FIRST 的块 | 收帧到上屏 (s) | 连上到上屏 (s) | 欠载 | 欠载重复 | 跳过 | 剩帧 | 拍 | 帧/秒 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    facts = {}
    for name in names:
        try:
            f = one(name, root)
        except FileNotFoundError as e:
            lines.append(f"| {name} | （缺原始记录：{e}） | | | | | | | | |")
            continue
        facts[name] = f
        p = f["play"] or ("?",) * 10
        conn = f"{f['connect_shown_s']:.3f}" if f.get("connect_shown_s") is not None else "—"
        lines.append(f"| {name} | {f['first_shown'][0]}:{f['first_shown'][1]}"
                     f"{'（对）' if f['first_ack_matches'] else '（不对！FIRST 是 ' + str(f['first_ack_chunk']) + '）'}"
                     f" | {f['first_ack_chunk']} | {f['first_shown_s']:.3f} | {conn} | {p[4]} | {p[5]} | {p[6]} | {p[9]} |"
                     f" {f['loop'][0] if f['loop'] else '?'} | {f['loop'][2] if f['loop'] else '?'} |")
    lines.append("")
    for name, f in facts.items():
        s = f["session"]
        gap = f"{f['boundary_gap_s']:.3f}" if f['boundary_gap_s'] is not None else "—"
        med = f"{f['gap_median_s']:.3f}" if f['gap_median_s'] is not None else "—"
        lines.append(f"- **{name}**：会话（预热以后）{s['duration_s']} 秒、{s['fps_mean']} 帧/秒、欠载 {s['underruns']}、"
                     f"平均缓冲 {s['buffer_depth_mean']} 帧；stale_frames_dropped {s['stale_frames_dropped']}；"
                     f"桥接 {f['chunks']} 块，重开边界的生成起点相隔 {gap} 秒（稳态采样间隔中位数 {med}）。")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
