#!/usr/bin/env python3
"""按秒看缓冲深度和欠载重复的拍数：节拍器在起步、重开以后把缓冲停在多深，什么时候欠载。

用法：python3 pacer_depth.py <client_frames.csv>
输出：每一秒“最小深度/最大深度/重复的拍数”，和欠载重复的段（从第一拍起几秒、几拍）。
逐帧的 CSV 不进 git；要重量就对着假桥接跑一遍渲染器，带 --metrics-dir，再把那个目录里的 client_frames.csv 给它。
"""
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1], newline="")))
t0 = int(rows[0]["t_submit_ns"])
per = {}
for r in rows:
    k = int((int(r["t_submit_ns"]) - t0) / 1e9)
    d = per.setdefault(k, [99, 0, 0])
    depth = int(r["buffer_depth_dequeue"])
    d[0] = min(d[0], depth)
    d[1] = max(d[1], depth)
    d[2] += int(r["repeated"] == "1")
print("秒:缓冲最小/最大/重复拍")
print(" ".join(f"{k}:{v[0]}/{v[1]}/{v[2]}" for k, v in sorted(per.items())))
groups = []
for r in rows:
    if r["repeated"] != "1":
        continue
    t = (int(r["t_submit_ns"]) - t0) / 1e9
    if groups and t - groups[-1][1] < 0.5:
        groups[-1][1] = t
        groups[-1][2] += 1
    else:
        groups.append([t, t, 1])
print("欠载重复的段（起秒 止秒 拍数）：" + "、".join(f"{a:.2f} {b:.2f} {c}" for a, b, c in groups))
print("深度不到 10 的连续的秒（逗号隔开的是分开的几段）：" + "、".join(str(k) for k, v in sorted(per.items()) if v[1] < 10))
# 帧怎么到的：每个 chunk 的四组（每组 4 帧）到达的时刻，相对这个 chunk 第一组到达，毫秒；只看 16 帧的整 chunk
first = {}
for r in rows:
    key = (int(r["chunk"]), int(r["idx"]) // 4)
    first.setdefault(key, int(r["t_recv_ns"]) - t0)
print("帧组到达（毫秒，相对本 chunk 第一组到达）：chunk:四组 下一个chunk")
for c in sorted({c for c, _ in first}):
    if all((c, g) in first for g in range(4)) and (c + 1, 0) in first:
        offs = [round((first[(c, g)] - first[(c, 0)]) / 1e6, 1) for g in range(4)]
        print(f"{c}:" + "/".join(f"{o:.1f}" for o in offs) + f" {(first[(c + 1, 0)] - first[(c, 0)]) / 1e6:.1f}")
