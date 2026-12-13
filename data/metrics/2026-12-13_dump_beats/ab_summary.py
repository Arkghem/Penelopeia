#!/usr/bin/env python3
"""run_ab.sh 的输出汇总成表：带不带 --dump-beats，节拍和欠载一样不一样。只用标准库。

用法：python3 ab_summary.py <run_ab.sh 的输出目录>
每一对里两遍的参数一样，只差留不留图。比的是：
  fps_mean、间隔的 p95 和 p99、欠载的次数和重复的拍（client_session.csv，预热以后的 6 秒）；
  留图那一段（第 200 到 420 拍）的间隔：两遍都取这 221 拍，比它的最大值和 p95；留图那一遍另外打它自己汇总里的
  那一句（每张 PNG 多少毫秒、攒着没写的到了上限几次）。逐拍的 client_frames.csv 没有进 git，从
  /tmp/penelopeia_dump_ab/<名字>/client_frames.csv 读，没有就留空。
拍号：第一行有 t_dequeue_ns 的那一拍是第 0 拍（上屏第一个神经帧的那一拍）。
"""
import csv
import os
import sys


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))[0]


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def dump_range(name):
    """第 100 到 139 拍的间隔（毫秒）。"""
    path = f"/tmp/penelopeia_dump_ab/{name}/client_frames.csv"
    if not os.path.isfile(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    first = next((i for i, r in enumerate(rows) if r["t_dequeue_ns"]), None)
    if first is None or first + 421 >= len(rows):
        return None
    ts = [int(rows[i]["t_submit_ns"]) for i in range(first + 199, first + 422)]
    return [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]


def main():
    out = sys.argv[1]
    print("| 帧源 | 第几对 | 不留图：`fps_mean`、p95、p99、欠载、重复 | 留图：`fps_mean`、p95、p99、欠载、重复 | "
          "第 200 到 420 拍的间隔最大、p95（毫秒）：不留图 / 留图 |")
    print("|---|---|---|---|---|")
    totals = {"plain": [], "dump": []}
    for source in ("card", "lake"):
        if not os.path.isfile(os.path.join(out, f"{source}_plain_1.session.csv")):
            continue
        for i in (1, 2, 3, 4):
            cells = []
            ranges = []
            for arm in ("plain", "dump"):
                s = load(os.path.join(out, f"{source}_{arm}_{i}.session.csv"))
                cells.append(f"{float(s['fps_mean']):.2f}、{float(s['frame_ms_p95']):.2f}、{float(s['frame_ms_p99']):.2f}、"
                             f"{s['underruns']}、{s['repeats']}")
                totals[arm].append((float(s["fps_mean"]), int(s["underruns"]), int(s["repeats"])))
                r = dump_range(f"{source}_{arm}_{i}")
                ranges.append(f"{max(r):.2f}、{quantile(r, 0.95):.2f}" if r else "—")
            print(f"| {'测试卡' if source == 'card' else '`g1_lake` 回放'} | {i} | {cells[0]} | {cells[1]} | {ranges[0]} / {ranges[1]} |")
    print()
    for arm, label in (("plain", "不留图"), ("dump", "留图")):
        v = totals[arm]
        if v:
            fps = [x[0] for x in v]
            print(f"{label}：{len(v)} 遍，`fps_mean` {min(fps):.2f} 到 {max(fps):.2f}，欠载一共 {sum(x[1] for x in v)} 次、"
                  f"重复 {sum(x[2] for x in v)} 拍")


if __name__ == "__main__":
    main()
