#!/usr/bin/env python3
"""每个隐帧的 4 张视频帧，朝向是不是同一个（G3，2026-12-13）。

  python3 group_transition.py <指标目录>... --out 表.md

引擎一个 chunk 是 4 个隐帧，每个隐帧解出 4 张视频帧。客户端拿到的是每个隐帧一个位姿（ACK 回显的），渲染器把这 4 张
都当成在同一个朝向上。这里拿 pose_gain.py 量出来的逐帧转角看：某个隐帧相对上一个隐帧转了 Δ 度，它的 4 张视频帧各自
走到了 Δ 的几分之几。

    第 j 张的进度 = (量出来的转角 − 上一个隐帧声明的转角) / (这个隐帧声明的转角 − 上一个隐帧声明的转角)

4 张都在 100% 上下，说明 4 张是同一个朝向；第 0 张在 0% 附近、第 3 张在 100% 附近，说明这 4 张是从上一个隐帧的朝向
过渡到这一个的，渲染器把第 0 张当成本隐帧的朝向就差了差不多整个 Δ。位姿没有变的隐帧（Δ 是 0）不算进度，只看它的
4 张量出来是不是都不动。

要每个目录里先跑过 pose_gain.py（同轴）。转得少于 1 度的隐帧不进表。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics


def load(metrics_dir: str) -> tuple[str, dict, dict]:
    """（轴，每个隐帧声明的转角，每张上屏的视频帧量出来的转角）。

    声明的转角从 client_frames.csv 来（重复上屏的拍也带着那一帧的位姿，所以没留图的隐帧也有），量出来的从
    pose_gain.py 的逐帧表来（链式的 chained_deg）。转角都减去参照那一帧声明的，和 pose_gain.py 的表一致。只留没被钳制的拍。
    """
    axis = None
    for candidate in ("yaw", "pitch"):
        if os.path.exists(os.path.join(metrics_dir, f"pose_gain_{candidate}.json")):
            axis = candidate
    if axis is None:
        raise SystemExit(f"{metrics_dir} 里没有 pose_gain_*.json，先跑 pose_gain.py")
    with open(os.path.join(metrics_dir, f"pose_gain_{axis}.json"), encoding="utf-8") as f:
        reference = json.load(f)["reference_declared_deg"]
    declared = {}
    with open(os.path.join(metrics_dir, "client_frames.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r[f"frame_{axis}_deg"]:
                declared[(int(r["chunk"]), int(r["idx"]) // 4)] = float(r[f"frame_{axis}_deg"]) - reference
    measured = {}
    with open(os.path.join(metrics_dir, f"pose_gain_{axis}.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["clamped"] in ("0", "False"):
                # 有链式的量法（chained_deg）就用它：转得多的时候对着参照量的数不可靠
                key = "chained_deg" if r.get("chained_deg") else "measured_deg"
                measured[(int(r["chunk"]), int(r["idx"]) // 4, int(r["idx"]) % 4)] = float(r[key])
    return axis, declared, measured


def main() -> int:
    parser = argparse.ArgumentParser(description="每个隐帧的 4 张视频帧，朝向是不是同一个")
    parser.add_argument("metrics", nargs="+", help="跑过 pose_gain.py 的指标目录")
    parser.add_argument("--out", help="表写成 Markdown；不给就打印")
    args = parser.parse_args()

    lines = ["| 遍 | 块.隐帧 | 这个隐帧相对上一个隐帧声明的转角 | 第 0 张 | 第 1 张 | 第 2 张 | 第 3 张 | 上屏的几张量出来的转角（度） |",
             "|---|---|---|---|---|---|---|---|"]
    progress = [[], [], [], []]
    still = []
    counted = 0
    for metrics_dir in args.metrics:
        axis, declared, measured = load(metrics_dir)
        name = os.path.basename(metrics_dir.rstrip("/")).replace("turn_", "")
        keys = sorted(declared)
        for n, (chunk, latent) in enumerate(keys):
            if not any((chunk, latent, j) in measured for j in range(4)):
                continue                                   # 这一组一张都没上屏
            if n == 0:
                continue
            # 上一个隐帧；它没上屏时退到再往前最近的一个上屏过的隐帧（转向是单调的，声明的转角只多不少）
            prev = declared[keys[n - 1]]
            delta = declared[(chunk, latent)] - prev
            values = [measured.get((chunk, latent, j)) for j in range(4)]
            if abs(delta) < 1.0:
                shown = [v for v in values if v is not None]
                if abs(declared[(chunk, latent)]) >= 5.0:  # 转过以后位姿不再变的隐帧：4 张应该都不动
                    still.append(max(shown) - min(shown))
                continue
            if len([v for v in values if v is not None]) < 2:
                continue                                 # 只上屏了一张的组看不出组内的过渡
            counted += 1
            cells = []
            for j in range(4):
                if values[j] is None:
                    cells.append("没上屏")
                    continue
                share = (values[j] - prev) / delta
                progress[j].append(share)
                cells.append("%4.0f%%" % (100.0 * share))
            lines.append("| %s | %d.%d | %+.2f 度 | %s | %s |"
                         % (name, chunk, latent, delta, " | ".join(cells),
                            "、".join("—" if v is None else "%.2f" % v for v in values)))
    parts = []
    for j, p in enumerate(progress):
        if p:
            parts.append("第 %d 张中位数 %.0f%%（上屏 %d 张，离 100%% 超过 20 个百分点的 %d 张）"
                         % (j, 100.0 * statistics.median(p), len(p), sum(abs(x - 1.0) > 0.2 for x in p)))
    summary = ["", "相对上一个隐帧转了 1 度以上、上屏不止一张的隐帧 %d 个（各遍合计）。进度：%s。" % (counted, "；".join(parts))]
    if still:
        summary.append("转过以后位姿不再变的隐帧 %d 个，上屏的几张里最大最小差最大 %.2f 度（中位数 %.2f 度）。"
                       % (len(still), max(still), statistics.median(still)))
    text = "\n".join(lines + summary) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print("表写进了", args.out)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
