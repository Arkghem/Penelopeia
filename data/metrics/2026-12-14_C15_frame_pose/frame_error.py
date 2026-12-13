#!/usr/bin/env python3
"""按视频帧插值位姿（C15，2026-12-14）：渲染器记在每一张视频帧上的位姿，离画面真实的朝向差多少。

  python3 frame_error.py <指标目录>... [--out 表.md]          每个目录一张表，末尾按开关合计
  python3 frame_error.py <指标目录>... --section turns|jumps|shape|ab|fit
  python3 frame_error.py --selftest

要每个目录里先跑过 2026-12-13_G3 的 pose_gain.py：它拿留图量出每张上屏的视频帧自己的朝向，记在
pose_gain_<轴>.csv 的 chained_deg 里（对着上一张量、再从参照一路累加）。

一张上屏的视频帧，画面真实的朝向是 native，渲染器记在它上面的是 assigned，重投影就按“相机减 assigned”转。
所以上屏的画面和相机差

    e = native − assigned                      （没被钳制时；钳制了再减去没转够的那一截）

记对了是 0。C15 以前一个隐帧的 4 张都记在隐帧自己的位姿上，而画面是从上一个隐帧的朝向一路走到这一个的，
e 就从差不多 −Δ 变到 0（Δ 是这个隐帧相对上一个隐帧声明的转角），每换一组画面往回跳一次；换一组前后两张的差

    j = e(n) − e(n−1)

就是那一跳的大小。这里两种记法在同一张画面上比：
  flat      隐帧自己的位姿（C15 以前，--no-pose-lerp）；
  uniform   第 j 张记在 latent_prev + (j+1)/4 · Δ（C15；引擎离线路径把第 k 个隐帧的位姿取在第 4k 张视频帧上）。
两种都只用隐帧自己的位姿（client_frames.csv 的 latent_*；C15 以前的文件里就是 frame_*），所以对着哪一天的目录
都能算。真模型同一种子也不逐位可重复，开和关是两遍不同的画面，比“记法”的好坏要用离线的这两种在同一张画面上
比；真模型上开着和关着的两遍用来看“渲染器实际记的”和离线的 uniform 对不对得上、钳制以后实际显示差多少。

只看“隐帧在动”的帧：|Δ| 至少 1 度。位姿不变的隐帧，4 张本来就该记成一样。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys

FLAT = (1.0, 1.0, 1.0, 1.0)
UNIFORM = (0.25, 0.5, 0.75, 1.0)
GUESS = (0.0, 0.25, 0.6, 1.0)   # 最先猜的：只看了起步的几组（模型起步慢半拍），放到全部在动的隐帧上比均匀的差
MOVING_DEG = 1.0          # 隐帧相对上一个隐帧转了这么多以上，才算它在动


def slot_of(idx, first):
    """一帧属于它那个 chunk 的第几个隐帧，和渲染器的 slotOfFrame 一样。一轮的第一个 chunk 是 1+4+4+4：
    第 0 帧是锚点（第 0 个隐帧，只解出这一张），之后 4 张一组；其余的 chunk 4 张一组。超范围是 -1。"""
    if first:
        if idx == 0:
            return 0
        return (idx - 1) // 4 + 1 if idx <= 12 else -1
    return idx // 4 if idx < 16 else -1


def frame_of(idx, first):
    """这一帧是它那个隐帧的第几张视频帧（0 到 3）；锚点只解出一张，算第 3 张。超范围是 -1。"""
    slot = slot_of(idx, first)
    if slot < 0:
        return -1
    if first:
        return 3 if idx == 0 else idx - 1 - (slot - 1) * 4
    return idx % 4


def quantile(values, q):
    """最近秩法。values 不空。"""
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(math.ceil(q * len(ordered))) - 1))
    return ordered[k]


def stats(values):
    """绝对值的（个数，均方根，中位数，p90，最大）。"""
    if not values:
        return 0, 0.0, 0.0, 0.0, 0.0
    ordered = sorted(abs(v) for v in values)
    return (len(ordered), math.sqrt(sum(v * v for v in ordered) / len(ordered)), statistics.median(ordered),
            quantile(ordered, 0.9), ordered[-1])


def cell(values):
    n, rms, median, p90, top = stats(values)
    return "n %d，%.2f，%.2f，%.2f，%.2f" % (n, rms, median, p90, top)


def load_run(metrics_dir):
    """一个指标目录 → 每一张上屏的视频帧一行。"""
    axis = "pitch" if os.path.exists(os.path.join(metrics_dir, "pose_gain_pitch.json")) else "yaw"
    if not os.path.exists(os.path.join(metrics_dir, f"pose_gain_{axis}.json")):
        raise SystemExit(f"{metrics_dir} 里没有 pose_gain_*.json，先跑 pose_gain.py")
    with open(os.path.join(metrics_dir, f"pose_gain_{axis}.json"), encoding="utf-8") as f:
        reference = json.load(f)["reference_declared_deg"]
    latent_of = {}                 # 每个隐帧自己的朝向：键是（chunk，这个 chunk 里的第几个隐帧）
    first = {}                     # 每张视频帧第一次上屏的那一拍
    with open(os.path.join(metrics_dir, "client_frames.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if not r[f"frame_{axis}_deg"]:
                continue
            chunk = int(r["chunk"])
            idx = int(r["idx"])
            slot = slot_of(idx, chunk == 0)
            if slot < 0:
                continue
            # C15 起的文件有 latent_*；以前的文件里 frame_* 就是隐帧自己的位姿
            latent_of[(chunk, slot)] = float(r[f"latent_{axis}_deg"] if f"latent_{axis}_deg" in r
                                             else r[f"frame_{axis}_deg"]) - reference
            first.setdefault((chunk, idx), r)
    with open(os.path.join(metrics_dir, f"pose_gain_{axis}.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    frames = []
    for r in rows:
        chunk, idx = int(r["chunk"]), int(r["idx"])
        slot, j = slot_of(idx, chunk == 0), frame_of(idx, chunk == 0)
        row = first.get((chunk, idx))
        if row is None or slot < 0 or (chunk, slot) not in latent_of:
            continue
        assigned = float(row[f"frame_{axis}_deg"]) - reference
        cam = float(row[f"cam_{axis}_deg"]) - reference
        asked = cam - assigned
        applied = math.copysign(float(row["warp_applied_deg"]), asked) if asked != 0.0 else float(row["warp_applied_deg"])
        # 上一个隐帧：同一个 chunk 的前一个，或者上一个 chunk 的最后一个。一轮的第一个 chunk 是 1+4+4+4，
        # 第 1 个隐帧接在锚点（第 0 个）后面。它没上屏过就不知道
        prev_slot = (chunk, slot - 1) if slot >= 1 else ((chunk - 1, 3) if chunk >= 1 else None)
        latent_prev = latent_of.get(prev_slot) if prev_slot else None
        latent = latent_of[(chunk, slot)]
        frames.append({
            "beat": int(r["beat"]), "chunk": chunk, "idx": idx, "slot": slot, "j": j,
            "cam": cam, "assigned": assigned, "latent": latent, "latent_prev": latent_prev,
            "delta": (latent - latent_prev) if latent_prev is not None else None,
            "native": float(r["chained_deg"]), "warp": applied, "clamped": r["clamped"] not in ("0", "False"),
        })
    name = os.path.basename(os.path.normpath(metrics_dir))
    m = re.match(r"^.*_(on|off)\d*$", name)
    return {"name": name, "mode": m.group(1) if m else "g3", "axis": axis, "frames": frames}   # g3：C15 以前的记法


def moving(frame):
    return frame["delta"] is not None and abs(frame["delta"]) >= MOVING_DEG


def assigned_of(frame, profile):
    """按一种记法，这一张该记在哪。隐帧不在动、或者不知道上一个隐帧时，都记在隐帧自己的位姿上。"""
    if not moving(frame):
        return frame["latent"]
    return frame["latent_prev"] + profile[frame["j"]] * frame["delta"]


def error_of(frame, profile):
    """按一种记法，上屏的画面和相机差多少（度）：没被钳制时就是 native − assigned；按渲染器实际记的转、又被钳制
    时，要减去少转的那一截。profile 是 None 表示渲染器实际记的。"""
    assigned = frame["assigned"] if profile is None else assigned_of(frame, profile)
    e = frame["native"] - assigned
    if profile is None and frame["clamped"]:
        e -= (frame["cam"] - assigned) - frame["warp"]
    return e


def consecutive(a, b):
    if a["chunk"] == b["chunk"]:
        return b["idx"] == a["idx"] + 1
    return b["chunk"] == a["chunk"] + 1 and a["idx"] == 15 and b["idx"] == 0


def pairs(frames):
    """换一组前后挨着的两张（中间没跳过帧），其中至少有一张的隐帧在动。"""
    return [(a, b) for a, b in zip(frames, frames[1:])
            if consecutive(a, b) and (moving(a) or moving(b))]


def evaluate(run):
    """一个目录的数。"""
    frames = run["frames"]
    live = [f for f in frames if moving(f)]
    out = {"name": run["name"], "mode": run["mode"], "groups": len({(f["chunk"], f["slot"]) for f in live})}
    for label, profile in (("flat", FLAT), ("uniform", UNIFORM), ("recorded", None)):
        out[label] = [error_of(f, profile) for f in live]
        out.setdefault("jumps", {})[label] = [error_of(b, profile) - error_of(a, profile) for a, b in pairs(frames)]
    out["clamped"] = sum(f["clamped"] for f in live)
    out["clamp_excess"] = [(f["cam"] - f["assigned"]) - f["warp"] for f in live if f["clamped"]]
    shape = [[], [], [], []]
    for f in live:
        shape[f["j"]].append((f["native"] - f["latent_prev"]) / f["delta"])
    out["shape"] = shape
    return out


def shape_cells(shape):
    return ["%d 张，%.0f%%" % (len(s), 100.0 * statistics.median(s)) if s else "—" for s in shape]


SHAPE_HEAD = ["| 遍 | 在动的隐帧里上屏的帧 | 第 0 张 | 第 1 张 | 第 2 张 | 第 3 张 |", "|---|---|---|---|---|---|"]


def section_shape(results):
    """每一张走到 Δ 的几分之几（中位数）：各遍一行，再按开关合计。"""
    lines = list(SHAPE_HEAD)
    for o in results:
        lines.append("| %s | %d | %s |" % (o["name"], sum(len(s) for s in o["shape"]), " | ".join(shape_cells(o["shape"]))))
    for mode, word in (("g3", "关（12 月 13 日 G3）"), ("off", "关"), ("on", "开")):
        pooled = [[], [], [], []]
        for o in results:
            if o["mode"] == mode:
                for j in range(4):
                    pooled[j] += o["shape"][j]
        if any(pooled[j] for j in range(4)):
            lines.append("| 合计（%s） | %d | %s |" % (word, sum(len(p) for p in pooled), " | ".join(shape_cells(pooled))))
    return lines


ERR_HEAD = ["| 遍 | 在动的帧 | flat：n，均方根，中位数，p90，最大 | uniform（离线，不算钳制） | 渲染器实际记的（带钳制） | 钳过的拍 | 钳制少转的：均方根，最大 |",
            "|---|---|---|---|---|---|---|"]


def section_turns(results):
    lines = list(ERR_HEAD)
    for o in results:
        n, rms, _, _, top = stats(o["clamp_excess"])
        lines.append("| %s | %d | %s | %s | %s | %d | %s |" % (
            o["name"], len(o["flat"]), cell(o["flat"]), cell(o["uniform"]), cell(o["recorded"]), o["clamped"],
            "%.2f，%.2f" % (rms, top) if n else "—"))
    return lines


JUMP_HEAD = ["| 遍 | flat 的跳变：n，均方根，中位数，p90，最大 | uniform 的跳变（离线） | 渲染器实际记的跳变 |",
             "|---|---|---|---|"]


def section_jumps(results):
    lines = list(JUMP_HEAD)
    for o in results:
        lines.append("| %s | %s | %s | %s |" % (o["name"], cell(o["jumps"]["flat"]), cell(o["jumps"]["uniform"]),
                                             cell(o["jumps"]["recorded"])))
    return lines


def col(results, name):
    tagged = re.compile(r"^.*_(on|off)\d*$")
    return [o for o in results if tagged.search(o["name"]) and o["mode"] == name]


def section_ab(results):
    """按开关合计。名字里带 _on / _off 的目录才是真模型上的对照；12 月 13 日 G3 的目录不进这张表。"""
    on, off = col(results, "on"), col(results, "off")
    if not on or not off:
        return []
    lines = ["", "真模型上的对照，按开关合计（在动的帧；每一格是 n，均方根，中位数，p90，最大，单位度）：", "",
             "| 量 | 关（%d 遍） | 开（%d 遍） |" % (len(off), len(on)), "|---|---|---|"]
    for label, key in (("误差 同一批画面上按 flat 记（离线，不算钳制）", "flat"),
                       ("误差 同一批画面上按 uniform 记（离线，不算钳制）", "uniform"),
                       ("误差 渲染器实际记的（带钳制）", "recorded")):
        lines.append("| %s | %s | %s |" % (label, cell([x for o in off for x in o[key]]),
                                               cell([x for o in on for x in o[key]])))
    for label, key in (("flat（离线）", "flat"), ("uniform（离线）", "uniform"), ("渲染器实际记的", "recorded")):
        lines.append("| 跳变 %s | %s | %s |" % (label, cell([x for o in off for x in o["jumps"][key]]),
                                               cell([x for o in on for x in o["jumps"][key]])))
    lines.append("| 钳过的拍 | %d | %d |" % (sum(o["clamped"] for o in off), sum(o["clamped"] for o in on)))
    lines.append("| 在动的帧 | %d | %d |" % (sum(len(o["flat"]) for o in off), sum(len(o["flat"]) for o in on)))
    return lines


def solve(matrix, rhs):
    """小型的线性方程组，高斯消元（带主元）。"""
    n = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i]))
        a[i], a[p] = a[p], a[i]
        for r in range(i + 1, n):
            factor = a[r][i] / a[i][i]
            for c in range(i, n + 1):
                a[r][c] -= factor * a[i][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (a[i][n] - sum(a[i][c] * x[c] for c in range(i + 1, n))) / a[i][i]
    return x


def terms(a, b):
    """换一组的一跳在 (w0, w1, w2) 上的系数和常数项：残差 = 常数项 − 系数 · w（w3 固定是 1）。"""
    coeff = [0.0, 0.0, 0.0]
    const = b["native"] - a["native"]
    for f, sign in ((b, 1.0), (a, -1.0)):
        if not moving(f):
            const -= sign * f["latent"]
            continue
        const -= sign * f["latent_prev"]
        if f["j"] < 3:
            coeff[f["j"]] += sign * f["delta"]
        else:
            const -= sign * f["delta"]
    return coeff, const


def fit(runs):
    """在“换一组的跳变的均方根最小”意义下，每张最合适的比例（w3 固定是 1）。"""
    equations = [terms(a, b) for run in runs for a, b in pairs(run["frames"])]
    normal = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for coeff, const in equations:
        for i in range(3):
            rhs[i] += coeff[i] * const
            for k in range(3):
                normal[i][k] += coeff[i] * coeff[k]
    w = solve(normal, rhs)
    residual = lambda p: math.sqrt(sum((const - sum(c * pw for c, pw in zip(coeff, p))) ** 2
                                      for coeff, const in equations) / len(equations))
    return w, len(equations), {"flat": residual(FLAT), "uniform": residual(UNIFORM), "fit": residual(tuple(w) + (1.0,)),
                               "guess": residual(GUESS)}


def section_fit(results, runs):
    w, n, rms = fit(runs)
    lines = ["| 第几张 | 在动的帧 | 走到 Δ 的几分之几（中位数） | 跳变的最小二乘 | uniform 记的 | flat 记的 |", "|---|---|---|---|---|---|"]
    for j in range(4):
        shares = [s for o in results for s in o["shape"][j]]
        lines.append("| %d | %d | %.2f | %.3f | %.2f | 1.00 |" % (
            j, len(shares), statistics.median(shares) if shares else float("nan"),
            w[j] if j < 3 else 1.0, UNIFORM[j]))
    lines += ["", "换一组的跳变 %d 个，残差的均方根：flat %.2f 度，uniform %.2f 度，最小二乘的那个（%.3f，%.3f，%.3f，1）%.2f 度。"
              % (n, rms["flat"], rms["uniform"], w[0], w[1], w[2], rms["fit"])]
    lines.append("最先猜的（0，0.25，0.6，1）%.2f 度。" % rms["guess"])
    return lines


def selftest() -> int:
    """合成的数：画面按已知的形状走，两种记法的误差和跳变量回来要和手算的一样。"""
    delta = 10.0
    shape = (0.1, 0.5, 0.8, 1.0)
    frames = []
    # 三个隐帧：不动、右转 10 度、不动；每个 4 张都上屏，画面按 shape 从上一个隐帧的朝向走到这一个；
    # 渲染器按 flat 的记法重投影、没钳
    poses = [0.0, 0.0, delta, delta]
    for slot in range(1, 4):
        for j in range(4):
            latent, prev = poses[slot], poses[slot - 1]
            native = prev + shape[j] * (latent - prev)
            frames.append({"beat": slot * 4 + j, "chunk": 5, "idx": slot * 4 + j, "slot": slot, "j": j, "cam": 0.0,
                           "assigned": latent, "latent": latent, "latent_prev": prev, "delta": latent - prev,
                           "native": native, "warp": -latent, "clamped": False})
    o = evaluate({"name": "t_off", "mode": "off", "axis": "yaw", "frames": frames})
    want_flat = [-(1.0 - shape[j]) * delta for j in range(4)]          # 只有第 2 个隐帧在动
    want_uniform = [(shape[j] - UNIFORM[j]) * delta for j in range(4)]
    # 换一组的跳变：不动的那张到在动的第 0 张，在动的 4 张之间，在动的第 3 张到下一个不动隐帧的第 0 张
    jump_of = lambda e: [e[0] - 0.0] + [b - a for a, b in zip(e, e[1:])] + [0.0 - e[3]]
    # 钳制：相机在 +40 度，flat 记的位姿到相机 30 度，只转了 25 度，少转 5 度
    clamped = dict(frames[4], cam=40.0, warp=25.0, clamped=True)
    near = lambda xs, ys: len(xs) == len(ys) and all(abs(a - b) < 1e-9 for a, b in zip(xs, ys))
    checks = (
        ("flat 的误差", near(o["flat"], want_flat)),
        ("uniform 的误差", near(o["uniform"], want_uniform)),
        ("渲染器实际记的（照 flat 转、没钳）和 flat 的相同", near(o["recorded"], want_flat)),
        ("形状", shape_cells(o["shape"]) == ["1 张，10%", "1 张，50%", "1 张，80%", "1 张，100%"] and o["groups"] == 1),
        ("flat 的跳变", len(o["jumps"]["flat"]) == 5 and near(o["jumps"]["flat"], jump_of(want_flat))),
        ("uniform 的跳变", near(o["jumps"]["uniform"], jump_of(want_uniform))),
        ("钳制少转的 5 度算进误差", abs(error_of(clamped, None) - (want_flat[0] - 5.0)) < 1e-9),
        ("帧号对隐帧：第一个 chunk 1+4+4+4，其余 4 张一组",
         [slot_of(i, True) for i in (0, 1, 4, 5, 12, 13)] == [0, 1, 1, 2, 3, -1] and
         [frame_of(i, True) for i in (0, 1, 4, 5, 12)] == [3, 0, 3, 0, 3] and
         [slot_of(i, False) for i in (0, 15, 16)] == [0, 3, -1] and [frame_of(i, False) for i in (0, 15)] == [0, 3]),
        ("分位数", quantile([1.0, 2.0, 3.0, 4.0], 0.9) == 4.0 and quantile([1.0, 2.0, 3.0], 0.9) == 3.0),
        ("统计：按绝对值", stats([]) == (0, 0.0, 0.0, 0.0, 0.0) and stats([-3.0, 4.0]) == (2, math.sqrt(12.5), 3.5, 4.0, 4.0)),
        ("解方程", near(solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0]), (0.8, 1.4))),
        ("拟合：画面正好按 uniform 走时，最小二乘给回 uniform",
         near(fit([{"frames": [dict(f, native=f["latent_prev"] + UNIFORM[f["j"]] * f["delta"]) for f in frames]}])[0],
              UNIFORM[:3])),
    )
    failures = 0
    for label, ok in checks:
        print("%s %s" % ("[PASS]" if ok else "[FAIL]", label))
        failures += not ok
    print("%s frame_error 自检" % ("[PASS]" if failures == 0 else "[FAIL]"))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="按视频帧插值位姿：记在每一张上的位姿离画面真实的朝向差多少")
    parser.add_argument("metrics", nargs="*")
    parser.add_argument("--out")
    parser.add_argument("--section", choices=("turns", "jumps", "shape", "ab", "fit"))
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.metrics:
        parser.error("要给指标目录")
    runs = [load_run(d) for d in args.metrics]
    results = [evaluate(r) for r in runs]
    parts = {"turns": lambda: section_turns(results), "jumps": lambda: section_jumps(results),
             "shape": lambda: section_shape(results), "ab": lambda: section_ab(results),
             "fit": lambda: section_fit(results, runs)}
    names = [args.section] if args.section else ["shape", "turns", "jumps", "ab", "fit"]
    text = "\n".join(line for name in names for line in parts[name]()) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print("表写进了", args.out)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
