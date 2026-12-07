#!/usr/bin/env python3
"""The derived numbers of RESULTS.md, computed from the raw files next to this script.

  python3 summarize.py [directory]        (default: the script's directory)

Reads baseline.log for the phases and their lengths, vram_200ms.csv for the memory, headless.tsv for
the chunk times, and the PLAY and BENCH lines of the logs. headless.log gives the rollout restarts,
so the memory is listed around each of them, with the chunk cadence that follows. Standard library only.
"""
import csv
import datetime as dt
import os
import re
import statistics as st
import sys


def phases_of(text):
    """[(name, begin, end)] from the job's log: a start line, then one line per step with its wall time."""
    start = dt.datetime.strptime(re.search(r"^start (\S+)$", text, re.M).group(1), "%Y-%m-%dT%H:%M:%SZ")
    out, t = [], start
    for name, minutes, sec in re.findall(r"^(\w+): exit \d+, real\s+(\d+)m([\d.]+)s$", text, re.M):
        end = t + dt.timedelta(minutes=int(minutes), seconds=float(sec))
        out.append((name, t, end))
        t = end
    return out


def restarts(d, rows):
    """Memory before, at and after each rollout restart of the headless run, and the cadence around it."""
    day = rows[0][0].date()
    marks = []
    for line in open(os.path.join(d, "headless.log")):
        m = re.search(r"(\d\d:\d\d:\d\d) INFO rollout (\d+) done; looping", line)
        if m:
            marks.append((dt.datetime.combine(day, dt.time(*map(int, m.group(1).split(":")))), int(m.group(2))))
    marks = [(t, n) for t, n in marks if rows[0][0] < t < rows[-1][0]]
    print(f"restarts in headless.log ({len(marks)}); memory in MiB: before = median of the 10 s before, "
          f"peak = max of the first 3 s after, after = median of the next 10 s")
    for t, n in marks:
        before = [m for u, m, _ in rows if t - dt.timedelta(seconds=10) <= u < t]
        peak = [m for u, m, _ in rows if t <= u < t + dt.timedelta(seconds=3)]
        after = [m for u, m, _ in rows if t + dt.timedelta(seconds=3) <= u < t + dt.timedelta(seconds=13)]
        print(f"  {t:%H:%M:%S} rollout {n} done  before {int(st.median(before))}  peak {max(peak)}  "
              f"after {int(st.median(after))}")

    tab = list(csv.DictReader(open(os.path.join(d, "headless.tsv")), delimiter="\t"))
    num = lambda r, k: float(r[k]) if r[k] not in ("nan", "") else float("nan")
    print("first chunk of each rollout in headless.tsv (frames=1): seconds since the previous decode, "
          "then the cadence of it and of the four chunks after")
    for i, r in enumerate(tab):
        if int(r["frames"]) == 1 and i > 0 and i + 4 < len(tab):
            gap = num(r, "gen_start") - num(tab[i - 1], "decode_end")
            print(f"  row {i:3d}  gap {gap:.3f}  cadence "
                  + " ".join(f"{num(tab[j], 's_per_chunk'):.3f}" for j in range(i, i + 5)))


def main(d):
    text = open(os.path.join(d, "baseline.log")).read()
    phases = phases_of(text)
    rows = []
    with open(os.path.join(d, "vram_200ms.csv")) as f:
        for r in csv.reader(f):
            if len(r) >= 4 and r[1].strip().isdigit():
                rows.append((dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f"), int(r[1]), int(r[3])))
    print(f"samples {len(rows)}, {rows[0][0]:%H:%M:%S} to {rows[-1][0]:%H:%M:%S}")
    for name, a, b in phases:
        v = [m for t, m, _ in rows if a <= t < b]
        u = [u for t, _, u in rows if a <= t < b]
        print(f"  {name:10s} {a:%H:%M:%S} to {b:%H:%M:%S}  max {max(v)} MiB  median {int(st.median(v))} MiB  "
              f"util mean {st.mean(u):.0f}%")
    peak = max(rows, key=lambda r: r[1])
    print(f"peak {peak[1]} MiB at {peak[0]:%H:%M:%S.%f}; samples above 30000 MiB: "
          f"{sum(1 for r in rows if r[1] > 30000)} ({sum(1 for r in rows if r[1] > 30000) * 0.2:.0f} s)")

    tab = list(csv.DictReader(open(os.path.join(d, "headless.tsv")), delimiter="\t"))
    steady = sorted(float(r["s_per_chunk"]) for r in tab
                    if r["s_per_chunk"] not in ("nan", "") and int(r["frames"]) == 4 and float(r["s_per_chunk"]) < 5)
    q = lambda p: steady[min(len(steady) - 1, int(p * len(steady)))]
    print(f"chunks (frames=4, under 5 s): n={len(steady)} median {st.median(steady):.3f} p5 {q(0.05):.3f} "
          f"p95 {q(0.95):.3f} min {min(steady):.3f} max {max(steady):.3f}")
    print("slow chunks (number, s):", [(int(r["chunk"]), round(float(r["s_per_chunk"]), 1)) for r in tab
                                        if r["s_per_chunk"] not in ("nan", "") and float(r["s_per_chunk"]) >= 5])

    restarts(d, rows)

    for f in ("bench_fast.log", "bench_e2e.log", "headless.log"):
        for line in open(os.path.join(d, f)):
            if line.startswith(("BENCH", "PLAY")):
                print(f"{f}: {line.strip()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
