#!/usr/bin/env python3
"""The pod jobs this folder's numbers come from, from the files pod_job.sh kept (jobs/<name>.{cmd,start,done,log}):
when each started (its .start), when it ended (the last time its log prints) and its exit code (its .done).

    python3 jobs.py           # writes jobs.md and jobs.json next to itself
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = HERE / "jobs"
WHAT = {                                            # name: what it ran
    "d1wrong": "实验 1：四组各一张卡训 1200 步，然后各做 G2，再在四个适配器上做 G3（五个集合）",
    "d1wrong0": "实验 1 的对照：试超参第 4 组只读一次留出评测（不训练）",
    "d1scale1": "实验 0：系数 1（上下文原样），试超参第 4 组和阶段 A，两个看开再回头的集合",
    "d1scale0.5": "实验 0：系数 0.5，同上",
    "d1scale0.25": "实验 0：系数 0.25，同上",
    "d1curve4": "实验 1 的学习曲线：第 4 组的 400、800 步的存档做 G3（留帧）",
    "d1curve1": "实验 1 的学习曲线：第 1 组的 400、800 步的存档做 G3",
    "d1curve2": "实验 1 的学习曲线：第 2 组的 400、800 步的存档做 G3",
    "d1curve3": "实验 1 的学习曲线：第 3 组的 400、800 步的存档做 G3",
    "d1alpha4": "实验 1：第 4 组强度乘 2 做 G3（留帧）",
    "d1alpha3": "实验 1：第 3 组强度乘 2 做 G3（留帧）",
    "d1scalefr1": "实验 0 的画面：系数 1 重做一遍，留帧；阶段 A 和第 4 组",
    "d1scalefr0.5": "实验 0 的画面：系数 0.5 重做一遍，留帧；阶段 A 和第 4 组",
}


def main():
    out, lines = {}, ["| 任务 | 做了什么 | 开始（pod 的时钟，UTC，12 月 12 日） | 结束 | 退出码 |", "|---|---|---|---|---|"]
    for start in sorted(JOBS.glob("*.start"), key=lambda p: p.read_text()):     # in the order they started
        name = start.name[:-6]
        log = (JOBS / f"{name}.log").read_text(errors="replace") if (JOBS / f"{name}.log").is_file() else ""
        times = sorted(set(re.findall(r"\((\d\d:\d\d:\d\d)\)", log)))      # the log prints the sets' ends out of order
        code = (JOBS / f"{name}.done").read_text().strip() if (JOBS / f"{name}.done").is_file() else None
        began = start.read_text().strip()
        out[name] = dict(what=WHAT.get(name, ""), start=began, end=times[-1] if times else None, exit=code,
                         stages=times)
        lines.append(f"| `{name}` | {WHAT.get(name, '')} | {began[11:19]} | {times[-1] if times else '—'} | {code} |")
    (HERE / "jobs.md").write_text("\n".join(lines) + "\n")
    (HERE / "jobs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
