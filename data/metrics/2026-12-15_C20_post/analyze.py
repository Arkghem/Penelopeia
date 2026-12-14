#!/usr/bin/env python3
"""C20：把几遍运行的 client_session.csv 汇总成表（summary.md）。节拍的 A/B（ab/）和 1664x928 的两遍（big/）。
帧率不到 59.98 或者有欠载的运行在表后面标出来（判据是“60.00 上下”，C19 的 A/B 是 59.98 到 60.02）。只用标准库。

用法：python3 analyze.py [数据目录]     默认本目录"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def session(root, *parts):
    path = os.path.join(root, *parts, "client_session.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))[0]


def fixed(value, digits=4):
    return value if value == "" else f"{float(value):.{digits}f}"


def row(name, s):
    cells = [f"{float(s['fps_mean']):.2f}", f"{s['frame_ms_p50']} / {s['frame_ms_p95']}", s["underruns"],
             fixed(s["gpu_upload_ms_p50"]), fixed(s["gpu_warp_ms_p50"]), fixed(s["gpu_scene_ms_p50"]),
             fixed(s["gpu_bloom_ms_p50"]), fixed(s["gpu_composite_ms_p50"]), fixed(s["gpu_frame_ms_p50"])]
    return f"| `{name}` | " + " | ".join(cells) + " |"


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    lines = ["| 运行 | 帧率 | 间隔 p50 / p95（毫秒） | 欠载 | 上传 | 重投影 | 场景 | 泛光 | 合成 | 整拍 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    flagged = []
    groups = [("节拍，832x464，14 秒，交替", "ab", [f"{v}_{i}" for i in (1, 2, 3) for v in ("nopost", "post")]),
              ("1664x928，14 秒", "big", ["nopost_1664", "post_1664"])]
    for title, folder, names in groups:
        lines.append(f"| **{title}** | | | | | | | | | |")
        for name in names:
            s = session(root, folder, name)
            if s is None:
                lines.append(f"| `{folder}/{name}` | 没有client_session.csv | | | | | | | | |")
                continue
            lines.append(row(f"{folder}/{name}", s))
            if float(s["fps_mean"]) < 59.98 or s["underruns"] != "0":
                flagged.append(name)
    lines.append("")
    lines.append("帧率不到 59.98 或者有欠载的运行：" + (", ".join(f"`{n}`" for n in flagged) if flagged else "没有"))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
