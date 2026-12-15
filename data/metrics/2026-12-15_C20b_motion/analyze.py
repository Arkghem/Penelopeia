#!/usr/bin/env python3
"""C20 后半（动态模糊）的数：带不带模糊交替各三遍的节拍、1664x928 上的时间、留图里的拖影和暗条的边。

读 run_c20b.sh 的产物：ab/ 和 big/ 里的 client_session.csv，dump/ 里的 PNG 和 client_frames.csv。写 summary.md（节拍的表
和留图的要点）、turn.txt（转半圈里逐拍：开和关两张的差、两次都关的两张的差）、cruise.txt（匀速巡航里逐拍的同两样）。
只用 numpy 和 Pillow。"""
import csv
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = ("noblur_1", "blur_1", "noblur_2", "blur_2", "noblur_3", "blur_3")
BIG = ("noblur_1664", "blur_1664")
FX_BIG = 2.0 * 415.529785          # 1664x928 上的 fx（832x464 上是 415.529785，放大两倍）
KEYS = ("fps_mean", "frame_ms_p50", "frame_ms_p95", "underruns", "gpu_upload_ms_p50", "gpu_scene_ms_p50", "gpu_motion_ms_p50",
        "gpu_bloom_ms_p50", "gpu_composite_ms_p50", "gpu_frame_ms_p50")
COLUMNS = ("gpu_upload_ms_p50", "gpu_scene_ms_p50", "gpu_motion_ms_p50", "gpu_bloom_ms_p50", "gpu_composite_ms_p50", "gpu_frame_ms_p50")
HEADER = ("| 运行 | 帧率 | 间隔 p50 / p95 (ms) | 欠载 | 上传 | 景 | 模 | 泛 | 合 | 整拍 | 备注 |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|")


def session(root, *parts):
    with open(os.path.join(root, *parts, "client_session.csv"), newline="") as f:
        return list(csv.DictReader(f))[0]


def row(name, s):
    values = {k: float(s[k]) if s[k] else None for k in KEYS}
    note = "帧率不到 59.98 或者有欠载" if (values["fps_mean"] < 59.98 or values["underruns"] != 0) else ""
    return [name, s["fps_mean"], f"{s['frame_ms_p50']} / {s['frame_ms_p95']}", s["underruns"]] + \
        [s[k] if s[k] else "—" for k in COLUMNS] + [note], values


def frames(root, *parts):
    with open(os.path.join(root, *parts, "client_frames.csv"), newline="") as f:
        return list(csv.DictReader(f))


def beat_rows(root, *parts):
    """留图的拍号对到 client_frames.csv 的行号（按 beats.csv 里的 t_submit_ns）：拍号从上屏第一个神经帧的那一拍数起，
    CSV 却是渲染器启动以后每一拍一行，两者差着启动那一段。"""
    rows = frames(root, *parts)
    with open(os.path.join(root, *parts, "beats.csv"), newline="") as f:
        beats = list(csv.DictReader(f))
    by_time = {r["t_submit_ns"]: i for i, r in enumerate(rows)}
    return {int(b["beat"]): by_time[b["t_submit_ns"]] for b in beats if b["t_submit_ns"] in by_time}


def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def compare(a, b):
    """两张图：变了的像素、差 16 个灰阶以上的像素、平均的差（灰阶）、最大的差。"""
    diff = np.abs(a - b).max(axis=2)
    return int((diff > 0).sum()), int((diff > 16).sum()), float(diff.mean()), int(diff.max())


def band_width(gray):
    """暗条的边：每一列在所有行上的平均亮度，在左边四分之一里亮度上升最陡的那一列附近，从 10% 升到 90% 用了几列。"""
    profile = gray.mean(axis=0).astype(np.float64)
    quarter = profile[: profile.size // 4]
    at = int(np.argmax(np.diff(quarter)))
    lo, hi = quarter[at], quarter[-1]
    if hi - lo < 8.0:
        return 0.0
    levels = (quarter - lo) / (hi - lo)
    ten = int(np.argmax(levels >= 0.1)) if (levels >= 0.1).any() else at
    ninety = int(np.argmax(levels >= 0.9)) if (levels >= 0.9).any() else at
    return float(ninety - ten)


def lo_hi(values, digits=0):
    values = [v for v in values if v == v]
    return f"{min(values):.{digits}f} 到 {max(values):.{digits}f}"


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    lines = ["# C20 后半（动态模糊）的数，由 analyze.py 生成", ""]

    # ---- 节拍 ----
    lines += ["## 带不带模糊交替各三遍（832x464，各 14 秒；client_session.csv 的读数是预热以后的 12 秒）", "", HEADER]
    table = {}
    for name in RUNS:
        s = session(root, "ab", name)
        cells, values = row(name, s)
        table[name] = (s, values)
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    lines.append("")
    fps = [table[n][1]["fps_mean"] for n in RUNS]
    lines.append(f"- 六遍的帧率 {min(fps):.2f} 到 {max(fps):.2f}，欠载合计 {sum(table[n][1]['underruns'] for n in RUNS):.0f}。")
    lines.append(f"- 六遍的读数都是预热以后的 12 秒上下：duration_s {min(float(table[n][0]['duration_s']) for n in RUNS):.2f} 到 "
                 f"{max(float(table[n][0]['duration_s']) for n in RUNS):.2f}。")
    for n in RUNS:
        s = table[n][0]
        want = "0" if n.startswith("noblur") else "1"
        if s["motion_blur"] != want or (s["gpu_motion_ms_p50"] != "") != (want == "1"):
            lines.append(f"- **{n} 的 motion_blur 或者 gpu_motion_ms_p50 和名字不一致**：motion_blur={s['motion_blur']}，"
                         f"gpu_motion_ms_p50={s['gpu_motion_ms_p50']}")
    on = [table[n][1]["gpu_motion_ms_p50"] for n in RUNS if n.startswith("blur")]
    off_frame = [table[n][1]["gpu_frame_ms_p50"] for n in RUNS if n.startswith("noblur")]
    on_frame = [table[n][1]["gpu_frame_ms_p50"] for n in RUNS if n.startswith("blur")]
    lines.append(f"- 开着的三遍模糊通道 p50 {lo_hi(on, 3)} 毫秒；整拍的 GPU 时间关是 {lo_hi(off_frame, 3)} 毫秒、开是 "
                 f"{lo_hi(on_frame, 3)} 毫秒（机器不空，只看量级）。")
    lines += ["", "## 1664x928 上的时间（判据 4）", "", HEADER]
    big = {}
    for name in BIG:
        s = session(root, "big", name)
        cells, values = row(name, s)
        big[name] = (s, values)
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    lines.append("")
    on = big["blur_1664"][0]
    lines.append(f"- 开着的一遍：模糊通道 p50 {on['gpu_motion_ms_p50']} 毫秒（判据不到 2 毫秒）；整拍 p50 {on['gpu_frame_ms_p50']} 毫秒；"
                 f"帧率 {on['fps_mean']}、欠载 {on['underruns']}；关着的一遍整拍 p50 {big['noblur_1664'][0]['gpu_frame_ms_p50']} 毫秒。")
    lines.append("")

    # ---- 留图：每一段三遍（开、关、再关一遍），按拍比 ----
    def section(title, first, last, blur_name, noblur_name, noise_name, out_name, with_yaw):
        rows_out = []
        names = (blur_name, noblur_name, noise_name)
        all_frames = [frames(root, "dump", n) for n in names]
        all_rows = [beat_rows(root, "dump", n) for n in names]
        skipped = 0
        for beat in range(first, last + 1):
            paths = [os.path.join(root, "dump", n, "png", f"beat_{beat:06d}.png") for n in names]
            if not all(os.path.exists(p) for p in paths) or any(beat not in r for r in all_rows):
                continue
            # 只比三遍放着同一张神经帧的拍：节拍器每拍放哪张两次运行可能差一张，差了就不是同一个画面
            shown = {(f[r[beat]]["chunk"], f[r[beat]]["idx"], f[r[beat]]["repeated"]) for f, r in zip(all_frames, all_rows)}
            if len(shown) != 1:
                skipped += 1
                continue
            blur, plain, plain2 = (load(p) for p in paths)
            effect = compare(plain, blur)
            noise = compare(plain, plain2)
            if with_yaw:
                row = all_frames[0][all_rows[0][beat]]
                yaw = float(row["cam_yaw_deg"])
                rate = (yaw - float(all_frames[0][all_rows[0][beat] - 1]["cam_yaw_deg"])) * 60.0   # 度每秒（一拍正好 1/60 秒）
                # 180 度的快门是半拍：快门那一段相机转了 rate / 120 度，画面中心的拖影是 fx·tan(它)
                streak = FX_BIG * math.tan(math.radians(abs(rate) / 120.0))
                widths = (band_width(plain.mean(axis=2)), band_width(blur.mean(axis=2)))
            else:
                rate, streak, widths = "", float("nan"), (float("nan"), float("nan"))
            rows_out.append((beat, rate, streak, effect, noise, widths))
        if skipped:
            lines.append(f"- 有 {skipped} 拍三遍放的不是同一张神经帧，没有比。")
        with open(os.path.join(root, out_name), "w", encoding="utf-8") as f:
            f.write("拍号 偏航率(度每秒) 解析的拖影(像素) | 开和关：变了的像素 差16以上 平均的差 最大 | 两次都关：变了的像素 "
                    "差16以上 平均的差 最大 | 暗条的边10到90的宽(关,开)\n")
            for beat, rate, streak, effect, noise, widths in rows_out:
                rate_text = "" if rate == "" else f"{rate:.2f}"
                f.write(f"{beat} {rate_text} {streak:.3f} | {effect[0]} {effect[1]} {effect[2]:.4f} {effect[3]} | {noise[0]} "
                        f"{noise[1]} {noise[2]:.4f} {noise[3]} | {widths[0]:.0f} {widths[1]:.0f}\n")
        lines.extend([f"## {title}（{out_name[:-4]}.txt）", ""])
        if not rows_out:
            lines.extend(["- 一拍都没有三张都有的。", ""])
            return
        if with_yaw:
            lines.append(f"- {len(rows_out)} 拍三张都有。玩家的偏航率 {lo_hi([abs(r[1]) for r in rows_out[1:]], 1)} 度每秒；"
                         f"按 180 度的快门，解析的拖影（画面中心的列上）{lo_hi([r[2] for r in rows_out[1:]], 2)} 个像素"
                         f"（fx·tan(偏航率 / 120 秒)）。")
        else:
            lines.append(f"- {len(rows_out)} 拍三张都有。")
        lines.append(f"- 开和关的两张比：变了的像素 {lo_hi([r[3][0] for r in rows_out])} 个（整幅 1664×928，1544192 个），差 16 个灰阶以上的 "
                     f"{lo_hi([r[3][1] for r in rows_out])} 个，平均的差 {lo_hi([r[3][2] for r in rows_out], 3)} 个灰阶，最大的 "
                     f"{lo_hi([r[3][3] for r in rows_out])}。")
        lines.append(f"- 两次都关的两张比（噪声的参照：节拍器每拍放哪张神经帧两次运行可能差一张）：变了的像素 "
                     f"{lo_hi([r[4][0] for r in rows_out])} 个，差 16 个灰阶以上的 {lo_hi([r[4][1] for r in rows_out])} 个，平均的差 "
                     f"{lo_hi([r[4][2] for r in rows_out], 3)} 个灰阶，最大的 {lo_hi([r[4][3] for r in rows_out])}。")
        if with_yaw:
            lines.append(f"- 左边暗条的边从 10% 升到 90% 的宽（按列平均的亮度）：关 {lo_hi([r[5][0] for r in rows_out])} 列，"
                         f"开 {lo_hi([r[5][1] for r in rows_out])} 列。")
        lines.append("")

    section("留图：转半圈里第 900 到 930 拍", 900, 930, "turn_blur", "turn_noblur", "turn_noblur2", "turn.txt", True)
    section("留图：匀速巡航里第 540 到 552 拍", 540, 552, "cruise_blur", "cruise_noblur", "cruise_noblur2", "cruise.txt", False)

    with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
