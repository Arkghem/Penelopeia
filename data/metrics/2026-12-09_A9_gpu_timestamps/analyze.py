#!/usr/bin/env python3
"""汇总 A9 各次运行的 GPU 时间：每次运行的节拍、分位数、带上传和不带上传的拍各自的中位数、按秒的中位数。

用法（仓库根目录）：python3 data/metrics/2026-12-09_A9_gpu_timestamps/analyze.py
输出存成同目录的 analysis.txt。只用标准库。
"""
import csv
import pathlib
import re
import statistics

HERE = pathlib.Path(__file__).resolve().parent
RUNS = ["molvk_hud", "molvk_hud_b", "molvk_hud_c", "molvk_nohud", "molvk_nohud_b", "molvk_nohud_c",
        "kk_hud", "validate"]


def percentile(values, p):
    """最近秩法，和渲染器里的分位数一致。"""
    values = sorted(values)
    if not values:
        return float("nan")
    rank = int(-(-p * len(values) // 100))       # ceil
    return values[min(max(rank, 1), len(values)) - 1]


def line(text, prefix):
    for row in text.splitlines():
        if row.startswith(prefix):
            return row
    return ""


print("每次运行一行。帧的时间取预热之后的拍（client_session.csv），和退出汇总一致。")
print("带上传、不带上传的中位数取 client_frames.csv 里的每一行。两类拍在同一次运行里混在一起，这两者之差比跨运行的比较可信；")
print("整次都慢的运行（例如 molvk_hud_c）例外。")
print()
for name in RUNS:
    run = HERE / name
    if not (run / "client_session.csv").exists():
        continue
    out = (run / "renderer.out").read_text(errors="replace")
    render = re.search(r"渲染：(\d+) 拍，([\d.]+) 秒，平均 ([\d.]+) 帧/秒；间隔 p50 ([\d.]+) 毫秒，p95 ([\d.]+)，p99 ([\d.]+)", out)
    play = re.search(r"上屏 (\d+) 神经帧（([\d.]+) fps）.*欠载 (\d+)", out)
    session = next(csv.DictReader(open(run / "client_session.csv")))
    rows = [r for r in csv.DictReader(open(run / "client_frames.csv")) if r["gpu_frame_ms"]]
    print(f"== {name}：退出码 {(run / 'exit_code.txt').read_text().strip()}", end="")
    if render:
        print(f"，{render.group(1)} 拍，{render.group(3)} 帧/秒，间隔 p50 {render.group(4)} p95 {render.group(5)} p99 {render.group(6)} 毫秒", end="")
    if play:
        print(f"；上屏 {play.group(1)} 神经帧（{play.group(2)} fps），欠载 {play.group(3)}", end="")
    print()
    if not rows:
        print("   这个运行时没有时间戳查询，GPU 的几列全空\n")
        continue
    gpu = session["gpu_frame_ms_p50"]
    print(f"   GPU 每拍 p50 {session['gpu_frame_ms_p50']} p95 {session['gpu_frame_ms_p95']} p99 {session['gpu_frame_ms_p99']} 毫秒；"
          f"上传 p50 {session['gpu_upload_ms_p50']}，合成 p50 {session['gpu_composite_ms_p50']}（{gpu and len(rows)} 行有数）")
    upload = [float(r["gpu_frame_ms"]) for r in rows if r["gpu_upload_ms"]]
    plain = [float(r["gpu_frame_ms"]) for r in rows if not r["gpu_upload_ms"]]
    if upload and plain:
        up, pl = statistics.median(upload), statistics.median(plain)
        print(f"   带上传的拍 {len(upload)} 个，帧 p50 {up:.3f}；不带上传的拍 {len(plain)} 个，帧 p50 {pl:.3f}；差 {up - pl:+.3f} 毫秒")
    t0 = int(rows[0]["t_submit_ns"])
    per_second = {}
    for r in rows:
        per_second.setdefault((int(r["t_submit_ns"]) - t0) // 10**9, []).append(float(r["gpu_frame_ms"]))
    print("   按秒的帧 p50（毫秒）：" + " ".join(f"{statistics.median(per_second[s]):.2f}" for s in sorted(per_second)))
    print()
