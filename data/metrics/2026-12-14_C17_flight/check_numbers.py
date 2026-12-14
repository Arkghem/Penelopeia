#!/usr/bin/env python3
"""核对 2026-12-14_C17_flight/RESULTS.md 里的数：对着 flight_test.txt、gain_sweep.txt、runs/ 里的 client_session.csv、
client_frames.csv、stdout.txt、summary.txt、machine_state.txt 和 images/。表是 analyze.py 重新算出来的，逐行对。
最后一行应是 MISSING: 0。只用标准库。"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze  # noqa: E402

RUNS = ("script_nowind", "script_wind", "shot_headwind", "shot_turn")
IMAGES = ("turn_15s.jpg", "headwind_34s.jpg")     # JPEG（质量 95），PNG 不进 git

missing = []


def need(what, ok):
    if not ok:
        missing.append(what)


def read(*parts):
    with open(os.path.join(HERE, *parts), encoding="utf-8") as f:
        return f.read()


def main():
    text = read("RESULTS.md")

    # 表：analyze.py 重新算一遍，和 summary.txt、正文逐行对
    from pathlib import Path
    results = [analyze.analyze(run) for run in sorted(p for p in Path(HERE, "runs").iterdir() if (p / "client_frames.csv").exists())]
    results = [r for r in results if r["frames"] > 0]
    lines = [f"{r['run']}：{'可用' if r['usable'] else '**帧率不到 55，机器不空，这一遍的缓冲和重投影的读数不能用**'}；构建 {r.get('client_build')}；{r['frames']} 拍；物理时间到 {r['flight_t_end_s']:.2f} 秒；"
             f"机体最后在 ({r['drone_end_x_m']:.2f}, {r['drone_end_y_m']:.2f}) 米" for r in results]
    # 照 analyze.py 的 ROWS 排表
    table = [" | ".join(["量"] + [r["run"] for r in results])]
    for key, label, fmt in analyze.ROWS:
        cells = []
        for r in results:
            value = r.get(key)
            if value is None or (isinstance(value, float) and analyze.math.isnan(value)):
                cells.append("—")
            elif fmt == "%s":
                cells.append(str(value))
            else:
                cells.append(fmt % value)
        table.append(" | ".join([label] + cells))
    summary = read("runs", "summary.txt")
    for line in table:
        need(f"表的一行逐字在正文和 summary.txt：{line[:30]}", f"| {line} |" in text and line in summary)
    for line in lines:
        need(f"每个运行的末尾一行在 summary.txt：{line[:24]}", line in summary)
    need("四个运行", [r["run"] for r in results] == list(RUNS))
    by = {r["run"]: r for r in results}
    for r in results:
        with open(os.path.join(HERE, "runs", r["run"], "client_session.csv"), newline="") as f:
            s = list(csv.DictReader(f))[0]
        need(f"{r['run']} 的构建 451169b 在正文", s["client_build"] == "451169b" and f"`{s['client_build']}`" in text)
        need(f"{r['run']} 帧率不低于 59.99、没有欠载和重复、没有钳制", float(s["fps_mean"]) >= 59.99 and s["underruns"] == "0"
             and s["repeats"] == "0" and s["dropped_frames_client"] == "0" and s["flight_speed_clamps"] == "0"
             and s["flight_turn_clamps"] == "0" and r["teleports"] == 0)
        need(f"{r['run']} 机器是 Mac17,3", s["client_machine"] == "Mac17,3 (Apple M5)")
    wind, nowind = by["script_wind"], by["script_nowind"]
    need("四遍的帧率是 60.00 或 59.99", all(round(r["fps_mean"], 2) in (60.00, 59.99) for r in results))
    need("相机最快 2.639 u/s（上限的 66%）、转向最快 28.303 度每秒（63%）",
         f"{wind['cam_speed_max_u']:.3f}" == "2.639" and f"{wind['cam_turn_max_deg_s']:.3f}" == "28.303"
         and round(wind["cam_speed_max_u"] / 4 * 100) == 66 and round(wind["cam_turn_max_deg_s"] / 45 * 100) == 63
         and "2.639 u/s（上限 4 的 66%）" in text and "28.303 度每秒（上限 45 的 63%）" in text)
    need("巡航：倾角 14.00、机体 1.43、落后 0.57 和 0.89", round(wind["cruise_tilt_p50_deg"], 2) == 14.00
         and round(wind["cruise_drone_speed_p50_mps"], 2) == 1.43 and round(wind["cruise_lag_p50_m"], 2) == 0.57
         and round(wind["cruise_lag_max_m"], 2) == 0.89 and "稳态落后目标点 0.57 米、最多 0.89 米" in text)
    need("转半圈时落后最多 0.95 米", round(wind["turn_lag_max_m"], 2) == 0.95 and "转半圈时落后最多 0.95 米" in text)
    need("转向时的转角：p50 45.7 度、p95 46.51、最大 53.78",
         round(wind["turn_pose_delta_p50_deg"], 1) == 45.7 and f"{wind['pose_delta_p95_deg']:.2f}" == "46.51"
         and f"{wind['pose_delta_max_deg']:.2f}" == "53.78" and "p50 是 45.7 度" in text and f"{wind['turn_pose_delta_p50_deg']:.4f}" in text
         and "p95 是 46.51 度、最大 53.78 度" in text)
    need("钳到上限 841 拍，占重投影的拍的 32%（841 / 2659）", wind["warp_clamped_beats"] == 841 and wind["warp_beats"] == 2659
         and round(841 / 2659 * 100) == 32 and "841 拍，占重投影的拍的 32%（841 / 2659）" in text)
    need("巡航时差角的中位数 0.2 度上下、逆风悬停时 1.5 到 2.3 度", all(0.15 <= r["cruise_pose_delta_p50_deg"] < 0.3 for r in results)
         and 1.5 <= round(min(r["headwind_pose_delta_p50_deg"] for r in results if r["run"] != "shot_turn"), 1) <= 2.3
         and round(max(r["headwind_pose_delta_p50_deg"] for r in results if r["run"] != "shot_turn"), 1) == 2.3
         and "巡航时差角的中位数只有 0.2 度上下（0.18 到 0.26），逆风悬停时 1.5 到 2.3 度" in text)
    need("有风多飞 8 米（48.57 对 40.52）", round(wind["flight_path_m"] - nowind["flight_path_m"]) == 8
         and "多飞了 8 米（48.57 对 40.52）" in text)
    need("逆风悬停时地速中位数 0.21 米每秒、没风时 0.64", round(wind["headwind_drone_speed_p50_mps"], 2) == 0.21
         and round(nowind["headwind_drone_speed_p50_mps"], 2) == 0.64 and "地速中位数 0.21 米每秒" in text and "0.64 米每秒" in text)
    need("顺风时地速 2.349（空速 2.34）", f"{wind['flight_max_speed_mps']:.3f}" == "2.349" and f"{wind['flight_top_speed_mps']:.2f}" == "2.34"
         and "地速到 2.349 米每秒（极速是空速 2.34）" in text)
    need("两遍都落地、电量最低 0.9473", nowind["drone_end_alt_m"] == 0.0 and wind["drone_end_alt_m"] == 0.0
         and f"{wind['flight_min_battery']:.4f}" == "0.9473" and "结束时离地 0.000 米），电量最低 0.9473" in text)

    # 假桥接的延迟：五段
    with open(os.path.join(HERE, "runs", "script_wind", "client_session.csv"), newline="") as f:
        s = list(csv.DictReader(f))[0]
    seg = [float(s[k]) for k in ("gen_ms_p50", "encode_ms_p50", "net_ms_p50", "buffer_ms_p50", "display_ms_p50")]
    shown = [round(seg[0]), round(seg[1], 1), round(seg[2], 1), round(seg[3]), round(seg[4], 2)]
    need("五段延迟 875、1.5、0.5、628、0.05，四舍五入以后合计 1505 毫秒", shown == [875, 1.5, 0.5, 628, 0.05]
         and round(sum(shown)) == 1505 and "875 + 1.5 + 0.5 + 628 + 0.05" in text and "1505 毫秒（五段四舍五入以后相加）" in text
         and "生成 875 毫秒、缓冲 628 毫秒" in text)
    need("真模型的延迟出处在 G2 和 G3 的正文里", "合计 1340" in read("..", "2026-12-11_G2", "RESULTS.md")
         and "2.18 到 3.20 秒" in read("..", "2026-12-13_G3", "RESULTS.md") and "1340 毫秒" in text and "2.18 到 3.20 秒" in text)

    # 单元测试
    test = read("flight_test.txt")
    need("flight_test.txt 是通过的", "[PASS] flight: 104 checks" in test and "单元测试一共 104 项全过" in text)
    for token in ("按包线定：极速 2.3400 米每秒，c2xy 0.7938，c2z 2.3813，平飞要的总推力 12.969 牛（最大 18.0）",
                  "巨石阵（0.58 米每 u）：极速 1.1880 米每秒", "水平 2.3400 米每秒（极速的 100.0%），竖直 0.000000",
                  "全油门爬升的末速度 2.1679 米每秒（解析 2.1679）", "悬停 5 秒：位置 (0.000e+00, 0.000e+00, 9.722e-15)",
                  "电池：悬停 16.65 伏 4.92 安，满油门 2 秒后 16.12 伏 21.65 安，最大推力剩 0.920",
                  "风：200 秒里模长 0.525 到 0.768 米每秒", "角度模式 20° 的阶跃：0.6 秒后 19.861°，峰值 21.272°",
                  "从 30° 松杆 2 秒后 0.0154°",
                  "角度模式 随机飞 60 秒：相机速度最大 4.000 u/s，转向最快 44.999 °/s（每 0.25 秒 11.250°），右轴的竖直分量 0.0e+00，"
                  "机体在相机里方位角最大 35.2°、俯仰角最大 21.3°（半视场 45° × 29°）", "钳制 速度 453 次 转向 12339 次，相机落后目标点最多 1.74 米",
                  "手动模式 随机飞 60 秒：相机速度最大 4.000 u/s，转向最快 45.000 °/s", "方位角最大 179.8°、俯仰角最大 160.7°",
                  "钳制 速度 15464 次 转向 52211 次，相机落后目标点最多 4.11 米"):
        need(f"flight_test.txt 里有「{token[:28]}…」", token in test)
    for token in ("极速的 100.0%，竖直速度 0.000000", "2.1679 米每秒（解析 2.1679）", "位置漂移 9.7e-15 米", "悬停 16.65 伏 4.92 安，满油门 2 秒后最大推力剩 0.920",
                  "200 秒里模长 0.525 到 0.768 米每秒", "0.6 秒后 19.861 度、峰值 21.272 度；从 30 度松杆 2 秒后 0.0154 度",
                  "单电机最大推力 | 4.5 牛（四个 18.0），平飞要 12.969 牛", "2.3400 米每秒", "1.1880 米每秒"):
        need(f"正文提到「{token}」", token in text)

    sweep = read("gain_sweep.txt")
    m = re.search(r"^10 0\.15 0\.30 0\.005 0\.05\s+(\d+)\s+([\d.]+)\s", sweep, re.M)
    need("gain_sweep.txt 里选中的那一组是 10 / 0.15 / 0.30 / 0.005", m is not None)
    if m:
        need(f"增益：上升 {m.group(1)} 毫秒、超调 {m.group(2)} 度在正文", f"上升 {m.group(1)} 毫秒、超调 {m.group(2)} 度" in text)

    # 截图和运行时的输出
    for name in IMAGES:
        path = os.path.join(HERE, "runs", "images", name)
        ok = os.path.exists(path) and open(path, "rb").read(3) == b"\xff\xd8\xff"
        need(f"runs/images/{name} 存在且是 JPEG", ok)
        need(f"正文提及 {name}", name in text)
    turn = read("runs", "shot_turn", "stdout.txt")
    need("shot_turn 停在第 250 个神经帧", "神经帧 250" in turn and "第 250 个神经帧" in text)
    need("shot_headwind 停在第 545 个神经帧", "神经帧 545" in read("runs", "shot_headwind", "stdout.txt") and "--until-frame 545" in text)
    need("shot_turn 的 stdout 里重投影 917 拍、钳到上限 269 拍", "重投影：917 拍，钳到上限 269 拍" in turn)

    state = read("runs", "machine_state.txt")
    m = re.search(r"load averages: ([\d.]+ [\d.]+ [\d.]+)", state)
    need("runs/machine_state.txt 里有负载", m is not None)
    if m:
        need("负载照抄进正文", m.group(1) in text)
    need("机器状态里最近一次睡眠是 19:16", "19:16" in state and "19:16" in text)

    for item in missing:
        print("MISSING:", item)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
