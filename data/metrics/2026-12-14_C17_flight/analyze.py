"""C17 的飞行数据：对着假桥接按脚本飞的几遍，算追尾相机的滞后、钳制和位姿链路。

    python3 analyze.py <目录> [--json 输出.json]

目录里每个带 client_frames.csv 的子目录算一遍，打一张表。相机的速度和转向按物理时间 flight_t 算，不按提交时刻
（SCHEMA.md 第 1 节）。只用标准库。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

CRUISE = ((7.0, 11.0), (20.0, 24.0))     # 脚本里匀速巡航的两段，追尾相机的稳态滞后在这里看
TURN = ((11.0, 20.0),)                   # 左转半圈
HEADWIND = ((32.0, 35.0),)               # 逆风悬停


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = min(len(ordered) - 1, max(0, math.ceil(p / 100.0 * len(ordered)) - 1))
    return ordered[rank]


def num(row: dict[str, str], name: str) -> float:
    return float(row[name]) if row.get(name) else float("nan")


def analyze(run: Path) -> dict:
    session = read_csv(run / "client_session.csv")[0]
    frames = [r for r in read_csv(run / "client_frames.csv") if r["t_submit_ns"] and r.get("flight_t")]
    out: dict = {"run": run.name, "fps_mean": float(session["fps_mean"]), "frames": len(frames)}
    if not frames:
        return out
    for key in ("meters_per_u", "flight_top_speed_mps", "flight_max_speed_mps", "flight_path_m", "flight_alt_min_m",
                "flight_alt_max_m", "flight_min_battery", "flight_max_cam_speed_u", "flight_max_cam_lag_m"):
        out[key] = float(session[key])
    for key in ("underruns", "repeats", "presented_frames", "wind", "flight_speed_clamps", "flight_turn_clamps"):
        out[key] = int(float(session[key])) if session[key] else 0
    for key in ("flight_mode", "client_build"):
        out[key] = session[key]

    # 逐拍：相机的速度和转向（物理时间）、追尾相机落后多少
    speeds, turns, teleports = [], [], 0
    for a, b in zip(frames, frames[1:]):
        dt = num(b, "flight_t") - num(a, "flight_t")
        move = math.dist((num(a, "cam_x"), num(a, "cam_y"), num(a, "cam_z")),
                         (num(b, "cam_x"), num(b, "cam_y"), num(b, "cam_z")))
        if dt < 0.0 or move >= 1.0:
            teleports += 1
            continue
        if dt == 0.0:
            continue
        speeds.append(move / dt)
        turns.append(math.hypot(wrap180(num(b, "cam_yaw_deg") - num(a, "cam_yaw_deg")),
                                num(b, "cam_pitch_deg") - num(a, "cam_pitch_deg")) / dt)
    out["teleports"] = teleports
    out["cam_speed_max_u"] = max(speeds)
    out["cam_speed_p50_u"] = percentile(speeds, 50)
    out["cam_turn_max_deg_s"] = max(turns)

    def window(span: tuple[float, float]) -> list[dict[str, str]]:
        return [r for r in frames if span[0] <= num(r, "flight_t") < span[1]]

    def stat(rows: list[dict[str, str]], column: str) -> tuple[float, float, float]:
        values = [num(r, column) for r in rows]
        return percentile(values, 50), max(values), sum(values) / len(values)

    for name, span in (("cruise", CRUISE), ("turn", TURN), ("headwind", HEADWIND)):
        rows = [r for piece in span for r in window(piece)]
        if not rows:
            continue
        lag_p50, lag_max, _ = stat(rows, "cam_lag_m")
        speed_p50, speed_max, _ = stat(rows, "drone_speed_mps")
        tilt_p50, _, _ = stat(rows, "drone_tilt_deg")
        posed = [r for r in rows if r["pose_delta_deg"]]
        delta_p50 = percentile([num(r, "pose_delta_deg") for r in posed], 50) if posed else float("nan")
        out[f"{name}_lag_p50_m"] = lag_p50
        out[f"{name}_lag_max_m"] = lag_max
        out[f"{name}_drone_speed_p50_mps"] = speed_p50
        out[f"{name}_drone_speed_max_mps"] = speed_max
        out[f"{name}_tilt_p50_deg"] = tilt_p50
        out[f"{name}_pose_delta_p50_deg"] = delta_p50

    # 重投影：上屏的帧到玩家相机的转角（第一个 chunk 没有位姿，不算），钳到上限的拍数
    deltas = [num(r, "pose_delta_deg") for r in frames if r["pose_delta_deg"]]
    out["pose_delta_p50_deg"] = percentile(deltas, 50)
    out["pose_delta_p95_deg"] = percentile(deltas, 95)
    out["pose_delta_max_deg"] = max(deltas)
    out["warp_beats"] = sum(1 for r in frames if r["warped"] == "1")
    out["warp_clamped_beats"] = sum(1 for r in frames if r["warp_clamped"] == "1")
    out["flight_t_end_s"] = num(frames[-1], "flight_t")
    out["drone_end_x_m"] = num(frames[-1], "drone_x_m")
    out["drone_end_y_m"] = num(frames[-1], "drone_y_m")
    out["drone_end_alt_m"] = num(frames[-1], "drone_alt_m")
    out["usable"] = out["fps_mean"] >= 55.0
    return out


ROWS = (
    ("fps_mean", "渲染 fps_mean", "%.2f"),
    ("frames", "有画面的拍", "%d"),
    ("teleports", "重新起飞（相机跳回原点的拍）", "%d"),
    ("cam_speed_max_u", "追尾相机最快（u/s，上限 4）", "%.3f"),
    ("cam_turn_max_deg_s", "追尾相机转向最快（°/s，上限 45）", "%.3f"),
    ("cruise_drone_speed_p50_mps", "巡航时机体的速度（中位数，m/s）", "%.3f"),
    ("cruise_tilt_p50_deg", "巡航时的倾角（中位数，°）", "%.2f"),
    ("cruise_lag_p50_m", "巡航时相机落后目标点（中位数，m）", "%.3f"),
    ("cruise_lag_max_m", "巡航时相机落后目标点（最大，m）", "%.3f"),
    ("turn_lag_max_m", "转半圈时相机落后目标点（最大，m）", "%.3f"),
    ("turn_drone_speed_p50_mps", "转半圈时机体的速度（中位数，m/s）", "%.3f"),
    ("headwind_lag_p50_m", "逆风悬停时相机落后目标点（中位数，m）", "%.3f"),
    ("flight_max_speed_mps", "机体最快（m/s）", "%.3f"),
    ("flight_path_m", "飞过的路（m）", "%.2f"),
    ("flight_alt_min_m", "离地最低（m）", "%.3f"),
    ("flight_alt_max_m", "离地最高（m）", "%.3f"),
    ("flight_min_battery", "电量最低", "%.4f"),
    ("flight_speed_clamps", "相机速度被钳住的物理步", "%s"),
    ("flight_turn_clamps", "相机转向被钳住的物理步", "%s"),
    ("pose_delta_p50_deg", "上屏的帧到玩家相机的转角 p50（°）", "%.2f"),
    ("pose_delta_p95_deg", "上屏的帧到玩家相机的转角 p95（°）", "%.2f"),
    ("pose_delta_max_deg", "上屏的帧到玩家相机的转角 最大（°）", "%.2f"),
    ("warp_beats", "重投影的拍", "%d"),
    ("warp_clamped_beats", "重投影钳到上限的拍", "%d"),
    ("underruns", "欠载", "%s"),
    ("repeats", "欠载重复", "%s"),
    ("drone_end_alt_m", "结束时离地（m）", "%.3f"),
)


def main() -> int:
    args = sys.argv[1:]
    root = Path(args[0])
    json_path = None
    if len(args) >= 3 and args[1] == "--json":
        json_path = Path(args[2])
    results = [analyze(run) for run in sorted(p for p in root.iterdir() if (p / "client_frames.csv").exists())]
    results = [r for r in results if r["frames"] > 0]
    if json_path:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
    names = [r["run"] for r in results]
    print(" | ".join(["量"] + names))
    print("|" + "---|" * (len(names) + 1))
    for key, label, fmt in ROWS:
        cells = []
        for r in results:
            value = r.get(key)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                cells.append("—")
            elif fmt == "%s":
                cells.append(str(value))
            else:
                cells.append(fmt % value)
        print(" | ".join([label] + cells))
    print()
    for r in results:
        state = "可用" if r["usable"] else "**帧率不到 55，机器不空，这一遍的缓冲和重投影的读数不能用**"
        print(f"{r['run']}：{state}；构建 {r.get('client_build')}；{r['frames']} 拍；物理时间到 {r['flight_t_end_s']:.2f} 秒；"
              f"机体最后在 ({r['drone_end_x_m']:.2f}, {r['drone_end_y_m']:.2f}) 米")
    return 0


if __name__ == "__main__":
    sys.exit(main())
