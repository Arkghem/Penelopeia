#!/usr/bin/env python3
"""核对一次运行的 client_frames.csv 和 client_session.csv 里重投影的列，并打出摘要。

usage: check_run.py [--max-deg 上限] [--no-warp] 运行目录 [运行目录 ...]

对每个目录核对，有一条不相符就以 1 退出：
  1. warped 是 1 的行都有帧的位姿，pose_delta_deg 不小于 0.01 度（不到这个差角不做重投影）；
  2. 没被钳制时 warp_applied_deg 等于 pose_delta_deg；被钳制时 warp_clamped 是 1，给了 --max-deg 的话
     warp_applied_deg 等于上限；
  3. warped 是 0 的行 warp_applied_deg 和 warp_clamped 都是 0；没给 --no-warp 时，这些行的差角不到 0.01 度；
  4. 量到了 GPU 时间的行里（gpu_frame_ms 有数），gpu_warp_ms 恰好在 warped 是 1 的行上有数。
再打出每个运行的时间线：转向从几秒开始、到几秒到终点，重投影从几秒起、共几拍，带新位姿的帧几秒上屏
（都以 client_frames.csv 第一行的上屏时刻为 0）。
"""
import csv
import sys

CLAMP_TOLERANCE = 1e-3      # 钳制之后的旋转是 angleAxis 生成的，再量回来差 10⁻⁶ 度是正常的


def num(row, key):
    return float(row[key]) if row[key] != "" else None


def look_of(row):
    return (num(row, "cam_yaw_deg") or 0.0, num(row, "cam_pitch_deg") or 0.0)


def turn_timeline(rows):
    """转向、重投影、帧跟上来的时刻，都以第一行的上屏时刻为 0。没有转过相机时返回 None。
    转向的终点是第一个“再过 30 拍（0.5 秒）朝向也没变”的拍；帧跟上来的时刻是终点之后第一个位姿差不到
    0.01 度（不用再转）的拍。"""
    t0 = int(rows[0]["t_submit_ns"])
    t = lambda r: (int(r["t_submit_ns"]) - t0) / 1e9      # noqa: E731
    moved = next((i for i, r in enumerate(rows) if look_of(r) != look_of(rows[0])), None)
    if moved is None:
        return None
    end = next((i for i in range(moved, len(rows) - 30) if look_of(rows[i]) == look_of(rows[i + 30])), None)
    if end is None:
        return None
    warped = [i for i, r in enumerate(rows) if r["warped"] == "1"]
    caught = next((i for i in range(end, len(rows))
                   if rows[i]["frame_yaw_deg"] != "" and num(rows[i], "pose_delta_deg") < 0.01), None)
    return dict(start=t(rows[moved]), end=t(rows[end]), look=look_of(rows[end]),
                first_warp=t(rows[warped[0]]) if warped else None, last_warp=t(rows[warped[-1]]) if warped else None,
                warped=len(warped), caught=t(rows[caught]) if caught is not None else None)


def check(directory, max_deg, no_warp):
    rows = list(csv.DictReader(open(f"{directory}/client_frames.csv")))
    session = next(csv.DictReader(open(f"{directory}/client_session.csv")))
    bad = []
    warped = [r for r in rows if r["warped"] == "1"]
    clamped = [r for r in warped if r["warp_clamped"] == "1"]
    for r in rows:
        delta, applied = num(r, "pose_delta_deg"), num(r, "warp_applied_deg")
        if r["warped"] == "1":
            if no_warp:
                bad.append(("用了 --no-warp，却有重投影的拍", r))
            if delta is None:
                bad.append(("重投影了，可是没有帧的位姿", r))
            elif delta < 0.01:
                bad.append(("差角不到 0.01 度却重投影了", r))
            elif r["warp_clamped"] == "1":
                if max_deg is not None and abs(applied - max_deg) > CLAMP_TOLERANCE:
                    bad.append(("钳制之后的角度不是上限", r))
                if delta <= applied:
                    bad.append(("被钳制了，可是要转的角度不比上限大", r))
            elif abs(applied - delta) > 1e-9:
                bad.append(("没钳制，转的角度不等于差角", r))
        else:
            if applied != 0.0 or r["warp_clamped"] != "0":
                bad.append(("没重投影，warp_applied_deg 或 warp_clamped 不是 0", r))
            if not no_warp and delta is not None and delta >= 0.01:
                bad.append(("差角不小于 0.01 度，却没有重投影", r))
        if num(r, "gpu_frame_ms") is not None and (num(r, "gpu_warp_ms") is not None) != (r["warped"] == "1"):
            bad.append(("gpu_warp_ms 有没有数和 warped 对不上", r))
    yaw = [num(r, "cam_yaw_deg") for r in rows]
    pitch = [num(r, "cam_pitch_deg") for r in rows]
    applied = [num(r, "warp_applied_deg") for r in warped]
    no_pose = sorted({int(r["chunk"]) for r in rows if r["frame_yaw_deg"] == ""})
    print(f"{directory}")
    print(f"  {len(rows)} 行，其中重投影 {len(warped)} 行、钳到上限 {len(clamped)} 行；"
          f"没有帧位姿的行只属于 chunk {no_pose}")
    print(f"  玩家相机：偏航 {min(yaw):.3f} 到 {max(yaw):.3f} 度，最后 {yaw[-1]:.3f}；"
          f"俯仰 {min(pitch):.3f} 到 {max(pitch):.3f}，最后 {pitch[-1]:.3f}")
    if applied:
        print(f"  转过的角度：{min(applied):.3f} 到 {max(applied):.3f} 度")
    print(f"  会话：{float(session['duration_s']):.1f} 秒，{float(session['fps_mean']):.1f} 帧/秒，"
          f"欠载 {session['underruns']}，重投影 {session['warped_frames']} 拍，"
          f"GPU 重投影 p50 {session['gpu_warp_ms_p50'] or '（这个运行时量不了）'} 毫秒")
    tl = turn_timeline(rows)
    if tl:
        print(f"  转向：{tl['start']:.3f} 秒开始，{tl['end']:.3f} 秒到终点（偏航 {tl['look'][0]:.3f}，俯仰 {tl['look'][1]:.3f}）"
              "〔以第一行的上屏时刻为 0〕")
        if tl["first_warp"] is not None:
            print(f"  重投影：{tl['first_warp']:.3f} 秒起，到 {tl['last_warp']:.3f} 秒，共 {tl['warped']} 拍；"
                  f"转向开始后 {1000 * (tl['first_warp'] - tl['start']):.0f} 毫秒画面跟上")
        else:
            print("  重投影：没有")
        if tl["caught"] is not None:
            print(f"  新位姿的帧上屏、不再要转：{tl['caught']:.3f} 秒，转向到终点后 {tl['caught'] - tl['end']:.3f} 秒")
    for what, r in bad[:5]:
        print(f"  ✗ {what}：chunk {r['chunk']} idx {r['idx']} warped {r['warped']} "
              f"pose_delta {r['pose_delta_deg']} applied {r['warp_applied_deg']} clamped {r['warp_clamped']}")
    if len(bad) > 5:
        print(f"  ……一共 {len(bad)} 行不相符")
    return not bad


def main():
    args = sys.argv[1:]
    max_deg, no_warp = None, False
    while args and args[0].startswith("--"):
        if args[0] == "--max-deg":
            max_deg = float(args[1])
            args = args[2:]
        elif args[0] == "--no-warp":
            no_warp = True
            args = args[1:]
        else:
            sys.exit(f"不认识的参数 {args[0]}")
    ok = all([check(d, max_deg, no_warp) for d in args])
    print("全部相符" if ok else "有不相符的行")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
