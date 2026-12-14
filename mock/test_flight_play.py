"""Flying end to end with --fly (C17).

renderer/build/penelopeia_renderer runs headless against a MockServer in this process with --fly and the scripted
flight, and the CSV has to show:

  poses    --fly implies --poses: the reprojection line says it is on and the frame poses come back
  takeoff  the drone starts one metre above the ground in front of the chase camera, then speeds up on the
           accelerate leg of the script
  envelope beat by beat the chase camera moves at most 4 u/s and turns at most 45 deg/s (11.25 deg per 0.25 s),
           counted on the physics clock flight_t; cam_speed_u never passes 4
  reset    --script-reset is a new takeoff mid-air: the drone is back over its rest spot, the camera at the origin,
           the clamp counters at zero
  columns  client_session.csv says fly = 1 with the flight summary; without --fly the flight columns are blank
           and fly = 0
  args     --script-flight without --fly is refused before anything is started

A GPU is needed, as for the other renderer tests; without the binary the tests are skipped. Standard library only.
The flying run is fourteen seconds, the walking one two.

    python3 -m unittest discover -s mock -v
"""
from __future__ import annotations

import asyncio
import csv
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent / "protocol", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mock_bridge as mock  # noqa: E402

RENDERER = _HERE.parent / "renderer" / "build" / "penelopeia_renderer"

FLIGHT_COLUMNS = (
    "flight_t", "drone_x_m", "drone_y_m", "drone_z_m", "drone_heading_deg", "drone_roll_deg", "drone_pitch_deg", "drone_tilt_deg",
    "drone_speed_mps", "drone_vspeed_mps", "drone_alt_m", "drone_on_ground", "drone_throttle", "drone_hover_throttle",
    "drone_volts", "drone_battery", "wind_x_mps", "wind_y_mps", "cam_speed_u", "cam_lag_m", "cam_speed_clamps",
    "cam_turn_clamps",
)
SESSION_FLIGHT_COLUMNS = (
    "fly", "flight_mode", "meters_per_u", "wind", "flight_top_speed_mps", "flight_max_speed_mps", "flight_path_m",
    "flight_alt_min_m", "flight_alt_max_m", "flight_min_battery", "flight_max_cam_speed_u", "flight_max_cam_lag_m",
    "flight_speed_clamps", "flight_turn_clamps",
)
FLY_SECONDS = 14.0
RESET_SECONDS = 10.0


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def at_time(row: dict[str, str], origin: dict[str, str]) -> float:
    """Seconds from the origin row's submit time."""
    return (int(row["t_submit_ns"]) - int(origin["t_submit_ns"])) / 1e9


class FlyTests(unittest.IsolatedAsyncioTestCase):
    async def run_renderer(self, *args: str, cap: float = 40.0):
        """Start a mock, run the renderer once.

        Returns (return code, stdout+stderr, the CSV files as dicts of lists, and for each file the number of fields
        in its header, its shortest row and its longest row). The metrics directory is deleted afterwards, so read
        what you need before returning."""
        if not RENDERER.exists():
            if os.environ.get("PENELOPEIA_REQUIRE_BINARY"):
                self.fail(f"{RENDERER} 不存在：渲染器没有构建")
            self.skipTest("渲染器没有构建：先按 AGENTS.md 里的命令构建它")
        server = mock.MockServer(mock.Config())
        port = await server.start(port=0)
        with tempfile.TemporaryDirectory() as tmp:
            proc = await asyncio.create_subprocess_exec(
                str(RENDERER), "--port", str(port, ), "--headless", "--window", "832x464", "--buffer-ms", "750",
                "--metrics-dir", tmp, *args,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                out, err = await asyncio.wait_for(proc.communicate(), cap)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                self.fail(f"渲染器 {cap} 秒还没有退出")
            finally:
                await server.stop()
            files, widths = {}, {}
            for name in ("client_frames.csv", "client_session.csv"):
                if (Path(tmp) / name).exists():
                    with open(Path(tmp) / name, newline="") as f:
                        files[name] = list(csv.DictReader(f))
                    with open(Path(tmp) / name, newline="") as f:
                        counts = [len(r) for r in csv.reader(f)]
                    widths[name] = (counts[0], min(counts[1:]), max(counts[1:]))
        return proc.returncode, (out + err).decode(), files, widths

    async def test_fly(self):
        code, out, files, widths = await self.run_renderer(
            "--fly", "--script-flight", "--script-reset", str(RESET_SECONDS), "--duration-s", str(FLY_SECONDS))
        self.assertEqual(code, 0, out)
        self.assertIn("离屏：832 x 464", out)
        self.assertIn("飞行：角度模式", out)
        self.assertIn("重投影：开", out, "--fly 隐含 --poses")
        self.assertIn("飞行：角度模式，尺度 0.90 米每 u", out)

        frames = [r for r in files["client_frames.csv"] if r["t_submit_ns"]]
        # 不看帧率：机器被占着时渲染器只有 20 帧/秒，飞行按物理步推进，轨迹不随帧率变
        self.assertGreater(len(frames), 150, "14 秒的拍数")
        first = next(i for i, r in enumerate(frames) if r["frame_id"])
        rows = frames[first:]
        for name in FLIGHT_COLUMNS:
            self.assertTrue(all(r[name] != "" for r in rows), f"{name} 在飞的拍上都有值")
        # 每行的列数和表头一样：帧的位姿未知时（连上以后的第一个 chunk）留空，不是少写
        self.assertEqual(widths["client_frames.csv"][1:], (widths["client_frames.csv"][0],) * 2)
        # 位姿回显：第一个 chunk 没有回显（它在客户端发出第一条带位姿的 CONTROL 之前就开始生成了），之后都有
        self.assertTrue(all(r["frame_yaw_deg"] == "" for r in rows if at_time(r, rows[0]) < 0.7))
        self.assertTrue(all(r["frame_yaw_deg"] != "" for r in rows if 1.0 <= at_time(r, rows[0]) <= 9.5))

        clock0 = int(rows[0]["t_submit_ns"])

        def at(row):
            return (int(row["t_submit_ns"]) - clock0) / 1e9

        # 起飞：机体在追尾相机前方 2.2 米、下方 0.6 米，离地 1 米；相机在原点
        start = rows[0]
        self.assertAlmostEqual(float(start["drone_x_m"]), 2.2, delta=0.02)
        self.assertAlmostEqual(float(start["drone_z_m"]), -0.6, delta=0.02)
        self.assertAlmostEqual(float(start["drone_alt_m"]), 1.0, delta=0.02)
        self.assertAlmostEqual(float(start["cam_x"]), 0.0, delta=1e-3)
        self.assertAlmostEqual(float(start["cam_z"]), 0.0, delta=1e-3)

        # 重新起飞（--script-reset）：flight_t 归零，所以物理时钟倒退的那一拍就是它。不能按提交时刻找，也不能按位移找：
        # 机器卡住时提交时刻一拍隔一百多毫秒，极速下一拍正好挪 1 u
        reset_index = next(i for i in range(1, len(rows))
                           if float(rows[i]["flight_t"]) < float(rows[i - 1]["flight_t"]))
        self.assertTrue(all(float(b["flight_t"]) >= float(a["flight_t"])
                            for i, (a, b) in enumerate(zip(rows, rows[1:])) if i != reset_index - 1),
                        "除重新起飞以外物理时钟不倒退")
        reset_at = at_time(rows[reset_index], rows[0])
        self.assertGreaterEqual(reset_at, RESET_SECONDS)

        # 包线：每一拍相机的速度和转向，按物理时间 flight_t 算。提交时刻是在等 fence 之后取的、位姿是这一拍开头的，
        # 机器被占着时两者错开，用它算速度会失真
        max_speed, max_turn = 0.0, 0.0
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            dt = float(b["flight_t"]) - float(a["flight_t"])
            if i == reset_index - 1 or dt <= 0.0:
                continue
            move = math.dist((float(a["cam_x"]), float(a["cam_y"]), float(a["cam_z"])),
                             (float(b["cam_x"]), float(b["cam_y"]), float(b["cam_z"])))
            # CSV 只有 6 位有效数字，位置到几十 u 时一格是 1e-4 u
            max_speed = max(max_speed, move / dt)
            turn = math.hypot(wrap180(float(b["cam_yaw_deg"]) - float(a["cam_yaw_deg"])),
                              float(b["cam_pitch_deg"]) - float(a["cam_pitch_deg"]))
            max_turn = max(max_turn, turn / dt)
        self.assertLessEqual(max_speed, 4.0 + 0.05, f"相机的速度 {max_speed:.3f} u/s")
        self.assertLessEqual(max_turn, 45.0 + 0.5, f"相机的转向 {max_turn:.2f} °/s")
        self.assertLessEqual(max(float(r["cam_speed_u"]) for r in rows), 4.0 + 1e-3, "cam_speed_u 不超 4")
        self.assertLess(max_speed, 4.0, "没有一直顶在上限上")

        # 脚本：2 到 7 秒加速，机体快起来，也飞离了出发点
        before = rows[:reset_index]
        by_time = [at_time(r, rows[0]) for r in before]
        accelerating = [float(r["drone_speed_mps"]) for t, r in zip(by_time, before) if 4.0 < t < 7.0]
        self.assertGreater(max(accelerating), 1.0, "加速段里机体快起来")
        moved = max(math.hypot(float(r["drone_x_m"]) - 2.2, float(r["drone_y_m"])) for r in before)
        self.assertGreater(moved, 3.0, "重新起飞以前飞离了出发点")
        altitude = [float(r["drone_alt_m"]) for r in before]
        self.assertGreater(min(altitude), 0.0, "没有掉到地上")
        self.assertLess(max(altitude), 6.0, "没有飘高")

        # 重新起飞以后：机体回到出发的位置、离地 1 米，相机在原点，钳制的计数清零
        after = rows[reset_index]
        self.assertAlmostEqual(float(after["cam_x"]), 0.0, delta=0.05)
        self.assertAlmostEqual(float(after["cam_z"]), 0.0, delta=0.05)
        self.assertEqual(int(after["cam_speed_clamps"]), 0)
        self.assertEqual(int(after["cam_turn_clamps"]), 0)
        self.assertAlmostEqual(float(after["drone_x_m"]), 2.2, delta=0.05)
        self.assertAlmostEqual(float(after["drone_alt_m"]), 1.0, delta=0.05)
        later = next(r for r in rows[reset_index:] if float(r["flight_t"]) >= 0.05)
        self.assertLess(math.dist((float(later["cam_x"]), float(later["cam_y"]), float(later["cam_z"])), (0, 0, 0)), 0.05,
                        "重新起飞 0.05 秒以后相机还在原点")
        self.assertLess(float(later["drone_alt_m"]), 1.05)
        self.assertGreater(float(later["drone_alt_m"]), 0.8)

        # 会话
        session = files["client_session.csv"][0]
        for name in SESSION_FLIGHT_COLUMNS:
            self.assertIn(name, session)
        self.assertEqual(session["fly"], "1")
        self.assertEqual(session["flight_mode"], "angle")
        self.assertEqual(session["meters_per_u"], "0.900")
        self.assertEqual(session["wind"], "1")
        self.assertGreater(float(session["flight_path_m"]), 5.0)
        self.assertLessEqual(float(session["flight_max_cam_speed_u"]), 4.0 + 1e-3)
        self.assertIn("追尾相机：最快", out)

    async def test_walk_has_blank_flight_columns(self):
        code, out, files, widths = await self.run_renderer("--poses", "--duration-s", "2", cap=20.0)
        self.assertEqual(code, 0, out)
        self.assertNotIn("飞行：", out)
        session = files["client_session.csv"][0]
        self.assertEqual(session["fly"], "0")
        self.assertTrue(all(session[name] == "" for name in SESSION_FLIGHT_COLUMNS[1:]), "不在飞：汇总留空")
        frames = [r for r in files["client_frames.csv"] if r["t_submit_ns"]]
        self.assertTrue(all(r[name] == "" for r in frames for name in FLIGHT_COLUMNS), "不在飞：每拍留空")
        self.assertEqual(widths["client_frames.csv"][1:], (widths["client_frames.csv"][0],) * 2, "每行的列数和表头一样")
        self.assertEqual(widths["client_session.csv"][1:], (widths["client_session.csv"][0],) * 2)
        self.assertEqual(len(FLIGHT_COLUMNS), 22)
        self.assertEqual(widths["client_frames.csv"][0], 37 + len(FLIGHT_COLUMNS))

    async def test_script_flight_needs_fly(self):
        if not RENDERER.exists():
            self.skipTest("渲染器没有构建")
        proc = await asyncio.create_subprocess_exec(
            str(RENDERER), "--script-flight", "--host", "127.0.0.1", "--port", "1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(proc.communicate(), 10)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("要配 --fly", (out + err).decode())


if __name__ == "__main__":
    unittest.main()
