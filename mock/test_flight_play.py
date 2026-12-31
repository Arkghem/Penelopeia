"""Flying end to end with --fly (C17).

renderer/build/penelopeia_renderer runs headless against a MockServer in this process with --fly and the scripted
flight, and the CSV has to show:

  poses    --fly implies --poses: the reprojection line says it is on and the frame poses come back
  takeoff  the drone starts one metre above the ground in front of the chase camera, then speeds up on the
           accelerate leg of the script
  envelope beat by beat the chase camera moves at most 4 u/s and turns at most 45 deg/s (11.25 deg per 0.25 s),
           counted on the physics clock flight_t; cam_speed_u never passes 4
  reset    --script-reset is a new takeoff mid-air: the drone is back over its rest spot, the camera at the origin,
           the clamp counters at zero, and the script starts over (the first two seconds are a hover, so the body
           stays level at the hover throttle after the reset as at the first takeoff)
  columns  client_session.csv says fly = 1 with the flight summary; without --fly the flight columns are blank
           and fly = 0
  args     --script-flight without --fly is refused before anything is started
  drone    with --drone (C18) the model is drawn where the flight puts the body: a cube built here, black with a
           magenta emissive, hovering at the rest spot, covers exactly the pixels a pinhole camera at the chase
           camera's position projects it to (its near face and, seen from above, its top). client_session.csv names
           the model, the frames have the scene pass's GPU time (blank where the runtime has no timestamps).
           --drone without --fly is refused
  motion   with the post chain on (C20 second half) motion blur is on too (--no-motion-blur off, --no-post off,
           --shutter-deg 0 off): a beat where nothing moves is byte-identical with it off; the frames carry
           gpu_motion_ms where the GPU time was read; bad values and values without the effect on are refused
  clock    --flight-fixed-step (offscreen scripted flight only) advances the physics by exactly one beat per beat:
           the physics clock at a given beat after the first neural frame is the same in two runs
  dumpab   --dump-ab-no-motion-blur saves every dumped beat twice in one run, as presented and with the motion blur
           off (beat_NNNNNN_off.png); with nothing moving the two are byte-identical, and the flag needs --dump-beats
  dissolve with --drone (C21) the dissolve noise is on by default (strength 0.5) and client_session.csv records the
           strength; --dissolve 0 switches it off; the parameters and the A/B flag are refused without what they need.
           --dump-ab-no-dissolve saves every dumped beat twice in one run, as presented and with the dissolve off:
           hovering, the two differ and every changed pixel lies next to the body. --dump-ab-no-drone adds a third
           image per beat drawn without the body (beat_NNNNNN_bg.png): the background the body sits on
  props    with --drone and no path (C18b) the default model is assets/drone/inspire2.glb at 0.70 m; when the file
           is missing the renderer refuses to start and says how to get it. In a model whose parts hang under a node
           named like a propeller and centred on it (the pivot), those parts turn with the motor the pivot maps to,
           by its position, and the log lists the pivots; --no-model-props goes back to the generated blades.
           --no-props and --no-model-props together are refused
  reset    from a new takeoff until the new rollout's first frame comes up (about a second) the frames on screen
           still belong to the old rollout; the body, already back in front of the chase camera, has to be drawn
           in that rollout's base, i.e. still at the hover spot on screen (beats dumped, three of them read)

A GPU is needed, as for the other renderer tests; without the binary the tests are skipped. Standard library only.
The flying run is fourteen seconds, the walking one two, the drone ones a second or two.

    python3 -m unittest discover -s mock -v
"""
from __future__ import annotations

import asyncio
import csv
import json
import math
import os
import sys
import struct
import tempfile
import unittest
from pathlib import Path
import zlib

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
SCENE_COLUMN = "gpu_scene_ms"        # client_frames.csv 倒数第九列：场景通道在 GPU 上的时间，只在开着无人机的拍上有
SESSION_SCENE_COLUMNS = ("drone_model", "gpu_scene_ms_p50")
# 末尾八列（C19）：从画面解算的光照，开着无人机、没有 --no-image-light 时每拍都有（解算还没完的头一两拍留空）
LIGHT_COLUMNS = ("light_env_lum", "light_env1_lum", "light_sun_x", "light_sun_y", "light_sun_z", "light_sun_lum",
                 "light_conc", "light_ms")
SESSION_LIGHT_COLUMNS = ("light_source", "light_ms_p50")
# 末尾一列（C20）：泛光的 7 个通道在 GPU 上的时间，只在开着后处理、量到时间的拍上有；会话记后处理开没开
POST_COLUMNS = ("gpu_bloom_ms",)
SESSION_POST_COLUMNS = ("post", "gpu_bloom_ms_p50")
MOTION_COLUMNS = ("gpu_motion_ms",)          # C20 的后半：动态模糊的通道，只在开着又量到时间的拍上有
SESSION_MOTION_COLUMNS = ("motion_blur", "gpu_motion_ms_p50")
# 湖的内参（camera/Reproject.h），假桥接的 HELLO 不带内参，渲染器用的就是这一组
LAKE_INTRINSICS = (415.53, 401.85, 415.7778, 231.7867)   # fx, fy, cx, cy


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def at_time(row: dict[str, str], origin: dict[str, str]) -> float:
    """Seconds from the origin row's submit time."""
    return (int(row["t_submit_ns"]) - int(origin["t_submit_ns"])) / 1e9


def build_cube_glb(path: Path) -> None:
    """A glTF binary: one cube from -1 to 1 around the origin, twelve triangles, one material. Black, dielectric and
    fully rough, so the Cook-Torrance part adds a few codes of white at most; the emissive factor is magenta, so
    every pixel of it comes out magenta whatever the lighting. No textures, no tangents: the importer must do
    without them, as a real model without a normal map does."""
    faces = (((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
             ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
             ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (0, 0, -1), (1, 0, 0)))
    positions, normals, indices = [], [], []
    for n, t, b in faces:                 # t x b = n, so the four corners go anticlockwise seen from outside
        for st, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            positions.append(tuple(n[i] + st * t[i] + sb * b[i] for i in range(3)))
            normals.append(n)
        k = len(positions) - 4
        indices += (k, k + 1, k + 2, k, k + 2, k + 3)
    views = [(0, 288), (288, 288), (576, 72)]
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "cube"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
        "materials": [{"name": "magenta", "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0.0,
                                                                   "roughnessFactor": 1.0},
                       "emissiveFactor": [1.0, 0.0, 1.0]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 24, "type": "VEC3",
                       "min": [-1, -1, -1], "max": [1, 1, 1]},
                      {"bufferView": 1, "componentType": 5126, "count": 24, "type": "VEC3"},
                      {"bufferView": 2, "componentType": 5123, "count": 36, "type": "SCALAR"}],
        "bufferViews": [{"buffer": 0, "byteOffset": off, "byteLength": size, "target": target}
                        for (off, size), target in zip(views, (34962, 34962, 34963))],
        "buffers": [{"byteLength": 648}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode() + b" " * (-len(json.dumps(doc, separators=(",", ":"))) % 4)
    blob = (struct.pack("<72f", *[c for p in positions for c in p]) + struct.pack("<72f", *[c for n in normals for c in n])
            + struct.pack("<36H", *indices))
    assert len(blob) == 648
    glb = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<I4s", len(js), b"JSON") + js \
        + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    path.write_bytes(glb)


def build_pivot_glb(path: Path, pivot: str = "prop_test") -> None:
    """A glTF binary with a node hierarchy, for the model's own propellers (C18b): a magenta cube as the body (node 0,
    "body"), and a pivot node without a mesh (node 1, named `pivot`, 1.5 to the model's left and 0.5 ahead of the
    origin) with the same cube for its blade (node 2, "blade", centred on the pivot). A node whose name has "prop" and
    whose mesh is centred on its origin is a propeller pivot, so the blade turns about node 1 and lands in the
    front-left corner: motor 3."""
    cube = path.with_name("cube_magenta.glb")
    build_cube_glb(cube)
    glb = cube.read_bytes()
    json_len = struct.unpack("<I", glb[12:16])[0]
    doc = json.loads(glb[20:20 + json_len])
    blob = glb[20 + json_len + 8:]
    doc["scenes"] = [{"nodes": [0, 1]}]
    doc["nodes"] = [{"mesh": 0, "name": "body"},
                    {"name": pivot, "translation": [1.5, 0.0, 0.5], "children": [2]},
                    {"mesh": 0, "name": "blade"}]
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
                     + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def png_pixels(data: bytes) -> tuple[int, int, list[bytes]]:
    """An 8-bit RGBA, non-interlaced PNG as (width, height, one RGBA row per line), the filters undone."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "不是 PNG"
    idat, pos, header = bytearray(), 8, None
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
        pos += 12 + length
    width, height, depth, colour, _, _, interlace = header
    assert (depth, colour, interlace) == (8, 6, 0), header
    raw = zlib.decompress(bytes(idat))
    stride = width * 4
    assert len(raw) == (stride + 1) * height
    rows, prev, pos = [], bytearray(stride), 0
    for _ in range(height):
        kind, line, pos = raw[pos], bytearray(raw[pos + 1:pos + 1 + stride]), pos + 1 + stride
        for i in range(stride):
            a = line[i - 4] if i >= 4 else 0
            b = prev[i]
            if kind == 1:
                line[i] = (line[i] + a) & 255
            elif kind == 2:
                line[i] = (line[i] + b) & 255
            elif kind == 3:
                line[i] = (line[i] + ((a + b) >> 1)) & 255
            elif kind == 4:
                c = prev[i - 4] if i >= 4 else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
            else:
                assert kind == 0, kind
        rows.append(bytes(line))
        prev = line
    return width, height, rows


def hover_box() -> tuple[tuple[float, float, float, float], float]:
    """Where the cube at the rest spot lands on an 832x464 target, and how many pixels it covers.

    The body is 2.2 m in front of the chase camera and 0.6 m below it, seen from above, so its near face and its
    top are visible. The cube is fitted to 0.30 m, so the near face is (2.2 - 0.15) / 0.9 u from the camera and the
    top's far edge (2.2 + 0.15) / 0.9 u. Pinhole, (u, v) = (cx + fx*x/z, cy + fy*y/z), y down.
    Returns ((left, right, top, bottom), area)."""
    fx, fy, cx, cy = LAKE_INTRINSICS
    half, near, far, centre_y = 0.15 / 0.9, (2.2 - 0.15) / 0.9, (2.2 + 0.15) / 0.9, 0.6 / 0.9
    width_near, width_far = fx * 2 * half / near, fx * 2 * half / far
    join, top = cy + fy * (centre_y - half) / near, cy + fy * (centre_y - half) / far
    box = (cx - width_near / 2, cx + width_near / 2, top, cy + fy * (centre_y + half) / near)
    return box, width_near * fy * 2 * half / near + (join - top) * (width_near + width_far) / 2   # near face + top's trapezoid


def magenta_bbox(pixels: list[bytes]) -> tuple[int, int, int, int, int]:
    """(left, right + 1, top, bottom + 1, count) of the magenta pixels (the cube's emissive; the test card's purple
    is 150, 70, 190, so nothing else matches). 判据是 min(r,b) > 180 且 |r−b| ≤ 15 且 min(r,b) − g > 40：立方体自发光是洋
    红（r≈b、g≈0、亮度在色调映射后仍 ≥235，溶解颗粒 0.12 时最暗 ~214），C19/C22 的解算光照往上面叠白光（朝上的面
    实测 g 到 85 以上），C20 的色调映射在亮场景压高光会把 r、b 压到 240 以下——所以不能用 r、b 的绝对门槛，要靠
    "够亮、r、b 相等、都远高于 g"这三个洋红的特征；测试卡的紫色亮度只有 ~110、|r−b|=40，近白像素 min(r,b)−g≈1，
    都被排除（2026-12-30，见 data/metrics/2026-12-30_B10_linux/RESULTS.md §5）。"""
    xs, ys = [], []
    for y in range(len(pixels)):
        row = pixels[y]
        for x in range(len(row) // 4):
            r, g, b = row[4 * x], row[4 * x + 1], row[4 * x + 2]
            if min(r, b) > 180 and abs(r - b) <= 15 and min(r, b) - g > 40:
                xs.append(x)
                ys.append(y)
    return (min(xs), max(xs) + 1, min(ys), max(ys) + 1, len(xs)) if xs else (0, 0, 0, 0, 0)


class FlyTests(unittest.IsolatedAsyncioTestCase):
    async def run_renderer(self, *args: str, cap: float = 40.0, config: mock.Config | None = None, cwd: Path | None = None):
        """Start a mock, run the renderer once (in cwd, or where the tests run from).

        Returns (return code, stdout+stderr, the CSV files as dicts of lists, and for each file the number of fields
        in its header, its shortest row and its longest row). The metrics directory is deleted afterwards, so read
        what you need before returning."""
        if not RENDERER.exists():
            if os.environ.get("PENELOPEIA_REQUIRE_BINARY"):
                self.fail(f"{RENDERER} 不存在：渲染器没有构建")
            self.skipTest("渲染器没有构建：先按 AGENTS.md 里的命令构建它")
        server = mock.MockServer(config or mock.Config())
        port = await server.start(port=0)
        with tempfile.TemporaryDirectory() as tmp:
            proc = await asyncio.create_subprocess_exec(
                str(RENDERER), "--port", str(port, ), "--headless", "--window", "832x464", "--buffer-ms", "750",
                "--metrics-dir", tmp, *args,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=None if cwd is None else str(cwd))
            try:
                out, err = await asyncio.wait_for(proc.communicate(), cap)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                self.fail(f"渲染器 {cap} 秒还没有退出")
            finally:
                await server.stop()
            files, widths = {}, {}
            for name in ("client_frames.csv", "client_session.csv", "client_acks.csv"):
                if (Path(tmp) / name).exists():
                    with open(Path(tmp) / name, newline="") as f:
                        files[name] = list(csv.DictReader(f))
                    with open(Path(tmp) / name, newline="") as f:
                        counts = [len(r) for r in csv.reader(f)]
                    body = counts[1:]
                    # B3b 起步晚（第一帧 3 秒上下才上屏）：duration 太短的运行一行正文都没有
                    widths[name] = (counts[0], min(body) if body else counts[0], max(body) if body else counts[0])
        return proc.returncode, (out + err).decode(), files, widths

    async def test_fly(self):
        # B3b：重新起飞的第二段（重开 → 画面黑 2 秒上下 → 新一轮首帧）要 12 秒上下才回来，14 秒太短
        code, out, files, widths = await self.run_renderer(
            "--fly", "--script-flight", "--script-reset", str(RESET_SECONDS), "--duration-s", "18")
        self.assertEqual(code, 0, out)
        self.assertIn("离屏：832 x 464", out)
        self.assertIn("飞行：角度模式", out)
        self.assertIn("重投影：开", out, "--fly 隐含 --poses")
        self.assertIn("飞行：角度模式，尺度 0.90 米每 u", out)

        frames = [r for r in files["client_frames.csv"] if r["t_submit_ns"]]
        # 不看帧率：机器被占着时渲染器只有 20 帧/秒，飞行按物理步推进，轨迹不随帧率变
        self.assertGreater(len(frames), 150, "18 秒的拍数")
        first = next(i for i, r in enumerate(frames) if r["frame_id"])
        rows = frames[first:]
        for name in FLIGHT_COLUMNS:
            self.assertTrue(all(r[name] != "" for r in rows), f"{name} 在飞的拍上都有值")
        # 每行的列数和表头一样：帧的位姿未知时（连上以后的第一个 chunk）留空，不是少写
        self.assertEqual(widths["client_frames.csv"][1:], (widths["client_frames.csv"][0],) * 2)
        # 位姿回显（B3b 以后）：没有回显的那一块（客户端发出第一条带位姿的 CONTROL 以前就开始生成的剩块）
        # 被丢掉、从不上屏，上屏的每一拍都带回显——新一轮首块的回显是重开那条 CONTROL 的单位矩阵
        self.assertTrue(all(r["frame_yaw_deg"] != "" for r in rows), "上屏的每一拍都带回显")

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
        # 脚本从头来：头两秒是悬停，机体是平的、油门在悬停值上（没有定点悬停，开着风它会顺着风漂，位置不看）。
        # 12 月 14 日以前脚本的时钟不清，重新起飞以后照旧按巡航的杆量飞，0.13 秒机头就压到 10 度
        hovering = [r for r in rows[reset_index:] if 0.03 <= float(r["flight_t"]) <= 1.8]
        self.assertGreater(len(hovering), 20, "重新起飞以后悬停的那一段有拍")
        self.assertLess(max(abs(float(r["drone_pitch_deg"])) for r in hovering), 0.5, "悬停时机体是平的")
        self.assertLess(max(abs(float(r["drone_roll_deg"])) for r in hovering), 0.5)
        self.assertLess(max(abs(float(r["drone_throttle"]) - float(r["drone_hover_throttle"])) for r in hovering), 0.01,
                        "悬停时油门在悬停值上")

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
        code, out, files, widths = await self.run_renderer("--poses", "--duration-s", "6", cap=20.0)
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
        self.assertEqual(widths["client_frames.csv"][0],
                         37 + len(FLIGHT_COLUMNS) + 1 + len(LIGHT_COLUMNS) + len(POST_COLUMNS) + len(MOTION_COLUMNS))
        self.assertEqual(list(frames[0])[len(frames[0]) - len(LIGHT_COLUMNS) - len(POST_COLUMNS) - len(MOTION_COLUMNS) - 1],
                         SCENE_COLUMN, f"{SCENE_COLUMN} 在光照的八列、泛光的一列和动态模糊的一列前面")
        self.assertTrue(all(r[SCENE_COLUMN] == "" for r in frames), "不开无人机就没有场景通道：留空")
        for name in SESSION_SCENE_COLUMNS:
            self.assertIn(name, session)
        self.assertEqual(session["drone_model"], "")
        self.assertEqual(session["gpu_scene_ms_p50"], "")
        self.assertTrue(all(r[name] == "" for r in frames for name in LIGHT_COLUMNS), "不开无人机就没有光照的解算：留空")
        for name in SESSION_LIGHT_COLUMNS:
            self.assertIn(name, session)
        self.assertEqual(session["light_source"], "")
        self.assertEqual(session["light_ms_p50"], "")
        self.assertTrue(all(r[name] == "" for r in frames for name in POST_COLUMNS), "不开后处理就没有泛光：留空")
        for name in SESSION_POST_COLUMNS:
            self.assertIn(name, session)
        self.assertEqual(session["post"], "0")
        self.assertEqual(session["gpu_bloom_ms_p50"], "")
        self.assertIn("后处理：关", out)
        self.assertEqual(list(frames[0])[-1], MOTION_COLUMNS[0], "最后一列是 gpu_motion_ms")
        self.assertTrue(all(r[name] == "" for r in frames for name in MOTION_COLUMNS), "不开后处理就没有动态模糊：留空")
        for name in SESSION_MOTION_COLUMNS:
            self.assertIn(name, session)
        self.assertEqual(session["motion_blur"], "0")
        self.assertEqual(session["gpu_motion_ms_p50"], "")

    def timedColumns(self, out: str, rows: list[dict[str, str]], bloom: bool = True, motion: bool = True):
        """量到时间的拍上场景通道有数，泛光的列按 bloom、动态模糊的按 bloom 和 motion；没量到时间（KosmicKrisp）时 GPU 的列全留空。"""
        timed = "GPU 时间戳：支持" in out
        withGpu = [r for r in rows if r["gpu_frame_ms"]]
        self.assertEqual(bool(withGpu), timed, "支持时间戳的运行时上应有量到时间的拍")
        self.assertEqual([r[SCENE_COLUMN] != "" for r in withGpu], [timed] * len(withGpu))
        self.assertEqual([r[POST_COLUMNS[0]] != "" for r in withGpu], [timed and bloom] * len(withGpu))
        self.assertEqual([r[MOTION_COLUMNS[0]] != "" for r in withGpu], [timed and bloom and motion] * len(withGpu))
        if not bloom:
            self.assertTrue(all(r[POST_COLUMNS[0]] == "" for r in rows), "--no-post：泛光的列留空")
        if not (bloom and motion):
            self.assertTrue(all(r[MOTION_COLUMNS[0]] == "" for r in rows), "不开动态模糊：这一列留空")

    async def test_post_columns(self):
        """后处理（C20）：开着无人机时默认开（--no-post 关），不画无人机时 --post 才开；--no-tonemap 只留泛光。
        这么短的运行还没过会话的预热，汇总里的 p50 是空的（设计如此），所以看每一拍。"""
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "cube_magenta.glb"
            build_cube_glb(glb)
            code, out, files, widths = await self.run_renderer(
                "--fly", "--no-wind", "--drone", str(glb), "--no-tonemap", "--until-frame", "4", cap=30.0)
            self.assertEqual(code, 0, out)
            session = files["client_session.csv"][0]
            self.assertIn("后处理：开", out)
            self.assertIn("不做色调映射（--no-tonemap）", out)
            self.assertEqual(session["post"], "1")
            self.assertEqual(session["drone_model"], "cube_magenta.glb")
            self.assertEqual(widths["client_frames.csv"][1:], (widths["client_frames.csv"][0],) * 2, "每行的列数和表头一样")
            # KosmicKrisp 上没有时间戳，GPU 的列都留空；量到时间的拍上场景通道和泛光都有
            self.timedColumns(out, files["client_frames.csv"])

            code, out, files, widths = await self.run_renderer(
                "--fly", "--no-wind", "--drone", str(glb), "--no-post", "--until-frame", "4", cap=30.0)
            self.assertEqual(code, 0, out)
            session = files["client_session.csv"][0]
            self.assertIn("后处理：关", out)
            self.assertEqual(session["post"], "0")
            self.assertEqual(session["drone_model"], "cube_magenta.glb")
            self.timedColumns(out, files["client_frames.csv"], bloom=False)

            code, out, files, widths = await self.run_renderer("--poses", "--post", "--duration-s", "6", cap=20.0)
            self.assertEqual(code, 0, out)
            session = files["client_session.csv"][0]
            self.assertIn("后处理：开", out)
            self.assertEqual(session["post"], "1")
            self.assertEqual(session["drone_model"], "", "--post 不需要无人机")
            self.timedColumns(out, files["client_frames.csv"])

        if not RENDERER.exists():
            self.skipTest("渲染器没有构建")
        for extra, message in ((("--post", "--no-post"), "只能给一个"), (("--no-tonemap",), "要后处理开着"),
                               (("--post", "--bloom-strength", "5"), "要在 0 到 4 之间"),
                               (("--post", "--bloom-threshold", "-1"), "要在 0 到 64 之间"),
                               (("--post", "--bloom-knee", "0"), "要在 0.01 到 8 之间")):
            proc = await asyncio.create_subprocess_exec(
                str(RENDERER), "--poses", *extra, "--host", "127.0.0.1", "--port", "1",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), 10)
            self.assertEqual(proc.returncode, 2, (out + err).decode())
            self.assertIn(message, (out + err).decode())

    async def test_motion_columns(self):
        """动态模糊（C20 的后半）：后处理开着时默认开（--no-motion-blur 关，--no-post 全关，--shutter-deg 0 关）；相机和无人机
        都不动的一拍和关着逐字节相同（同一遍里按拍停的开关两张，B3b 以后跨运行的截图比不了：退出的拍随起步的
        时机变，模糊的抖动跟着拍号走）；量到时间的拍上有 gpu_motion_ms；参数不对、后处理没开就给参数都被拒。"""
        with tempfile.TemporaryDirectory() as tmp:
            dumps = [Path(tmp) / f"static_{name}" for name in ("on", "off")]
            for dump, extra in zip(dumps, ((), ("--no-motion-blur",))):
                code, out, files, widths = await self.run_renderer(
                    "--fly", "--script-flight", "--no-wind", "--no-hud", "--post", "--until-frame", "12",
                    "--dump-beats", f"12:12:{dump}", "--dump-ab-no-motion-blur",
                    "--window", "1664x928", *extra, cap=40.0)
                self.assertEqual(code, 0, out)
                session = files["client_session.csv"][0]
                self.assertEqual(session["motion_blur"], "1" if not extra else "0")
                self.assertEqual(widths["client_frames.csv"][1:], (widths["client_frames.csv"][0],) * 2, "每行的列数和表头一样")
                self.timedColumns(out, files["client_frames.csv"], motion=not extra)
                self.assertIn("动态模糊：开，快门 180 度、每个像素 8 个采样点、位移的上限 40 像素" if not extra
                              else "动态模糊：关（--no-motion-blur）", out)
            on, off = dumps[0] / "beat_000012.png", dumps[0] / "beat_000012_off.png"
            self.assertTrue(on.exists() and off.exists(), "按拍停的开关两张都在")
            self.assertEqual(on.read_bytes(), off.read_bytes(), "相机不动的一拍：开着动态模糊和关着逐字节相同")

            # --no-post 全关（画着无人机，后处理本来默认开）；--shutter-deg 0 也关
            glb = Path(tmp) / "cube_magenta.glb"
            build_cube_glb(glb)
            for base, extra, message, bloom in (
                    (("--fly", "--no-wind", "--drone", str(glb)), ("--no-post",), "后处理：关", False),
                    (("--poses", "--post"), ("--shutter-deg", "0"), "动态模糊：关（快门是 0）", True)):
                code, out, files, widths = await self.run_renderer(*base, "--duration-s", "6", *extra, cap=20.0)
                self.assertEqual(code, 0, out)
                self.assertEqual(files["client_session.csv"][0]["motion_blur"], "0")
                self.assertIn(message, out)
                self.timedColumns(out, files["client_frames.csv"], bloom=bloom, motion=False)

        if not RENDERER.exists():
            self.skipTest("渲染器没有构建")
        for extra, message in ((("--post", "--motion-samples", "0"), "要在 1 到 64 之间"),
                               (("--post", "--motion-samples", "2.5"), "要是整数"),
                               (("--post", "--motion-max-px", "-1"), "要在 0 到 1000 之间"),
                               (("--post", "--shutter-deg", "400"), "要在 0 到 360 之间"),
                               (("--motion-samples", "8",), "要动态模糊开着"),
                               (("--post", "--no-motion-blur", "--shutter-deg", "90"), "要动态模糊开着")):
            proc = await asyncio.create_subprocess_exec(
                str(RENDERER), "--poses", *extra, "--host", "127.0.0.1", "--port", "1",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), 10)
            self.assertEqual(proc.returncode, 2, (out + err).decode())
            self.assertIn(message, (out + err).decode())

    async def test_flight_fixed_step(self):
        """--flight-fixed-step：离屏的脚本飞行按拍走，每拍正好 1/60 秒。两次运行里第一个神经帧上屏以后第 N 拍的物理时钟
        相同（不加它时按墙上的钟走，随节拍器的快慢变）；要配 --script-flight。"""
        clocks = []
        for _ in range(2):
            code, out, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--flight-fixed-step", "--no-wind", "--no-hud", "--duration-s", "8", cap=20.0)
            self.assertEqual(code, 0, out)
            rows = files["client_frames.csv"]
            first = next(i for i, r in enumerate(rows) if r["frame_id"])
            self.assertGreater(len(rows), first + 121, "8 秒里第一个神经帧上屏以后不止 121 拍")
            clocks.append([float(rows[first + k]["flight_t"]) for k in (30, 60, 120)])
        self.assertEqual(clocks[0], clocks[1], "两次运行同一拍上的物理时钟相同")
        self.assertAlmostEqual(clocks[0][0] - clocks[0][1], -0.5, places=6, msg="30 拍正好半秒")
        self.assertAlmostEqual(clocks[0][1] - clocks[0][2], -1.0, places=6, msg="60 拍正好一秒")
        self.assertTrue(0.4 < clocks[0][0] < 0.6, clocks[0])

        if not RENDERER.exists():
            self.skipTest("渲染器没有构建")
        proc = await asyncio.create_subprocess_exec(
            str(RENDERER), "--fly", "--flight-fixed-step", "--host", "127.0.0.1", "--port", "1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(proc.communicate(), 10)
        self.assertEqual(proc.returncode, 2, (out + err).decode())
        self.assertIn("--flight-fixed-step 要配 --script-flight", (out + err).decode())

    async def test_dump_ab(self):
        """--dump-ab-no-motion-blur (C20 second half): every dumped beat comes out twice, once as presented and once with the
        motion blur switched off (beat_NNNNNN_off.png), from the same run, the same neural frame and the same physics state.
        With the camera and the drone still the two files are byte-identical. Without --dump-beats the flag is refused."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "beats"
            code, log, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--no-wind", "--no-hud", "--post", "--duration-s", "6", "--dump-ab-no-motion-blur",
                "--dump-beats", f"12:14:{out}", cap=20.0)
            self.assertEqual(code, 0, log)
            for beat in (12, 13, 14):
                on, off = out / f"beat_{beat:06d}.png", out / f"beat_{beat:06d}_off.png"
                self.assertTrue(on.exists() and off.exists(), (log, sorted(p.name for p in out.iterdir())))
                self.assertEqual(on.read_bytes(), off.read_bytes(), "相机不动的一拍：开着动态模糊和不做它的两张逐字节相同")
            with (out / "beats.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r["beat"], r["file"]) for r in rows],
                             [(str(b), f) for b in (12, 13, 14) for f in (f"beat_{b:06d}.png", f"beat_{b:06d}_off.png")])

        if not RENDERER.exists():
            self.skipTest("渲染器没有构建")
        proc = await asyncio.create_subprocess_exec(
            str(RENDERER), "--poses", "--dump-ab-no-motion-blur", "--host", "127.0.0.1", "--port", "1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(proc.communicate(), 10)
        self.assertEqual(proc.returncode, 2, (out + err).decode())
        self.assertIn("--dump-ab-no-motion-blur、--dump-ab-no-dissolve、--dump-ab-no-drone 要配 --dump-beats", (out + err).decode())

    async def test_dissolve_columns(self):
        """溶解噪声（C21）：开着 --drone 时默认开（强度 0.5），client_session.csv 记强度；--dissolve 0 关，走原来的片元着色器；
        --dissolve-grain、--dissolve-cell 调颗粒和噪声的格子；不画无人机时强度是 0。参数越界、颗粒和格子不配 --drone、留图的
        第二遍没有溶解可关，都被拒。"""
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "cube_magenta.glb"
            build_cube_glb(glb)
            for extra, amount, text in (
                    ((), "0.50", "溶解噪声：开，强度 0.50、颗粒 0.12、噪声的格子 5 像素"),
                    (("--dissolve", "0"), "0.00", "溶解噪声：关（--dissolve 0）"),
                    (("--dissolve", "0.8", "--dissolve-grain", "0.3", "--dissolve-cell", "3"), "0.80",
                     "溶解噪声：开，强度 0.80、颗粒 0.30、噪声的格子 3 像素")):
                code, out, files, widths = await self.run_renderer(
                    "--fly", "--script-flight", "--no-wind", "--no-hud", "--drone", str(glb), "--until-frame", "4", *extra, cap=30.0)
                self.assertEqual(code, 0, out)
                session = files["client_session.csv"][0]
                self.assertEqual(session["dissolve"], amount)
                self.assertEqual(widths["client_session.csv"][1:], (widths["client_session.csv"][0],) * 2, "每行的列数和表头一样")
                self.assertIn(text, out)
            code, out, files, widths = await self.run_renderer("--poses", "--duration-s", "6", cap=20.0)
            self.assertEqual(code, 0, out)
            self.assertEqual(files["client_session.csv"][0]["dissolve"], "0.00", "不画无人机时溶解噪声是 0")
            self.assertNotIn("溶解噪声：", out)

        if not RENDERER.exists():
            self.skipTest("渲染器没有构建")
        for extra, message in ((("--dissolve-grain", "0.2"), "--dissolve-grain、--dissolve-cell 要配 --drone"),
                               (("--dissolve-cell", "5"), "--dissolve-grain、--dissolve-cell 要配 --drone"),
                               (("--dump-beats", "1:2:/tmp/penelopeia_never_written", "--dump-ab-no-dissolve"), "--dump-ab-no-dissolve 要溶解噪声开着"),
                               (("--dump-beats", "1:2:/tmp/penelopeia_never_written", "--dump-ab-no-drone"), "--dump-ab-no-drone 要配 --drone"),
                               (("--fly", "--drone", "--dump-beats", "1:2:/tmp/penelopeia_never_written", "--dump-ab-no-dissolve",
                                 "--dissolve", "0"), "--dump-ab-no-dissolve 要溶解噪声开着"),
                               (("--fly", "--drone", "--dissolve", "1.5"), "要在 0 到 1 之间"),
                               (("--fly", "--drone", "--dissolve-grain", "-1"), "要在 0 到 1 之间"),
                               (("--fly", "--drone", "--dissolve-cell", "0"), "要在 1 到 64 之间")):
            proc = await asyncio.create_subprocess_exec(
                str(RENDERER), "--poses", *extra, "--host", "127.0.0.1", "--port", "1",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), 10)
            self.assertEqual(proc.returncode, 2, (extra, (out + err).decode()))
            self.assertIn(message, (out + err).decode())

    async def test_dump_ab_dissolve(self):
        """--dump-ab-no-dissolve (C21): every dumped beat comes out twice in one run, as presented and once with the dissolve
        noise off (beat_NNNNNN_off.png), from the same run, the same neural frame and the same physics state. Hovering,
        the two differ (the top of the cube and the blades are seen at a grazing angle and dissolve), and every changed
        pixel lies within 150 px of the undissolved cube (the blades reach about 100 px from its centre): the noise touches
        the body and nothing else."""
        with tempfile.TemporaryDirectory() as tmp:
            glb, out = Path(tmp) / "cube_magenta.glb", Path(tmp) / "beats"
            build_cube_glb(glb)
            code, log, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--no-wind", "--no-hud", "--drone", str(glb), "--duration-s", "6",
                "--dump-ab-no-dissolve", "--dump-beats", f"12:14:{out}", cap=20.0)
            self.assertEqual(code, 0, log)
            for beat in (12, 13, 14):
                on, off = out / f"beat_{beat:06d}.png", out / f"beat_{beat:06d}_off.png"
                self.assertTrue(on.exists() and off.exists(), (log, sorted(q.name for q in out.iterdir())))
                self.assertNotEqual(on.read_bytes(), off.read_bytes(), "悬停的一拍：开着溶解噪声和关着的两张不同")
                width, height, rows = png_pixels(off.read_bytes())
                _, _, rows_on = png_pixels(on.read_bytes())
                left, right, top, bottom, count = magenta_bbox(rows)
                self.assertGreater(count, 0, "关着的那张里有立方体")
                changed = outside = 0
                for y in range(height):
                    a, b = rows[y], rows_on[y]
                    for x in range(width):
                        if a[4 * x:4 * x + 3] != b[4 * x:4 * x + 3]:
                            changed += 1
                            outside += 0 if left - 150 <= x < right + 150 and top - 150 <= y < bottom + 150 else 1
                self.assertGreater(changed, 0)
                self.assertEqual(outside, 0, f"第 {beat} 拍：开和关两张的差都在无人机附近（范围外 {outside} 个）")
            with (out / "beats.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r["beat"], r["file"]) for r in rows],
                             [(str(b), f) for b in (12, 13, 14) for f in (f"beat_{b:06d}.png", f"beat_{b:06d}_off.png")])

    async def test_dump_ab_bg(self):
        """--dump-ab-no-drone (C21): a third image per dumped beat, beat_NNNNNN_bg.png, drawn in the same beat without the body.
        It has none of the cube's magenta while the undissolved image does, and it is the background the body sits on: away
        from the body it equals the undissolved image byte for byte. --dump-ab-no-drone needs --drone."""
        with tempfile.TemporaryDirectory() as tmp:
            glb, out = Path(tmp) / "cube_magenta.glb", Path(tmp) / "beats"
            build_cube_glb(glb)
            code, log, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--no-wind", "--no-hud", "--drone", str(glb), "--duration-s", "6",
                "--dump-ab-no-dissolve", "--dump-ab-no-drone", "--dump-beats", f"12:13:{out}", cap=20.0)
            self.assertEqual(code, 0, log)
            for beat in (12, 13):
                names = [f"beat_{beat:06d}{suffix}.png" for suffix in ("", "_off", "_bg")]
                for name in names:
                    self.assertTrue((out / name).exists(), (log, sorted(q.name for q in out.iterdir())))
                width, height, bg = png_pixels((out / names[2]).read_bytes())
                _, _, off = png_pixels((out / names[1]).read_bytes())
                self.assertEqual(magenta_bbox(bg)[4], 0, "不画无人机的那张里没有立方体")
                left, right, top, bottom, count = magenta_bbox(off)
                self.assertGreater(count, 0, "不做溶解的那张里有立方体")
                outside = 0
                for y in range(height):
                    if top - 150 <= y < bottom + 150:
                        continue
                    for x in range(width):
                        if not left - 150 <= x < right + 150 and bg[y][4 * x:4 * x + 4] != off[y][4 * x:4 * x + 4]:
                            outside += 1
                self.assertEqual(outside, 0, f"第 {beat} 拍：离无人机 150 像素以外，不画无人机的那张和不做溶解的那张逐字节相同")
            with (out / "beats.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r["beat"], r["file"]) for r in rows],
                             [(str(b), f) for b in (12, 13) for f in (f"beat_{b:06d}.png", f"beat_{b:06d}_off.png", f"beat_{b:06d}_bg.png")])

    async def test_drone(self):
        with tempfile.TemporaryDirectory() as tmp:
            glb, shot = Path(tmp) / "cube_magenta.glb", Path(tmp) / "drone.png"
            build_cube_glb(glb)
            code, out, files, widths = await self.run_renderer(
                # --dissolve 0：这一条量的是机体画在哪、是不是实心的一块，溶解噪声（C21）自己有测试
                "--fly", "--script-flight", "--no-wind", "--no-hud", "--drone", str(glb), "--dissolve", "0", "--until-frame", "4",
                "--screenshot", str(shot), cap=30.0)
            self.assertEqual(code, 0, out)
            self.assertIn("无人机：cube_magenta.glb，1 个部件、12 个三角形、1 个材质、0 张贴图；摆到机体上前后 "
                          "0.300 米、左右 0.300 米、高 0.300 米（比例 0.150）；桨叶按飞行的参数画", out)
            self.assertTrue(shot.exists(), out)
            width, height, pixels = png_pixels(shot.read_bytes())

        session = files["client_session.csv"][0]
        self.assertEqual(session["drone_model"], "cube_magenta.glb")
        self.assertEqual(widths["client_frames.csv"][1:], (widths["client_frames.csv"][0],) * 2, "每行的列数和表头一样")
        rows = [r for r in files["client_frames.csv"] if r["frame_id"]]
        self.assertTrue(rows)
        timed = {r[SCENE_COLUMN] != "" for r in rows}
        # KosmicKrisp 上没有时间戳，整列留空；MoltenVK 上每一拍都有。不许一半有一半没有。汇总的 p50 只算预热以后的拍，
        # 这一遍不到预热就退出了，所以它是空的（要有就大于 0）
        self.assertEqual(len(timed), 1, f"{SCENE_COLUMN} 有的拍有、有的拍没有")
        if session["gpu_scene_ms_p50"]:
            self.assertTrue(timed.pop(), "汇总的 p50 有了，每拍的列却都是空的")
            self.assertGreater(float(session["gpu_scene_ms_p50"]), 0.0)

        self.assertEqual((width, height), (832, 464))
        self.assertAtHover(pixels, "悬停")

        # 光照（C19）：默认从画面解算，解算在一条工作线程上，退出时打一行
        self.assertIn("光照：从上屏的神经帧里解算", out)
        self.assertIn("光照：从画面解算，工作线程解算 ", out)
        self.assertEqual(session["light_source"], "image")
        self.assertTrue(self.seenLight(files["client_frames.csv"])["full"], "四个神经帧里有一拍带着解算的光")

    def seenLight(self, rows: list[dict[str, str]]) -> dict[str, bool]:
        """光照的八列每一拍要么都有、要么都留空（解算还没完的头一两拍）；返回两种情况各见没见到。"""
        seen = {"blank": False, "full": False}
        for r in rows:
            if not r["t_submit_ns"]:
                continue
            blank = [r[name] == "" for name in LIGHT_COLUMNS]
            self.assertEqual(len(set(blank)), 1, f"光照的八列每拍要么都有、要么都留空（帧 {r['frame_id']}）")
            seen["blank" if blank[0] else "full"] = True
        return seen

    async def test_light_controls(self):
        """--no-image-light 是占位的固定光；--sun 手动给太阳，--light-tau 改平滑的时间常数；两个都要配 --drone。"""
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "cube_magenta.glb"
            build_cube_glb(glb)
            code, out, files, widths = await self.run_renderer(
                "--fly", "--no-wind", "--drone", str(glb), "--no-image-light", "--until-frame", "3", cap=30.0)
            self.assertEqual(code, 0, out)
            self.assertIn("光照：固定的占位光（--no-image-light）", out)
            self.assertNotIn("工作线程解算", out)
            self.assertEqual(files["client_session.csv"][0]["light_source"], "fixed")
            self.assertEqual(files["client_session.csv"][0]["light_ms_p50"], "")
            self.assertTrue(all(r[name] == "" for r in files["client_frames.csv"] for name in LIGHT_COLUMNS))

            code, out, files, widths = await self.run_renderer(
                "--fly", "--no-wind", "--drone", str(glb), "--sun", "0.3,-0.4,-0.5,3", "--light-tau", "0.25",
                "--until-frame", "3", cap=30.0)
            self.assertEqual(code, 0, out)
            self.assertIn("方向手动给（--sun）", out)
            self.assertIn("平滑的时间常数 0.25 秒", out)
            self.assertEqual(files["client_session.csv"][0]["light_source"], "image+sun")
            self.assertTrue(self.seenLight(files["client_frames.csv"])["full"], "三个神经帧里有一拍带着解算的光")

        if not RENDERER.exists():
            self.skipTest("渲染器没有构建")
        # 写错了的 --sun，和不配 --drone 的 --sun、--no-image-light：都在连桥接以前退出
        for extra, message in ((("--sun", "1,2"), "要有 x,y,z"), (("--sun", "0,0,0"), "零向量"),
                               (("--sun", "1,0,0,-1"), "负的"), (("--sun", "0,1,0"), "要配 --drone"),
                               (("--no-image-light",), "要配 --drone")):
            proc = await asyncio.create_subprocess_exec(
                str(RENDERER), "--fly", *extra, "--host", "127.0.0.1", "--port", "1",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), 10)
            self.assertEqual(proc.returncode, 2, (out + err).decode())
            self.assertIn(message, (out + err).decode())

    async def test_drone_big_stream(self):
        """流是 1664x928 的、窗口还是 832x464：机体的大小不变。12 月 14 日夜里查出来 setFrame 拿到的内参已经缩到流的
        像素上、它又按绘制的区域缩了一次，流不是 832x464 时机体会大一倍（那以前只有 832x464 的流，没有看出来）。"""
        with tempfile.TemporaryDirectory() as tmp:
            glb, shot = Path(tmp) / "cube_magenta.glb", Path(tmp) / "drone.png"
            build_cube_glb(glb)
            code, out, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--no-wind", "--no-hud", "--drone", str(glb), "--dissolve", "0", "--until-frame", "4",
                "--screenshot", str(shot), cap=30.0, config=mock.Config(width=1664, height=928))
            self.assertEqual(code, 0, out)
            self.assertTrue(shot.exists(), out)
            width, height, pixels = png_pixels(shot.read_bytes())
        self.assertEqual((width, height), (832, 464))
        self.assertAtHover(pixels, "流 1664x928、窗口 832x464")
        self.assertTrue(self.seenLight(files["client_frames.csv"])["full"], "1664x928 的流也解算了")

    def assertAtHover(self, pixels: list[bytes], where: str) -> None:
        """The cube covers the pixels hover_box() says: each edge within 4 px, and a solid block (within 3%; the
        sloped edges lose half a pixel a row)."""
        found = magenta_bbox(pixels)
        self.assertNotEqual(found[4], 0, f"{where}：画面上找不到机体")
        box, area = hover_box()
        for got, want, name in zip(found[:4], box, ("左", "右", "上", "下")):
            self.assertAlmostEqual(got, want, delta=4.0, msg=f"{where}：机体的{name}边在画面上 {got}，针孔投影 {want:.1f}")
        self.assertAlmostEqual(found[4] / area, 1.0, delta=0.03, msg=f"{where}：机体是实心的一块")

    async def test_drone_after_reset(self):
        first, last, reset_at = 60, 620, 7.5
        with tempfile.TemporaryDirectory() as tmp:
            glb, dump = Path(tmp) / "cube_magenta.glb", Path(tmp) / "beats"
            build_cube_glb(glb)
            code, out, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--no-wind", "--no-hud", "--drone", str(glb), "--dissolve", "0", "--script-reset", str(reset_at),
                "--dump-beats", f"{first}:{last}:{dump}", "--duration-s", "20", cap=60.0)
            # 20 秒而不是 14：要留到 reset+60 拍，lavapipe 软渲染上屏慢（实测 ~39 fps，439 拍在
            # 14 秒里到不了；2026-12-31，见 data/metrics/2026-12-31_B10_linux/RESULTS.md）
            self.assertEqual(code, 0, out)
            with open(dump / "beats.csv", newline="") as f:
                beats = list(csv.DictReader(f))
            # 重新起飞的那一拍：物理时钟倒退。client_frames.csv 的行就是拍
            rows = files["client_frames.csv"]
            flight_t = [float(r["flight_t"]) if r["flight_t"] else None for r in rows]
            reset_beat = next(i for i in range(1, len(rows)) if flight_t[i] is not None and flight_t[i - 1] is not None
                              and flight_t[i] < flight_t[i - 1])
            # B3b：按 R 以后画面停在最后一帧上（缓冲清掉、重开和带 FIRST 的 ACK 之间的帧不接），新一轮首帧
            # 上屏才接着放；机体的重置也在那一拍（flight_t 倒退的那一拍就是它）
            frozen = 1
            i = reset_beat - 1
            while i >= 0 and rows[i]["frame_id"] and rows[i]["frame_id"] == rows[reset_beat - 1]["frame_id"]:
                frozen += 1
                i -= 1
            # 语义是"按 R 以后画面停 ≥1 秒"（剩帧不看，攒起步深度要 1 秒以上）。数拍只在 60 帧每秒的
            # 显示上成立——lavapipe 软渲染上屏慢，同一面墙钟窗口里拍数会少（2026-12-30 实测 35 拍，
            # 见 data/metrics/2026-12-30_B10_linux/RESULTS.md §5），所以按时长判，0.9 秒留出节拍的抖动
            submits = [int(r["t_submit_ns"]) if r["t_submit_ns"] else None for r in rows]
            frozen_s = (submits[reset_beat - 1] - submits[reset_beat - frozen]) / 1e9
            self.assertGreaterEqual(frozen_s, 0.9,
                                    f"按 R 以后画面停了 {frozen_s:.2f} 秒（{frozen} 拍；剩帧不看，攒起步深度要 1 秒以上）")
            acks = files["client_acks.csv"]
            first_acks = [a for a in acks if a["flags"] and int(a["flags"]) & 2]
            self.assertTrue(first_acks, "重开换来的带 FIRST 的 ACK")
            self.assertEqual((int(rows[reset_beat]["chunk"]), int(rows[reset_beat]["idx"])),
                             (int(first_acks[-1]["chunk"]), 0),
                             f"重新起飞的第一帧是 {rows[reset_beat]['chunk']}:{rows[reset_beat]['idx']}，"
                             f"带 FIRST 的块是 {first_acks[-1]['chunk']}")
            self.assertLess(reset_beat, last, "留图的范围要盖住重新起飞")
            for beat in sorted({reset_beat, min(reset_beat + 60, last)}):
                path = dump / f"beat_{beat:06d}.png"
                self.assertTrue(path.exists(), f"第 {beat} 拍没有留图")
                self.assertTrue(any(int(b["beat"]) == beat for b in beats), f"beats.csv 里没有第 {beat} 拍")
                _, _, pixels = png_pixels(path.read_bytes())
                self.assertAtHover(pixels, f"重新起飞以后第 {beat - reset_beat} 拍")

    async def test_model_props(self):
        """模型自己的桨（C18b）：名字像桨、网格以它的原点为毂的节点是枢轴，桨跟着对到的电机转；--no-model-props 回到自己画
        桨叶；--drone 不给路径是默认的模型（文件不在时报错写明取法），这时 --drone-size 默认 0.70。"""
        if not RENDERER.exists():
            self.skipTest("渲染器没有构建")
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "props.glb"
            build_pivot_glb(glb)
            code, out, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--no-wind", "--drone", str(glb), "--until-frame", "3", cap=30.0)
            self.assertEqual(code, 0, out)
            # 包围盒（模型的坐标）：x 从 -1 到 2.5、y 和 z 从 -1 到 1.5；最长的一边 3.5 缩到 0.30。机体的 x 前后是模型的 z
            self.assertIn("无人机：props.glb，2 个部件、24 个三角形、1 个材质、0 张贴图；摆到机体上前后 0.214 米、左右 0.300 米、"
                          "高 0.171 米（比例 0.086）；桨叶用模型自己的，跟着电机的转速转，转快了盖桨盘", out)
            # 桨盘在桨的上面：桨是个边长 2 的立方体，缩放 0.086，所以盘在枢轴上方 85.7 毫米
            self.assertRegex(out, r"桨的枢轴 prop_test：在机体的 \(\+0\.021 \+0\.064 \+0\.000\) 米，对到 3 号电机（前左，逆时针），"
                                r"半径 0\.148 米，桨盘在枢轴上方 85\.7 毫米，转轴离竖直 0\.0 度")
            self.assertEqual(files["client_session.csv"][0]["drone_model"], "props.glb")

            code, out, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--no-wind", "--drone", str(glb), "--no-model-props", "--until-frame", "3", cap=30.0)
            self.assertEqual(code, 0, out)
            self.assertIn("桨叶按飞行的参数画四个（--no-model-props），跟着电机的转速转", out)
            self.assertNotIn("桨的枢轴", out)

            # --drone=路径 也认
            code, out, files, widths = await self.run_renderer(
                "--fly", "--no-wind", f"--drone={glb}", "--until-frame", "2", cap=30.0)
            self.assertEqual(code, 0, out)
            self.assertIn("无人机：props.glb", out)

            # 默认的模型：文件不在时报错，写明取法（在一个空目录里跑：路径按当前目录算）。模型是连上桥接以后才读的
            empty = Path(tmp) / "empty"
            empty.mkdir()
            code, out, files, widths = await self.run_renderer("--fly", "--no-wind", "--drone", cap=30.0, cwd=empty)
            self.assertNotEqual(code, 0, out)
            self.assertIn("没有默认的无人机模型 assets/drone/inspire2.glb", out)
            self.assertIn("assets/drone/prepare.py", out)

            # 默认的文件在：用它，大小默认 0.70 米（给了 --drone-size 就用给的）
            home = Path(tmp) / "home"
            (home / "assets" / "drone").mkdir(parents=True)
            build_pivot_glb(home / "assets" / "drone" / "inspire2.glb")
            code, out, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--no-wind", "--drone", "--until-frame", "3", cap=30.0, cwd=home)
            self.assertEqual(code, 0, out)
            self.assertIn("无人机：inspire2.glb，2 个部件、24 个三角形、1 个材质、0 张贴图；摆到机体上前后 0.500 米、左右 0.700 米、"
                          "高 0.400 米（比例 0.200）；桨叶用模型自己的", out)
            code, out, files, widths = await self.run_renderer(
                "--fly", "--script-flight", "--no-wind", "--drone", "--drone-size", "0.5", "--until-frame", "3", cap=30.0, cwd=home)
            self.assertEqual(code, 0, out)
            self.assertIn("前后 0.357 米、左右 0.500 米、高 0.286 米（比例 0.143）；桨叶用模型自己的", out)
            self.assertEqual(files["client_session.csv"][0]["drone_model"], "inspire2.glb")

            # 两个都关：拒绝
            proc = await asyncio.create_subprocess_exec(
                str(RENDERER), "--fly", "--drone", str(glb), "--no-props", "--no-model-props", "--host", "127.0.0.1", "--port", "1",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), 10)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("只能给一个", (out + err).decode())

    async def test_drone_needs_fly(self):
        if not RENDERER.exists():
            self.skipTest("渲染器没有构建")
        with tempfile.TemporaryDirectory() as tmp:
            glb = Path(tmp) / "cube_magenta.glb"
            build_cube_glb(glb)
            proc = await asyncio.create_subprocess_exec(
                str(RENDERER), "--drone", str(glb), "--host", "127.0.0.1", "--port", "1",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), 10)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("要配 --fly", (out + err).decode())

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
