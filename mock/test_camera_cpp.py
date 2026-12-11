"""The client camera (renderer/src/camera) against the engine's own camera code.

The engine turns keys and mouse deltas into poses with CameraMotionPlanner (lingbot/play/control.py),
and the model was trained on the poses that code produces. cam::deltaFromAxes claims to be that
formula, so the engine is the oracle here:

  - the single step agrees with planner.plan_chunk(normalize=False) on a grid of axes, at the
    engine's time scales;
  - the client's constants (slot length, turn rate, walk scale, mouse sensitivity) are the engine's;
  - the key mapping and the walk/run scales that the C++ unit tests assume are what InputState does;
  - the engine's composition (every step right-multiplied onto the camera) rolls the horizon when it
    yaws while pitched, which is why the client keeps its own level orientation.

Reprojection (renderer/src/camera/Reproject.h) is checked against the engine's pinhole model as well:

  - the intrinsics compiled into the renderer are the engine's examples/03/intrinsics.npy, scaled to
    832x464 the way lingbot_world.py scales them;
  - a pixel's ray under the player's camera and the ray of the source pixel cam::sourcePixel names
    under the frame's camera are the same direction in the world, with the formula of
    get_plucker_embeddings (reference/wan/utils/cam_utils.py) and poses from the engine's planner.

It runs renderer/build/penelopeia_camera_test, so the renderer has to be built first (the command is
in AGENTS.md). The engine source (third_party/lingbot-world-v2-realtime, not in git) and numpy are
needed as well; without either the tests are skipped.

    python3 -m unittest discover -s mock -v
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent

BINARY = _ROOT / "renderer" / "build" / "penelopeia_camera_test"
ENGINE = _ROOT / "third_party" / "lingbot-world-v2-realtime"

AXES = ("forward", "strafe", "vertical", "pitch", "yaw", "roll")


class CameraCppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BINARY.exists():
            # ctest 里要求程序在：那是渲染器自己的构建，缺了就是没构建成功
            if os.environ.get("PENELOPEIA_REQUIRE_BINARY"):
                raise AssertionError(f"{BINARY} 不存在：渲染器没有构建")
            raise unittest.SkipTest("渲染器没有构建：先按 AGENTS.md 里的命令构建它")
        if importlib.util.find_spec("numpy") is None:
            raise unittest.SkipTest("没有 numpy：装了再跑对引擎的对拍")
        if not (ENGINE / "lingbot" / "play" / "control.py").exists():
            raise unittest.SkipTest(f"引擎源码不在 {ENGINE}：对拍要引擎自己的规划器当标准答案")
        if str(ENGINE) not in sys.path:
            sys.path.insert(0, str(ENGINE))
        from lingbot.play import control
        cls.control = control

    def cpp_deltas(self, rows: list[list[float]]) -> list[list[float]]:
        """Runs `camera_test delta`: one 16-number row-major pose per (axes, seconds) row."""
        text = "".join(" ".join(repr(v) for v in row) + "\n" for row in rows)
        run = subprocess.run([str(BINARY), "delta"], input=text, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        out = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(len(out), len(rows))
        return out

    def test_single_step_matches_the_engine_planner(self):
        control = self.control
        planner = control.CameraMotionPlanner()
        anchor = planner.plan_chunk(forward=1.0, strafe=0.0, vertical=0.0, pitch=0.0, yaw=0.0, roll=0.0,
                                    latent_frames=1, normalize=False)
        self.assertEqual(anchor[0].tolist(), _identity())   # the first latent of a rollout is the anchor

        values = (-1.0, -0.3, 0.0, 0.5, 1.0)
        cases: list[tuple[list[float], float]] = []      # (six axes, time scale)
        for i in range(6):                               # one axis at a time, at the edges and in between
            for v in values:
                row = [0.0] * 6
                row[i] = v
                cases.append((row, 1.0))
        for i in range(6):                               # every pair of axes
            for j in range(i + 1, 6):
                for a in values:
                    for b in values:
                        row = [0.0] * 6
                        row[i], row[j] = a, b
                        cases.append((row, 1.0))
        rng = random.Random(7)
        for _ in range(200):                             # everything at once, as a chunk the player drives
            cases.append(([rng.uniform(-1.0, 1.0) for _ in range(6)], 1.0))
        for time_scale in (0.5, 2.0):                    # the engine's time_scale: the step grows with it
            for _ in range(50):
                cases.append(([rng.uniform(-1.0, 1.0) for _ in range(6)], time_scale))

        got = self.cpp_deltas([axes + [control.TEMPORAL_STRIDE / control.FPS * time_scale]
                               for axes, time_scale in cases])
        worst = 0.0
        for (axes, time_scale), g in zip(cases, got):
            want = planner.plan_chunk(**dict(zip(AXES, axes)), latent_frames=1, normalize=False,
                                      time_scale=time_scale)[0].reshape(-1)
            diff = max(abs(float(w) - v) for w, v in zip(want, g))
            worst = max(worst, diff)
            # float32 的末位是 6e-8；两边的 libm 可以差一两位，所以留一个数量级
            self.assertLess(diff, 1e-6, f"axes={axes} time_scale={time_scale}: C++ 给 {g}，引擎给 {want.tolist()}")
        print(f"\n单步公式对引擎的规划器：{len(cases)} 组轴，最大差 {worst:.2e}", file=sys.stderr)

    def cpp_constants(self) -> dict:
        run = subprocess.run([str(BINARY), "constants"], capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def cpp_warp(self, rows: list[list[float]]) -> list[dict]:
        """Runs `camera_test warp`: per row (frame c2w, camera c2w, fx fy cx cy, u v; the poses row-major,
        38 numbers) the source pixel in the frame, or behind=True when the ray is behind the frame's camera."""
        # repr of a numpy float is "np.float64(1.0)", which the C++ side cannot read: plain floats only
        text = "".join(" ".join(repr(float(v)) for v in row) + "\n" for row in rows)
        run = subprocess.run([str(BINARY), "warp"], input=text, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        out = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual(len(out), len(rows))
        return out

    def test_constants_come_from_the_engine(self):
        control = self.control
        got = self.cpp_constants()
        self.assertEqual(got["k_slots"], 4)
        self.assertEqual(got["slot_seconds"], control.TEMPORAL_STRIDE / control.FPS)
        self.assertEqual(got["deg_per_second"], control.ROTATION_DEG_PER_S)
        self.assertEqual(got["max_deg_per_second"], control.ROTATION_DEG_PER_S)   # the client never turns faster
        self.assertEqual(got["walk_scale"], control.WALK_SCALE)
        self.assertEqual(got["mouse_pixels_per_full_rate"], control.MOUSE_PIXELS_PER_FULL_AXIS)
        # the engine's mouse mapping: MOUSE_PIXELS_PER_FULL_AXIS pixels per second of look is a full-rate
        # turn. The client turns deg_per_second / pixels degrees per pixel, so both are 45 deg/s.
        self.assertAlmostEqual(got["mouse_deg_per_pixel"] * got["mouse_pixels_per_full_rate"],
                               control.ROTATION_DEG_PER_S, places=12)

    def test_intrinsics_are_the_engine_file(self):
        # cam::kLakeIntrinsics claims to be examples/03/intrinsics.npy (the default scene) scaled from 832x480
        # to 832x464 the way lingbot_world.py does it: fx and cx by the ratio of the widths, fy and cy by the
        # ratio of the heights (get_Ks_transformed). The file is fetched from upstream with fetch_engine.py;
        # a checkout without it cannot be checked.
        path = ENGINE / "examples" / "03" / "intrinsics.npy"
        if not path.exists():
            self.skipTest(f"{path} 不在：用 bridge/fetch_engine.py 取了再对")
        import numpy as np
        rows = np.load(path)                       # one [fx, fy, cx, cy] per frame, in pixels on 832x480
        got = self.cpp_constants()
        self.assertEqual(rows.shape, (269, 4))
        self.assertTrue((rows == rows[0]).all(), "上游的 269 行应该全同，渲染器只存了第一行")
        first = rows[0].astype(float)
        for name, column, scale in (("fx", 0, 832 / 832), ("fy", 1, 464 / 480), ("cx", 2, 832 / 832), ("cy", 3, 464 / 480)):
            with self.subTest(name):
                self.assertAlmostEqual(got[f"lake_{name}"], float(first[column]) * scale, places=9)
        hfov = math.degrees(2 * math.atan(832 / 2 / got["lake_fx"]))
        vfov = math.degrees(2 * math.atan(464 / 2 / got["lake_fy"]))
        self.assertAlmostEqual(hfov, 90.0, delta=0.1)
        self.assertAlmostEqual(vfov, 60.0, delta=0.01)

    def test_reprojection_agrees_with_the_engine_rays(self):
        # The model is conditioned on Plucker rays: get_plucker_embeddings turns pixel (x + 0.5, y + 0.5) into
        # the ray ((x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, 1) and rotates it by the frame's c2w. So for a
        # pixel of the output, its ray under the player's camera, and the ray of the source pixel cam::sourcePixel
        # names under the frame's camera, must be one direction in the world. The poses are the engine's: each
        # latent step comes from CameraMotionPlanner, which the renderer's own poses were checked against above.
        import numpy as np
        control = self.control
        planner = control.CameraMotionPlanner()

        def step(c2w, **axes):
            relative = planner.plan_chunk(**{axis: axes.get(axis, 0.0) for axis in AXES},
                                          latent_frames=1, normalize=False)[0]
            return c2w @ relative.astype(float)

        k = self.cpp_constants()
        fx, fy, cx, cy = k["lake_fx"], k["lake_fy"], k["lake_cx"], k["lake_cy"]

        def rays(c2w, pixels):
            """Pixel centres -> unit directions in the world, the engine's formula: the ray is normalised,
            then rotated by the c2w. Rotated a second time to unit length: the engine's float32 poses are not
            exactly orthogonal after a few steps, so the rotation does not preserve the length."""
            d = np.stack([(pixels[:, 0] - cx) / fx, (pixels[:, 1] - cy) / fy, np.ones(len(pixels))], axis=1)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            d = d @ c2w[:3, :3].T
            return d / np.linalg.norm(d, axis=1, keepdims=True)

        xs = np.arange(41, 832, 75, dtype=float)       # pixel centres spread over the 832x464 frame
        ys = np.arange(23, 464, 44, dtype=float)
        grid = np.array([(x, y) for y in ys for x in xs])

        c2w = step(np.identity(4), forward=0.0)        # the anchor: the first call returns identity
        motions = [                                   # from the frame's camera to the player's, one dict per latent
            [dict(yaw=0.4, pitch=0.2, strafe=0.3)],    # a nudge, with translation that must not matter
            [dict(yaw=1.0, forward=1.0)] * 3,         # a fast turn to the right: 33.75 degrees
            [dict(pitch=-1.0)] * 5,                   # looking up: 56.25 degrees
            [dict(yaw=1.0, pitch=0.7, roll=0.2)] * 14,  # most of the way around: most rays behind the frame
        ]
        worst = 1.0
        checked = 0
        for n, motion in enumerate(motions):
            frame = c2w
            for axes in motion:
                c2w = step(c2w, **axes)
            rows = [list(frame.reshape(-1)) + list(c2w.reshape(-1)) + [fx, fy, cx, cy, x, y] for x, y in grid]
            got = self.cpp_warp(rows)
            behind = np.array([g["behind"] for g in got])
            want = rays(c2w, grid)                    # the output pixels under the player's camera
            in_front = (want @ frame[:3, 2]) > 0.0    # the frame camera looks along the 3rd column of its c2w
            self.assertTrue((behind == ~in_front).all(), f"motion {n}: 背后的判断和引擎的射线不一致")
            src = np.array([[g["u"], g["v"]] for g, b in zip(got, behind) if not b], dtype=float).reshape(-1, 2)
            if len(src):                             # motion 3 has the whole grid behind the frame's camera
                back = rays(frame, src)
                worst = min(worst, float((want[in_front] * back).sum(axis=1).min()))
            checked += len(src)
            rel = frame[:3, :3].T @ c2w[:3, :3]        # the rotation from the frame's camera to the player's
            angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(rel) - 1.0) / 2.0))))
            # the engine's poses are float32, so after a few steps the matrix is not exactly orthogonal; the
            # renderer inverts it and this uses the transpose, which differ at float32 precision
            self.assertAlmostEqual(got[0]["asked_deg"], angle, delta=1e-4)
        self.assertGreater(checked, 300)
        self.assertGreater(worst, 1.0 - 1e-12, f"{checked} 个像素里最差的方向差：点积 {worst}")

        # Which way the picture moves: the player turned right (three latents at full yaw, 33.75 degrees), so
        # what is now in the centre of the view used to be to the right of the frame's centre: the frame's
        # picture shifts to the left. The hand-derived position of the source is cx + fx * tan(33.75 deg); the
        # engine's float32 steps add up to 33.750009 degrees, which moves it by a hundred-thousandth of a pixel.
        frame = np.identity(4)
        player = frame
        for _ in range(3):
            player = step(player, yaw=1.0)
        answer = self.cpp_warp([list(frame.reshape(-1)) + list(player.reshape(-1)) + [fx, fy, cx, cy, cx, cy]])[0]
        self.assertAlmostEqual(answer["v"], cy, delta=0.01)
        self.assertAlmostEqual(answer["u"], cx + fx * math.tan(math.radians(33.75)), delta=0.01)
        print(f"重投影对引擎的射线公式：{checked} 个在帧相机前方的像素，最差的方向点积 {worst:.15f}；"
              f"画面中心的来源 u = {answer['u']:.5f}，手算 {cx + fx * math.tan(math.radians(33.75)):.5f}")

    def held_for_a_second(self, keys: list[str], **mouse) -> dict:
        """The engine's axes for keys held for one chunk, with the clock driven by the test."""
        clock = [0.0]
        state = self.control.InputState(clock=lambda: clock[0])
        state.update(keys, **mouse)
        clock[0] = 1.0
        _, summary = state.sample(1)
        return {axis: summary[axis] for axis in AXES}

    def test_key_mapping_is_what_the_engine_does(self):
        # What renderer/test/camera_test.cpp assumes of the client camera, read off the engine instead.
        expected = {
            "KeyW": ("forward", 0.5), "KeyS": ("forward", -0.5),
            "KeyD": ("strafe", 0.5), "KeyA": ("strafe", -0.5),
            "KeyE": ("vertical", 0.5), "KeyQ": ("vertical", -0.5),
            "ArrowUp": ("pitch", 1.0), "ArrowDown": ("pitch", -1.0),
            "ArrowRight": ("yaw", 1.0), "ArrowLeft": ("yaw", -1.0),
        }
        self.assertEqual({k: (axis, math.copysign(1.0, v)) for k, (axis, v) in expected.items()},
                         self.control.KEY_AXES)
        for key, (axis, value) in expected.items():
            with self.subTest(key):
                axes = self.held_for_a_second([key])
                self.assertAlmostEqual(axes[axis], value, places=12)
                self.assertEqual(sum(abs(v) for k, v in axes.items() if k != axis), 0.0)
        for shift in ("ShiftLeft", "ShiftRight"):
            self.assertAlmostEqual(self.held_for_a_second(["KeyW", shift])["forward"], 1.0, places=12)
        # a full slot of mouse is MOUSE_PIXELS_PER_FULL_AXIS * 0.25 pixels; mouse down looks up
        self.assertAlmostEqual(self.held_for_a_second([], dx=300.0)["yaw"], 0.25, places=12)
        self.assertAlmostEqual(self.held_for_a_second([], dy=300.0)["pitch"], -0.25, places=12)

    def test_engine_composition_rolls_when_yawing_while_pitched(self):
        # Each engine step is relative to the camera itself (c2w_new = c2w_old @ delta), so pitch down
        # 45 degrees and then yaw 90 degrees brings the view back to level with the horizon rolled 45.
        planner = self.control.CameraMotionPlanner()

        def step(c2w, **axes):
            relative = planner.plan_chunk(**{axis: axes.get(axis, 0.0) for axis in AXES},
                                          latent_frames=1, normalize=False)[0]
            return c2w @ relative.astype(float)

        c2w = step(_identity(), forward=0.0)            # the anchor: the first call returns identity
        for _ in range(8):
            c2w = step(c2w, pitch=0.5)                  # 8 x 5.625 degrees down
        self.assertAlmostEqual(c2w[1, 2], math.sin(math.radians(45)), places=4)   # forward points down
        self.assertAlmostEqual(c2w[1, 0], 0.0, places=4)                          # right axis still level
        for _ in range(8):
            c2w = step(c2w, yaw=1.0)                    # 8 x 11.25 degrees to the right: 90 degrees
        self.assertAlmostEqual(c2w[0, 2], 1.0, places=4)                          # forward is level, along +x
        self.assertAlmostEqual(c2w[1, 2], 0.0, places=4)
        self.assertAlmostEqual(abs(c2w[1, 0]), math.sin(math.radians(45)), places=4)   # right axis tilted
        for _ in range(8):
            c2w = step(c2w, yaw=1.0)                    # another 90: yawing has become a roll around a tilted axis
        self.assertAlmostEqual(c2w[1, 2], -math.sin(math.radians(45)), places=4)  # forward points up 45 degrees
        self.assertAlmostEqual(c2w[2, 2], -math.cos(math.radians(45)), places=4)  # and backwards
        self.assertAlmostEqual(c2w[1, 0], 0.0, places=4)                          # the right axis is level again


def _identity() -> list[list[float]]:
    return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


if __name__ == "__main__":
    unittest.main()
