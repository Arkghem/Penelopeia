"""Backpressure end to end (B1): the renderer against the mock bridge, which shares the real bridge's
rule (protocol/backpressure.py).

  pause   --script-pause 3:5 (headless, it presses Space for the player): during the pause the picture
           stays on one frame for the two seconds and the mock holds its chunks (one hold, the pause
           flag); on resume the first frame up is the successor of the last one before the pause,
           nothing underruns, and nothing is dropped when the render loop keeps up. With --no-throttle
           on the mock (bridge v0) the engine goes on through the pause and the player skips ahead
  depth   the mock at gen 0.6 s (JPEG) is faster than the player: with the rule on the client's buffer
           never gets deeper than target + margin + one chunk and the mock holds on depth; with
           --no-throttle the client overloads and drops, or its buffer grows past that line
  args    --script-pause with a segment that is not from:to is refused

A GPU is needed, as for the other renderer tests; without the binary the tests are skipped. Standard
library only. The two pause runs are nine seconds, the depth ones ten.

The machine may be busy: when fps_mean is below 55 the render loop itself is late and the pacer skips
a frame or two; the assertions about "nothing skipped" and "nothing dropped" are then relaxed, the
ones about the hold, the buffer depth and the mock's waits are not.

    python3 -m unittest mock/test_throttle_play.py -v
"""
from __future__ import annotations

import asyncio
import csv
import logging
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
TARGET, MARGIN, CHUNK = 12, 4, 16      # --buffer-ms 750 at 16 fps; the bridge's --throttle-margin; a chunk
SMALL = (416, 232)                     # the mock's frames: small, so the render loop keeps up on a busy machine
KEEPING_UP = 55.0                     # fps_mean below this: the machine is busy and the render loop is late


class _LogCatcher(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def presented(frames: list[dict[str, str]]) -> list[tuple[float, dict[str, str]]]:
    """client_frames.csv has a row per beat with the frame on screen; keep the beats where that frame
    changed. Returns (seconds since the first row, row) of each frame coming up."""
    out = []
    for r in frames:
        if r["t_submit_ns"] and r["frame_id"] and (not out or r["frame_id"] != out[-1][1]["frame_id"]):
            out.append(((int(r["t_submit_ns"]) - int(frames[0]["t_submit_ns"])) / 1e9, r))
    return out


def holds(shown: list[tuple[float, dict[str, str]]]) -> list[float]:
    """How long each frame stayed on screen (until the next one came up)."""
    return [b[0] - a[0] for a, b in zip(shown, shown[1:])]


def frame_number(row: dict[str, str]) -> int:
    return int(row["frame_id"])


class ThrottleTests(unittest.IsolatedAsyncioTestCase):
    async def run_renderer(self, config: mock.Config, *args, cap: float = 60.0):
        if not RENDERER.exists():
            if os.environ.get("PENELOPEIA_REQUIRE_BINARY"):
                self.fail(f"{RENDERER} 不存在：渲染器没有构建")
            self.skipTest("渲染器没有构建：先按 AGENTS.md 里的命令构建它")
        catcher = _LogCatcher()
        logging.getLogger("mock").addHandler(catcher)
        server = mock.MockServer(config)
        port = await server.start(port=0)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                proc = await asyncio.create_subprocess_exec(
                    str(RENDERER), "--port", str(port), "--headless", "--window", "416x232", "--buffer-ms", "750",
                    "--metrics-dir", tmp, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                try:
                    out, err = await asyncio.wait_for(proc.communicate(), cap)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.communicate()
                    self.fail(f"渲染器 {cap} 秒还没有退出")
                files = {}
                for name in ("client_frames.csv", "client_session.csv"):   # refused arguments: nothing is written
                    if (Path(tmp) / name).exists():
                        with open(Path(tmp) / name, newline="") as f:
                            files[name] = list(csv.DictReader(f))
        finally:
            await server.stop()
            logging.getLogger("mock").removeHandler(catcher)
        return proc.returncode, (out + err).decode(), files, server, catcher.lines

    async def _pause(self, throttle: bool):
        return await self.run_renderer(mock.Config(throttle=throttle, width=SMALL[0], height=SMALL[1]), "--poses",
                                       "--script-pause", "3:5", "--duration-s", "9")

    async def test_script_pause(self):
        code, out, files, server, log = await self._pause(True)
        self.assertEqual(code, 0, out)
        self.assertIn("脚本：暂停（第一个神经帧上屏以后 3.", out)      # 机器被占着时晚几十毫秒
        self.assertIn("脚本：解除暂停（第一个神经帧上屏以后 5.", out)
        shown = presented(files["client_frames.csv"])
        session = files["client_session.csv"][0]
        self.assertGreater(len(shown), 40, out[-2000:])
        every = holds(shown)
        k = max(range(len(every)), key=lambda i: every[i])
        seconds, before, after = every[k], shown[k][1], shown[k + 1][1]
        self.assertTrue(1.7 <= seconds <= 2.6, f"暂停里画面停了 {seconds:.2f} 秒（暂停是 2 秒）")
        # 暂停从第一个神经帧上屏 3 秒以后开始（B3b 的起步也占 3 秒上下，所以按第一帧算）
        first_at = shown[0][0]
        self.assertTrue(first_at + 2.9 <= shown[k][0] < first_at + 3.4,
                        f"画面停住的那一帧是在第一帧上屏后 {shown[k][0] - first_at:.2f} 秒上的，该是 3 秒")
        # 暂停以外一帧停不了多久：停住画面只有暂停这一段
        others = [h for i, h in enumerate(every) if i != k and shown[i][0] > first_at + 0.5]
        self.assertLess(max(others), 0.4, f"暂停以外一帧最多停了 {max(others):.3f} 秒")
        self.assertEqual(session["underruns"], "0", "暂停和恢复都不欠载")
        self.assertEqual(session["buffer_depth_target"], "12", "会话里记的目标深度就是 --buffer-ms 换成的帧数")
        keeping_up = float(session["fps_mean"]) >= KEEPING_UP
        # 解除以后从停下的那一帧接着放。机器被占着时渲染循环自己会晚一两拍，允许差到 3 帧
        gap = frame_number(after) - frame_number(before)
        self.assertTrue(1 <= gap <= (1 if keeping_up else 3),
                        f"解除以后放的第一帧离暂停前最后一帧差了 {gap} 帧"
                        f"（{before['chunk']}:{before['idx']} 到 {after['chunk']}:{after['idx']}，fps_mean {session['fps_mean']}）")
        if keeping_up:
            # 暂停和恢复本身不丢帧由上面的 gap 断言盖住；整个会话允许掉 1 帧：B3b 的起步缓冲比目标深
            # （17 到 29 帧），起播后的蓄水追赶在渲染循环晚一拍时可以掉一帧，和暂停无关
            self.assertLessEqual(int(session["dropped_frames_client"]), 1, "暂停和恢复一帧不丢（起步蓄水除外）")
        # 假桥接：一段 2 秒上下的暂停等待，没有深度的等待
        bp = server.bp
        self.assertIsNotNone(bp, "假桥接默认开着背压")
        # B3b：起步的缓冲比目标深（17 到 29 帧），起播以后桥接可以有一次按深度的等待
        self.assertEqual(bp.stats["pause_waits"], 1, bp.stats)
        self.assertLessEqual(bp.stats["depth_waits"], 1, bp.stats)
        self.assertTrue(1.5 <= bp.stats["pause_s"] <= 2.6, bp.stats)
        self.assertTrue(any("held" in line and "pause" in line for line in log), log)

    async def test_pause_without_throttle_skips_ahead(self):
        """Bridge v0 (--no-throttle on the mock): the engine goes on through the pause, so the player skips
        ahead when it resumes. This is the behaviour B1 replaces."""
        code, out, files, server, log = await self._pause(False)
        self.assertEqual(code, 0, out)
        self.assertIsNone(server.bp, "--no-throttle：没有背压")
        shown = presented(files["client_frames.csv"])
        every = holds(shown)
        k = max(range(len(every)), key=lambda i: every[i])
        seconds, before, after = every[k], shown[k][1], shown[k + 1][1]
        self.assertTrue(1.7 <= seconds <= 2.6, f"暂停里画面停了 {seconds:.2f} 秒")
        self.assertGreater(frame_number(after) - frame_number(before), 3,
                           "老桥接：引擎没有停，恢复时跳过去（两秒里来了两个 chunk）")
        self.assertGreater(int(files["client_session.csv"][0]["dropped_frames_client"]), 0)
        self.assertFalse(any("held" in line for line in log), log)

    async def test_depth(self):
        """The mock at 0.6 s a chunk makes 26.7 frames a second where the player shows 16. What tells an
        overload jump from the loop being late is the step in the stream's frame numbers: late beats skip
        one to three frames, the overload rule skips ten or more at once."""
        for throttle in (True, False):
            with self.subTest(throttle=throttle):
                code, out, files, server, log = await self.run_renderer(
                    mock.Config(gen_ms=600, throttle=throttle, width=SMALL[0], height=SMALL[1]), "--poses",
                    "--duration-s", "10")
                self.assertEqual(code, 0, out)
                session = files["client_session.csv"][0]
                frames = [r for r in files["client_frames.csv"] if r["t_submit_ns"]]
                shown = presented(frames)
                self.assertGreater(len(shown), 40, out[-2000:])
                t0 = int(frames[0]["t_submit_ns"])
                # 起步那一段（等够目标深度、第一个 chunk 只有 13 帧）不算，从第 3 秒起看
                later = [(t, r) for t, r in shown if t >= 3.0]
                jumps = [frame_number(b) - frame_number(a) for (_, a), (_, b) in zip(later, later[1:])]
                rows = [r for r in frames if r["buffer_depth_dequeue"] and (int(r["t_submit_ns"]) - t0) / 1e9 >= 3.0]
                deepest = max(int(r["buffer_depth_dequeue"]) for r in rows)
                line = TARGET + MARGIN + CHUNK
                dropped = int(session["dropped_frames_client"])
                if throttle:
                    # 桥接挡着：过载的规则一次也不触发（每一步最多越过渲染循环晚掉的 3 帧），缓冲最深不过线
                    self.assertEqual(session["underruns"], "0")
                    self.assertLessEqual(max(jumps), 3, f"上屏的帧号一步跳了 {max(jumps)} 帧：过载的规则触发了")
                    self.assertLessEqual(deepest, line, f"缓冲最深 {deepest} 帧，不该超过 目标 {TARGET} 加余量 {MARGIN} 加一个 chunk {CHUNK}")
                    self.assertGreaterEqual(server.bp.stats["depth_waits"], 5, server.bp.stats)
                    self.assertTrue(any("held" in line_ and "depth" in line_ for line_ in log), log)
                    if float(session["fps_mean"]) >= KEEPING_UP:
                        self.assertEqual(dropped, 0, "渲染循环跟得上时一帧不丢")
                else:
                    # 老桥接不挡：缓冲涨过线，过载的规则一步跳过十帧以上
                    self.assertGreaterEqual(max(jumps), 10, f"老桥接：该有过载的跳帧，可上屏的帧号一步最多跳了 {max(jumps)} 帧")
                    self.assertGreater(dropped, 0)

    async def test_script_pause_args(self):
        for bad in ("3", "5:3", "a:b", "3:5,x:9"):
            with self.subTest(bad=bad):
                code, out, files, server, log = await self.run_renderer(
                    mock.Config(), "--poses", "--script-pause", bad, "--duration-s", "2")
                self.assertNotEqual(code, 0)
                self.assertIn("script-pause", out)


if __name__ == "__main__":
    unittest.main()
