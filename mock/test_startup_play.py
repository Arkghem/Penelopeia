"""Start-up buffering end to end (B3b): the renderer against the mock bridge, which now does what the
real engine does at a start (docs/sessions/B3b-起步的缓冲.md):

  smooth   the mock sends the chunk in flight when the client connects (a 16-frame leftover of the old
           rollout), the client's RESET takes effect at the next chunk, and every rollout's first chunk
           starts --rollout-start-ms (default 500) later than the cadence, as the engine's does (0.37 to
           0.8 s measured on the pod, B1's data). The renderer waits for start depth max(target, 17) =
           the first chunk's 13 frames plus the next chunk's first group of 4, drops the stale leftover
           when the FIRST ack names it, and starts from the new rollout's first frame: nothing underruns,
           nothing repeats, the first frame on screen belongs to the chunk the FIRST ack named
  legacy   --start-frames 0 --no-stale-drop is the rule before 12 月 16 日: the player starts on the
           leftover as soon as the target depth is reached and underruns while the late first chunk is
           still on its way. This pins the mock reproducing the real start-up pattern (B1 saw repeats in
           2 of 4 runs on the pod)
  args     --start-frames out of range is refused, 0 is accepted

A GPU is needed, as for the other renderer tests; without the binary the tests are skipped. Standard
library only. The two runs are nine seconds each.

    python3 -m unittest mock/test_startup_play.py -v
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
SMALL = (416, 232)                     # the mock's frames: small, so the render loop keeps up
KEEPING_UP = 55.0                      # fps_mean below this: the machine is busy and the render loop is late


class _LogCatcher(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def presented(frames: list[dict[str, str]]) -> list[dict[str, str]]:
    """The beats where the frame on screen changed, in order."""
    out = []
    for r in frames:
        if r["t_submit_ns"] and r["frame_id"] and (not out or r["frame_id"] != out[-1]["frame_id"]):
            out.append(r)
    return out


def holds_after(frames: list[dict[str, str]], after_s: float) -> list[float]:
    """How long each frame stayed on screen, for frames that came up `after_s` seconds after the first
    beat."""
    rows = [r for r in frames if r["t_submit_ns"] and r["frame_id"]]
    if not rows:
        return []
    t0 = int(rows[0]["t_submit_ns"])
    out = []
    for a, b in zip(rows, rows[1:]):
        if b["frame_id"] != a["frame_id"] and (int(a["t_submit_ns"]) - t0) / 1e9 >= after_s:
            out.append((int(b["t_submit_ns"]) - int(a["t_submit_ns"])) / 1e9)
    return out


class StartupTests(unittest.IsolatedAsyncioTestCase):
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
                for name in ("client_frames.csv", "client_session.csv"):
                    if (Path(tmp) / name).exists():
                        with open(Path(tmp) / name, newline="") as f:
                            files[name] = list(csv.DictReader(f))
        finally:
            await server.stop()
            logging.getLogger("mock").removeHandler(catcher)
        return proc.returncode, (out + err).decode(), files, server, catcher.lines

    async def test_startup_is_smooth(self):
        code, out, files, server, log = await self.run_renderer(
            mock.Config(width=SMALL[0], height=SMALL[1]), "--poses", "--duration-s", "9")
        self.assertEqual(code, 0, out)
        session = files["client_session.csv"][0]
        shown = presented(files["client_frames.csv"])
        self.assertGreater(len(shown), 60, out[-2000:])
        # 剩帧：连上时在途的那一块（16 帧）不看
        self.assertIn("剩帧 16\n", out, out[-2000:])
        self.assertEqual(session["stale_frames_dropped"], "16", out[-2000:])
        # 整遍的汇总里起步那一段也不欠载（起播在 3 秒上下，预热是 2 秒，会话的 underruns 含它）
        self.assertIn("欠载 0，欠载重复 0", out, out[-2000:])
        self.assertEqual(session["underruns"], "0", out[-2000:])
        self.assertEqual(session["repeats"], "0", out[-2000:])
        # 上屏的第一帧是带 FIRST 的那一块的第一帧；剩块的帧从未上屏
        first_acks = [a for a in server.acks if a["first"]]
        self.assertTrue(first_acks, "假桥接的 ACK 里有带 FIRST 的")
        first_chunk = first_acks[0]["chunk"]
        self.assertEqual((int(shown[0]["chunk"]), int(shown[0]["idx"])), (first_chunk, 0),
                         f"上屏的第一帧是 {shown[0]['chunk']}:{shown[0]['idx']}，带 FIRST 的块是 {first_chunk}")
        self.assertGreater(int(shown[0]["chunk"]), 0, "剩块的帧不该上屏")
        # 起步以后照常放：第一帧上屏 4 秒以后（起步早完了），一帧最多停 0.4 秒
        every = holds_after(files["client_frames.csv"], 4.0)
        self.assertTrue(every, "第一帧上屏 4 秒以后还有换帧")
        self.assertLess(max(every), 0.4, f"起步以后一帧最多停了 {max(every):.3f} 秒")
        if float(session["fps_mean"]) >= KEEPING_UP:
            self.assertEqual(session["dropped_frames_client"], "0", "起步以后一帧不丢")
        self.assertGreaterEqual(float(session["fps_mean"]), KEEPING_UP, out[-2000:])

    async def test_startup_legacy_underruns(self):
        """--start-frames 0 --no-stale-drop is the rule before B3b: the player starts on the leftover at
        the target depth and underruns while the late first chunk is on its way."""
        code, out, files, server, log = await self.run_renderer(
            mock.Config(width=SMALL[0], height=SMALL[1]), "--poses", "--start-frames", "0",
            "--no-stale-drop", "--duration-s", "9")
        self.assertEqual(code, 0, out)
        session = files["client_session.csv"][0]
        shown = presented(files["client_frames.csv"])
        self.assertGreater(len(shown), 60, out[-2000:])
        self.assertIn("剩帧 0\n", out, "对照不丢剩帧")
        self.assertEqual(session["stale_frames_dropped"], "0")
        # 起步的欠载在预热（2 秒）以内，会话的 underruns 不计它（B1 的数据也是这样）：看整遍的汇总。
        # 真模型上 B1 量到重复 14 到 25 拍
        self.assertNotIn("欠载 0，欠载重复 0", out, "老规则该在起步那一段欠载一次")
        import re
        m = re.search(r"欠载 (\d+)，欠载重复 (\d+)", out)
        self.assertIsNotNone(m, out[-2000:])
        self.assertGreater(int(m.group(1)), 0, "老规则：起步欠载")
        self.assertGreater(int(m.group(2)), 0, "老规则：起步有重复显示的拍")
        # 上屏的第一帧是剩块的第一帧（连上时在途的那一块，chunk 0）
        self.assertEqual((int(shown[0]["chunk"]), int(shown[0]["idx"])), (0, 0),
                         f"老规则从剩块放起：第一帧是 {shown[0]['chunk']}:{shown[0]['idx']}")

    async def test_start_frames_args(self):
        for bad in ("257", "-1", "x"):
            with self.subTest(bad=bad):
                code, out, _, _, _ = await self.run_renderer(mock.Config(), "--start-frames", bad, "--duration-s", "2")
                self.assertNotEqual(code, 0)
        code, out, _, _, _ = await self.run_renderer(mock.Config(), "--start-frames", "0", "--duration-s", "2")
        self.assertEqual(code, 0, out)


if __name__ == "__main__":
    unittest.main()
