"""A whole game of 梦里的测绘 played end to end by the renderer's scripted player.

renderer/build/penelopeia_renderer runs headless with --game --autoplay and a MockServer in this process:
the main loop starts the game at the first neural frame of the rollout, drives the game state every
tick, draws the beacons, and writes game_session.csv. The file has to show each outcome:

  win       seed 1: three fixes in a row, then Won at the home position, under the time limit
  timeout   --time-limit 8: Lost just after 8 s with fewer than three fixes
  R         --script-reset 6 (the same path as the R key): a second game with another seed
  restart   the mock ends the rollout as the engine does: a second game with another seed

The win is played on the g1_lake recording when it is there (the picture is not in git) and on the test
card otherwise. A GPU is needed, as for the other renderer tests; without the binary the tests are
skipped. The four runs take about a minute and a half.

    python3 -m unittest discover -s mock -v
"""
from __future__ import annotations

import asyncio
import csv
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
LAKE = _HERE.parent / "data" / "recordings" / "g1_lake"

ARMED, PLAYING, WON, LOST = 0, 1, 2, 3


def lake_or_card(**kwargs) -> mock.Config:
    if (LAKE / "frames").is_dir():
        return mock.Config(replay=str(LAKE), replay_timing="recorded", **kwargs)
    return mock.Config(**kwargs)


class GamePlayTests(unittest.IsolatedAsyncioTestCase):
    async def play(self, cfg: mock.Config, *extra: str, cap: float) -> tuple[int, str, list[dict[str, str]], dict[str, str], list[dict[str, str]]]:
        """Run one game to its end. cap is a safety limit in seconds: the outcome has to arrive before it."""
        if not RENDERER.exists():
            if os.environ.get("PENELOPEIA_REQUIRE_BINARY"):
                self.fail(f"{RENDERER} 不存在：渲染器没有构建")
            self.skipTest("渲染器没有构建：先按 AGENTS.md 里的命令构建它")
        server = mock.MockServer(cfg)
        port = await server.start(port=0)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                proc = await asyncio.create_subprocess_exec(
                    str(RENDERER), "--port", str(port), "--game", "--autoplay", "--headless",
                    "--window", "832x464", "--buffer-ms", "750", "--metrics-dir", tmp,
                    "--duration-s", str(cap), *extra,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                out, err = await asyncio.wait_for(proc.communicate(), cap + 40)
            finally:
                await server.stop()
            self.assertEqual(proc.returncode, 0, err.decode())
            with open(Path(tmp) / "game_session.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            with open(Path(tmp) / "client_session.csv", newline="") as f:
                session = list(csv.DictReader(f))[0]
            with open(Path(tmp) / "client_frames.csv", newline="") as f:
                frames = list(csv.DictReader(f))
        return proc.returncode, out.decode() + err.decode(), rows, session, frames

    def assert_started(self, rows: list[dict[str, str]], count: int) -> None:
        """Each game's first row is written on the tick it starts (elapsed 0)."""
        starts = [r for r in rows if float(r["elapsed_s"]) == 0.0]
        self.assertEqual(len(starts), count, [r["elapsed_s"] for r in rows[:5]])

    async def test_win(self):
        code, out, rows, session, frames = await self.play(lake_or_card(), "--seed", "1", cap=170)
        self.assertIn("游戏：最后的一局赢，提交成功", out)
        self.assertIn("一共开了 1 局", out)
        self.assert_started(rows, 1)
        self.assertEqual({r["seed"] for r in rows}, {"1"})
        self.assertEqual([int(r["phase"]) for r in rows][0], PLAYING)
        self.assertEqual(int(rows[-1]["phase"]), WON)
        # C13 贴地走：整局每一拍的 cam_y 恒为 0
        self.assertTrue(all(abs(float(r["cam_y"])) < 1e-6 for r in frames if r["cam_y"] != ""))
        # B3 节拍器：健康回放上整局零欠载；g1_lake 的 rollout 1 首三块（0.66/0.77/0.84 s，24 fps 突发）
        # 最多触发一到两次过载收口，不应出现旧节拍器的几十帧误丢
        self.assertEqual(int(session["underruns"]), 0)
        self.assertLessEqual(int(session["dropped_frames_client"]), 24)
        # Elapsed time only goes forward, the fixes come one at a time, each inside the fix radius
        elapsed = [float(r["elapsed_s"]) for r in rows]
        self.assertEqual(elapsed, sorted(elapsed))
        self.assertLess(elapsed[-1], 150.0)
        fixed = [int(r["fixed"]) for r in rows]
        self.assertEqual(fixed, sorted(fixed))
        self.assertEqual(fixed[-1], 3)
        self.assertEqual([b - a for a, b in zip(fixed, fixed[1:]) if b != a], [1, 1, 1])
        for a, b in zip(rows, rows[1:]):
            if int(b["fixed"]) != int(a["fixed"]):
                newly = [i for i in range(3) if b[f"b{i}_fixed"] == "1" and a[f"b{i}_fixed"] == "0"]
                self.assertEqual(len(newly), 1)
                self.assertLess(float(b[f"b{newly[0]}_distance"]), 4.0)
                self.assertEqual(b["fix_held"], "1")                # F was down on that tick
        self.assertLess(float(rows[-1]["home_distance"]), 6.0)
        # The signal meter is empty once everything is fixed
        self.assertEqual(int(rows[-1]["signal_bars"]), 0)
        # The trail grew along the way
        self.assertGreater(float(rows[-1]["distance_walked"]), 60.0)

    async def test_timeout(self):
        code, out, rows, _, _ = await self.play(mock.Config(), "--seed", "1", "--time-limit", "8", cap=30)
        self.assertIn("游戏：最后的一局输，时间到了", out)
        self.assert_started(rows, 1)
        self.assertEqual(int(rows[-1]["phase"]), LOST)
        # The game is lost on the first tick past the limit. The CSV has three decimals, so 8.000 means
        # "just past 8.0" on some runs and 8.018 on others: don't ask for strictly greater than 8.0
        self.assertGreaterEqual(float(rows[-1]["elapsed_s"]), 8.0)
        self.assertLess(float(rows[-1]["elapsed_s"]), 8.4)          # rows come every 0.1 s
        self.assertLess(int(rows[-1]["fixed"]), 3)
        self.assertEqual(float(rows[-1]["remaining_s"]), 0.0)

    async def test_reset_starts_a_new_game(self):
        # No seed given: every game gets its own
        code, out, rows, _, _ = await self.play(mock.Config(), "--script-reset", "6", cap=16)
        self.assertIn("一共开了 2 局", out)
        self.assert_started(rows, 2)
        self.assertEqual(len({r["seed"] for r in rows}), 2)
        starts = [i for i, r in enumerate(rows) if float(r["elapsed_s"]) == 0.0]
        # The reset comes 6 s after the first neural frame; the game starts about a second later, at the first
        # frame of the new rollout, so the first game was cut a little past 5 s
        self.assertGreater(float(rows[starts[1] - 1]["elapsed_s"]), 4.5)
        self.assertLess(float(rows[starts[1] - 1]["elapsed_s"]), 7.0)
        self.assertEqual(int(rows[starts[1]]["fixed"]), 0)                  # the new game starts clean

    async def test_engine_restart_starts_a_new_game(self):
        # The mock ends a rollout after 160 frames (10 s) and starts another, as the engine does at 361
        code, out, rows, _, _ = await self.play(mock.Config(rollout_frames=160), cap=18)
        self.assertIn("一共开了 2 局", out)
        self.assert_started(rows, 2)
        self.assertEqual(len({r["seed"] for r in rows}), 2)
        starts = [i for i, r in enumerate(rows) if float(r["elapsed_s"]) == 0.0]
        self.assertGreater(float(rows[starts[1] - 1]["elapsed_s"]), 7.0)
        self.assertEqual(int(rows[starts[1]]["fixed"]), 0)

    async def test_telescope_and_post_validate(self):
        # 2× 望远镜 + C2 后处理 + 前景在 Vulkan 验证层下零报错
        code, out, rows, _, _ = await self.play(
            mock.Config(), "--seed", "1", "--script-zoom", "2", "--time-limit", "5", "--validate", cap=20)
        self.assertEqual(int(rows[-1]["phase"]), LOST)
        self.assertNotIn("VUID", out)
        self.assertNotIn("Validation Error", out)


if __name__ == "__main__":
    unittest.main()
