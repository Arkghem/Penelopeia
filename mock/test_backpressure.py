"""Tests for protocol/backpressure.py (B1): the one rule the real bridge and the mock share.
Standard library only.

    python3 -m unittest mock/test_backpressure.py -v
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol"))
import backpressure  # noqa: E402
import wire  # noqa: E402


def control(flags=0, depth=0, target=12):
    return {"type": wire.T_CONTROL, "flags": flags, "buffer_depth": depth, "buffer_target": target}


class RuleTests(unittest.TestCase):
    def test_no_control_goes(self):
        bp = backpressure.Backpressure()
        self.assertEqual(bp.hold(time.monotonic()), (0.0, ""))

    def test_pause_holds_until_the_flag_clears(self):
        bp = backpressure.Backpressure()
        now = time.monotonic()
        bp.on_control(control(wire.CTRL_PAUSE, depth=3), now)
        self.assertEqual(bp.hold(now), (backpressure.POLL_S, "pause"))
        # a pause may be long: the client keeps saying so (a CONTROL every display frame)
        for t in (1.0, 15.0, 30.0):
            bp.on_control(control(wire.CTRL_PAUSE, depth=3), now + t)
            self.assertEqual(bp.hold(now + t), (backpressure.POLL_S, "pause"))
        bp.on_control(control(0, depth=3), now + 31.0)
        self.assertEqual(bp.hold(now + 31.0), (0.0, ""))
        # a pause with no target (an old client) still holds: the pause does not need the target
        bp.on_control(control(wire.CTRL_PAUSE, depth=3, target=0), now + 32.0)
        self.assertEqual(bp.hold(now + 32.0)[1], "pause")

    def test_depth_holds_until_it_drains(self):
        bp = backpressure.Backpressure(margin_frames=4)
        now = time.monotonic()
        bp.on_control(control(depth=16), now)                  # target + margin: not deeper, go
        self.assertEqual(bp.hold(now), (0.0, ""))
        bp.on_control(control(depth=17), now)                  # one deeper: hold
        self.assertEqual(bp.hold(now), (backpressure.POLL_S, "depth"))
        bp.on_control(control(depth=9), now)
        self.assertEqual(bp.hold(now), (0.0, ""))
        bp.on_control(control(depth=13, target=40), now)       # the client's own target, not a constant
        self.assertEqual(bp.hold(now), (0.0, ""))
        bp2 = backpressure.Backpressure(margin_frames=0)
        bp2.on_control(control(depth=13), now)
        self.assertEqual(bp2.hold(now), (backpressure.POLL_S, "depth"))

    def test_target_zero_never_holds_by_depth(self):
        bp = backpressure.Backpressure()
        now = time.monotonic()
        bp.on_control(control(depth=90, target=0), now)        # an old client does not say its target
        self.assertEqual(bp.hold(now), (0.0, ""))

    def test_a_stale_control_does_not_hold(self):
        bp = backpressure.Backpressure(stale_s=2.0)
        now = time.monotonic()
        bp.on_control(control(wire.CTRL_PAUSE, depth=40), now)
        self.assertEqual(bp.hold(now + 1.5)[1], "pause")
        self.assertEqual(bp.hold(now + 2.5), (0.0, ""))        # the client stopped: fail open
        bp.on_control(control(0, depth=40), now + 3.0)
        self.assertEqual(bp.hold(now + 3.0)[1], "depth")
        self.assertEqual(bp.hold(now + 6.0), (0.0, ""))

    def test_disconnect_goes(self):
        bp = backpressure.Backpressure()
        now = time.monotonic()
        bp.on_control(control(wire.CTRL_PAUSE), now)
        bp.on_disconnect(now + 0.1)
        self.assertEqual(bp.hold(now + 0.1), (0.0, ""))

    def test_block_waits_and_records_one_wait(self):
        bp = backpressure.Backpressure()
        now = time.monotonic()
        bp.on_control(control(wire.CTRL_PAUSE), now)
        events, out = [], []
        bp.on_event = events.append
        th = threading.Thread(target=lambda: out.append(bp.block()))
        th.start()
        time.sleep(0.08)
        self.assertTrue(th.is_alive(), "still held while the pause flag stands")
        bp.on_control(control(0), time.monotonic())
        th.join(5)
        self.assertEqual(out, ["pause"])
        self.assertFalse(th.is_alive())
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]["reason"], events[0]["depth"], events[0]["target"]), ("pause", 0, 12))
        self.assertGreaterEqual(events[0]["seconds"], 0.07)
        self.assertEqual(bp.stats["pause_waits"], 1)
        self.assertGreaterEqual(bp.stats["pause_s"], 0.07)
        self.assertEqual(bp.stats["depth_waits"], 0)

    def test_block_returns_when_asked_to_stop(self):
        """The bridge is stopping while the client is paused: the generation thread must come back."""
        bp = backpressure.Backpressure()
        bp.on_control(control(wire.CTRL_PAUSE), time.monotonic())
        stop = threading.Event()
        out = []
        th = threading.Thread(target=lambda: out.append(bp.block(stop)))
        th.start()
        time.sleep(0.05)
        stop.set()
        th.join(2)
        self.assertFalse(th.is_alive())
        self.assertEqual(out, ["pause"])                       # the wait is recorded even then

    def test_block_without_a_wait_records_nothing(self):
        bp = backpressure.Backpressure()
        events = []
        bp.on_event = events.append
        self.assertEqual(bp.block(), "")
        self.assertEqual(events, [])

    def test_summary_and_the_line(self):
        bp = backpressure.Backpressure()
        now = time.monotonic()
        bp.note_wait("pause", 1.25, now)
        bp.note_wait("depth", 0.5, now)
        bp.on_control(control(depth=21), now)
        s = bp.summary()
        self.assertEqual((s["waits"], s["pause_waits"], s["depth_waits"]), (2, 1, 1))
        self.assertAlmostEqual(s["wait_s"], 1.75, places=2)
        self.assertEqual(s["max_depth"], 21)
        line = backpressure.describe(s)
        for text in ("waits 2 (pause 1, depth 1)", "deepest buffer 21 frames"):
            self.assertIn(text, line)


if __name__ == "__main__":
    unittest.main()
