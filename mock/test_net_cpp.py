"""The renderer's NetClient against the mock bridge.

A MockServer runs in this process and renderer/build/penelopeia_net_test next to it in a subprocess:
the client has to get HELLO, get a PONG for its PING, send CONTROL at 60 Hz, receive frames, and make
the server end the stream with CTRL_QUIT. Without the binary the test is skipped.

    python3 -m unittest discover -s mock -v
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent / "protocol", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mock_bridge as mock  # noqa: E402
import wire  # noqa: E402

BINARY = _HERE.parent / "renderer" / "build" / "penelopeia_net_test"


class NetClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_connects_controls_and_quits(self):
        if not BINARY.exists():
            if os.environ.get("PENELOPEIA_REQUIRE_BINARY"):
                self.fail(f"{BINARY} 不存在：渲染器没有构建")
            self.skipTest("渲染器没有构建：先按 AGENTS.md 里的命令构建它")
        server = mock.MockServer(mock.Config(width=320, height=180, scene="测试卡"))
        port = await server.start(port=0)
        try:
            proc = await asyncio.create_subprocess_exec(
                str(BINARY), "127.0.0.1", str(port), "1.2",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), 30)
        finally:
            await server.stop()
        self.assertEqual(proc.returncode, 0, err.decode())
        got = json.loads(out.decode())

        hello = got["hello"]
        self.assertEqual((hello["protocol_version"], hello["width"], hello["height"],
                          hello["frames_per_chunk"], hello["codec"], hello["scene"], hello["prompt"]),
                         (wire.VERSION, 320, 180, 16, wire.CODEC_RAW, "测试卡", ""))
        self.assertEqual(float(hello["fps"]), 16.0)
        self.assertGreaterEqual(got["frames"], 4)
        self.assertGreaterEqual(got["offset_samples"], 3, got)          # 5 a second for 1.2 s
        self.assertGreater(got["rtt_min_ns"], 0)
        # The offset is not 0 even on one Mac: time.monotonic_ns() is CLOCK_UPTIME_RAW (no sleep)
        # and the C++ steady_clock is CLOCK_MONOTONIC_RAW (with sleep), so they differ by every
        # sleep since boot. What matters is that the estimate holds still from one PING to the next.
        self.assertLess(got["offset_max_ns"] - got["offset_min_ns"], 20_000_000, got)
        self.assertTrue(got["disconnected"], got)

        # The last CONTROL the server saw is the one carrying the quit flag.
        last = server.last_control
        self.assertEqual((last["seq"], last["flags"]), (got["controls_sent"], wire.CTRL_QUIT))
        self.assertGreaterEqual(server.stats["pings"], 3)
        # W was held across chunk starts, so some chunk was generated with forward speed.
        self.assertTrue(any(a["axes"]["forward"] > 0 for a in server.acks), list(server.acks))


if __name__ == "__main__":
    unittest.main()
