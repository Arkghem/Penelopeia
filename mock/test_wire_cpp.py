"""The renderer's C++ codec against protocol/wire.py.

It runs renderer/build/penelopeia_wire_test, so the renderer has to be built first (the command is
in AGENTS.md); without the binary these tests are skipped.

    python3 -m unittest discover -s mock -v
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent / "protocol", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import wire  # noqa: E402

BINARY = _HERE.parent / "renderer" / "build" / "penelopeia_wire_test"


def body(message: bytes) -> bytes:
    """Strip the length prefix."""
    return message[4:]


def f32(x) -> float:
    """What a float32 holds, as a double: both sides compare float32 fields."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def as_cpp(m: dict) -> dict:
    """What wire.decode() returned, reshaped to what the C++ side prints."""
    out = dict(m)
    for key, value in m.items():
        if isinstance(value, float):
            out[key] = "nan" if math.isnan(value) else f32(value)
    if m["type"] == wire.T_FRAME:
        out["data_hex"] = out.pop("data").hex()
    elif m["type"] == wire.T_ACK:
        out.pop("onset")
        for key in ("onset_slot", "onset_slot_vis", "onset_idx", "onset_idx_vis"):
            if out[key] is None:
                out[key] = wire.NONE_U8
        out["n_poses"] = len(out["poses"])
        out["poses"] = [f32(v) for pose in out["poses"] for v in pose]     # the echo's poses, flat like CONTROL's
    elif m["type"] == wire.T_CONTROL:
        out["poses"] = [f32(v) for pose in out["poses"] for v in pose]     # the C++ stores them flat
    elif m["type"] == wire.T_HELLO and out["intrinsics"] is not None:
        out["intrinsics"] = [f32(v) for v in out["intrinsics"]]
    elif "raw" in out:
        out["raw_hex"] = out.pop("raw").hex()
    return out


def same(got, want) -> bool:
    """One value of a decoded line against what it should be."""
    if isinstance(want, dict):
        return (isinstance(got, dict) and got.keys() == want.keys()
                and all(same(got[k], want[k]) for k in want))
    if isinstance(want, list):
        return (isinstance(got, list) and len(got) == len(want)
                and all(same(g, w) for g, w in zip(got, want)))
    if isinstance(want, float):
        # the C++ prints a float32 with 9 significant digits; back through float32 it is exact
        return f32(got) == want
    return got == want


class CppWireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BINARY.exists():
            # ctest 里要求程序在：那是渲染器自己的构建，缺了就是没构建成功
            if os.environ.get("PENELOPEIA_REQUIRE_BINARY"):
                raise AssertionError(f"{BINARY} 不存在：渲染器没有构建")
            raise unittest.SkipTest("渲染器没有构建：先按 AGENTS.md 里的命令构建它")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "stream.bin"

    def decode(self, data: bytes, chunk: int | None = None):
        """Runs `wire_test decode` on data, fed in pieces of `chunk` bytes; returns the run and the lines."""
        self.path.write_bytes(data)
        args = [str(BINARY), "decode", str(self.path)] + ([str(chunk)] if chunk else [])
        run = subprocess.run(args, capture_output=True, text=True, timeout=60)
        return run, [json.loads(line) for line in run.stdout.splitlines()]

    def emit(self):
        """Runs `wire_test emit`; returns the run and the bytes it wrote."""
        run = subprocess.run([str(BINARY), "emit", str(self.path)], capture_output=True, text=True,
                             timeout=60)
        return run, self.path.read_bytes()

    def assert_lines(self, got: list, want: list):
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertEqual(g.keys(), w.keys())
            for key in w:
                self.assertTrue(same(g[key], w[key]), f"{key}: C++ 给 {g[key]!r}，wire.py 给 {w[key]!r}")

    def test_cpp_decodes_what_python_encodes(self):
        raw = bytes(range(24))            # a 4x2 raw RGB frame
        jpeg = bytes(range(97)) * 3
        axes = [0.0, -1.0, 0.25, 0.5, -0.125, 1.0]
        keys = wire.KEY_BITS["KeyW"] | wire.KEY_BITS["KeyD"] | wire.KEY_BITS["ShiftLeft"]
        messages = [
            wire.encode_hello(832, 464, 16, 16, wire.CODEC_JPEG, scene="lake 湖",
                              prompt='a "serene" lakeside\nscene', t_send=1_000_000_007,
                              unix_ms=1796642115108),
            wire.encode_hello(832, 464, 16, 16, wire.CODEC_JPEG, scene="castle", prompt="", flags=2,
                              intrinsics=(502.912, 486.338, 415.778, 231.785)),
            wire.encode_frame(0, 0, 16, 832, 464, wire.CODEC_RAW, raw, t_gen_start=5, t_ready=6, t_send=7),
            wire.encode_frame(7, 5, 16, 832, 464, wire.CODEC_JPEG, jpeg, t_gen_start=-9,
                              t_ready=10 ** 18, t_send=11),
            wire.encode_stats(7, 1, 2, 3, math.nan, 16, dropped_chunks=2, queue_chunks=3,
                              vram_used_mb=29761, vram_total_mb=32149, t_send=4),
            wire.encode_stats(8, 1, 2, 3, 0.9876543, 13, t_send=4),
            wire.encode_ack(9, None, 0, 42, 62.5, axes),
            wire.encode_ack(9, 77, wire.ACK_RESET | wire.ACK_FIRST, 42, 62.5, axes, onset_slot=2,
                            onset_idx=5, onset_slot_vis=1, onset_idx_vis=9, time_scale=0.9),
            wire.encode_ack(10, 77, wire.ACK_FIRST, 42, 62.5, axes, applied_t_client=-98_765_432_109,
                            poses=[[i * 0.25 - 3.0 for i in range(16)], [float(i == j) for i in range(4) for j in range(4)]]),
            wire.encode_control(5, keys=keys, dx=1.5, dy=-2.25, flags=wire.CTRL_RESET, buffer_depth=8,
                                t_client=123456789, buffer_target=12),
            wire.encode_control(6, poses=[list(range(16)), [i * 0.5 for i in range(16)]], t_client=1),
            wire.encode_ping(11, t_send=99),
            wire.encode_pong({"t_send": 99, "id": 11}, t_recv=100),
            wire.encode_log("hello 你好", 3),
            wire._msg(0x7F, b"abc"),                                    # a type this build does not know
            wire._msg(wire.T_PING, wire._PING.pack(5, 6) + b"tail"),    # bytes after the fields are ignored
        ]
        stream = b"".join(messages)
        want = [as_cpp(wire.decode(body(m))) for m in messages]
        # whole, one byte at a time, in arbitrary pieces: the stream splitter must reassemble all of them
        for chunk in (None, 1, 7):
            with self.subTest(chunk=chunk):
                run, got = self.decode(stream, chunk)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assert_lines(got, want)

    def test_python_decodes_what_cpp_encodes(self):
        run, stream = self.emit()
        self.assertEqual(run.returncode, 0, run.stderr)
        got = wire.MessageReader().feed(stream)
        keys = (1 << 0) | (1 << 3) | (1 << 10)          # W, D, Shift
        poses = [float(i) * 0.5 for i in range(32)]        # two matrices, filled straight through
        want = [
            {"type": wire.T_CONTROL, "seq": 5, "t_client": 123456789, "keys": keys, "buffer_depth": 8,
             "dx": 1.5, "dy": -2.25, "flags": wire.CTRL_RESET, "n_poses": 0, "buffer_target": 12, "poses": []},
            {"type": wire.T_CONTROL, "seq": 6, "t_client": 123456789, "keys": keys, "buffer_depth": 8,
             "dx": 1.5, "dy": -2.25, "flags": wire.CTRL_POSES, "n_poses": 2, "buffer_target": 12,
             "poses": [poses[:16], poses[16:]]},
            {"type": wire.T_PING, "t_send": 99, "id": 7},
            {"type": wire.T_LOG, "level": 3, "text": '渲染器 启动 "ok"\n第二行'},
        ]
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertEqual(g.keys(), w.keys())
            for key in w:
                self.assertTrue(same(g[key], w[key]), f"{key}: wire.py 给 {g[key]!r}，期望 {w[key]!r}")

    def test_rejects_broken_messages(self):
        cases = {
            "wrong version": wire._LEN.pack(3) + b"\x02\x01\x00",
            "shorter than the header": wire._LEN.pack(2) + b"\x01\x02",
            "shorter than its fields": wire._msg(wire.T_PONG, b"\x00" * 10),
            # the ACK echo says four poses but carries one
            "ack echo shorter than its poses": wire._msg(
                wire.T_ACK, body(wire.encode_ack(3, None, 0, 1, 250.0, [0] * 6))[wire._HEAD.size:]
                + wire._ACK_ECHO.pack(5, 4) + bytes(64)),
            "over the payload limit": wire._LEN.pack(wire.MAX_PAYLOAD + 1),
        }
        for name, stream in cases.items():
            with self.subTest(name):
                run, _ = self.decode(stream)
                self.assertEqual(run.returncode, 3, run.stderr)


if __name__ == "__main__":
    unittest.main()
