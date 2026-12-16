"""Tests for protocol/wire.py and mock/mock_bridge.py. CPU only, standard library only.

    python3 -m unittest discover -s mock -v
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import statistics
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent / "protocol", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mock_bridge as mock  # noqa: E402
import wire  # noqa: E402


def body(message: bytes) -> bytes:
    """Strip the length prefix."""
    return message[4:]


def rgb(colour) -> bytes:
    return bytes(colour)


class WireTests(unittest.TestCase):
    def test_hello_roundtrip(self):
        # flags 取 4：bit 0 现在是“末尾带着内参”，不带内参的 HELLO 不能置它
        m = wire.decode(body(wire.encode_hello(832, 464, 16.1, 16, wire.CODEC_JPEG, "lake", "石殿", 4, 123, 456)))
        self.assertEqual(m["type"], wire.T_HELLO)
        self.assertEqual(m["protocol_version"], 1)
        self.assertEqual((m["width"], m["height"], m["frames_per_chunk"]), (832, 464, 16))
        self.assertAlmostEqual(m["fps"], 16.1, places=5)
        self.assertEqual((m["codec"], m["flags"], m["t_send"], m["unix_ms"]), (wire.CODEC_JPEG, 4, 123, 456))
        self.assertIsNone(m["intrinsics"])
        self.assertEqual((m["scene"], m["prompt"]), ("lake", "石殿"))

    def test_hello_intrinsics(self):
        # 场景的内参跟在场景和提示词后面（引擎的六个示例场景内参不一样）；不给就没有，flags 里也没有那一位
        k = (502.912, 486.338, 415.778, 231.785)
        m = wire.decode(body(wire.encode_hello(832, 464, 16, 16, wire.CODEC_JPEG, "castle", "", flags=2, intrinsics=k)))
        self.assertEqual(m["flags"], 2 | wire.HELLO_INTRINSICS)
        self.assertEqual(len(m["intrinsics"]), 4)
        for got, want in zip(m["intrinsics"], k):
            self.assertAlmostEqual(got, want, places=3)                 # 线上是 float32
        self.assertEqual((m["scene"], m["prompt"]), ("castle", ""))
        plain = wire.decode(body(wire.encode_hello(832, 464, 16, 16, scene="castle", prompt="x")))
        self.assertIsNone(plain["intrinsics"])
        self.assertEqual(plain["flags"], 0)
        short = body(wire.encode_hello(832, 464, 16, 16, intrinsics=k))[:-4]
        with self.assertRaises(wire.ProtocolError):                    # 说带着、消息却短了：报错，不当作没有
            wire.decode(short)
        with self.assertRaises(ValueError):                            # 内参不合理：编码时就拒掉
            wire.encode_hello(832, 464, 16, 16, intrinsics=(0.0, 486.0, 415.8, 231.8))

    def test_frame_roundtrip_sets_first_flag(self):
        data = bytes(range(256)) * 40
        first = wire.decode(body(wire.encode_frame(3, 0, 16, 832, 464, wire.CODEC_JPEG, data, 10, 20, 30)))
        other = wire.decode(body(wire.encode_frame(3, 5, 16, 832, 464, wire.CODEC_JPEG, data, 10, 25, 35)))
        self.assertEqual((first["type"], first["chunk"], first["idx"], first["stride"]), (wire.T_FRAME, 3, 0, 16))
        self.assertEqual((first["width"], first["height"], first["codec"]), (832, 464, wire.CODEC_JPEG))
        self.assertEqual((first["t_gen_start"], first["t_ready"], first["t_send"]), (10, 20, 30))
        self.assertEqual((first["payload_len"], first["data"]), (len(data), data))
        self.assertEqual(first["flags"], wire.FRAME_FIRST_OF_CHUNK)
        self.assertEqual((other["flags"], other["idx"]), (0, 5))

    def test_stats_and_ack_roundtrip(self):
        s = wire.decode(body(wire.encode_stats(7, 1, 2, 3, 0.98, 16, dropped_chunks=2, queue_chunks=1,
                                                vram_used_mb=26400, vram_total_mb=32607, t_send=4)))
        self.assertEqual((s["type"], s["chunk"]), (wire.T_STATS, 7))
        self.assertEqual((s["t_gen_start"], s["t_dit_end"], s["t_decode_end"], s["t_send"]), (1, 2, 3, 4))
        self.assertAlmostEqual(s["s_per_chunk"], 0.98, places=6)
        self.assertEqual((s["frames"], s["dropped_chunks"], s["queue_chunks"]), (16, 2, 1))
        self.assertEqual((s["vram_used_mb"], s["vram_total_mb"]), (26400, 32607))
        a = wire.decode(body(wire.encode_ack(4, 9, wire.ACK_FIRST, 100, 250.0, [0.5, 0, 0, 0, 0, 0],
                                             onset_slot=0, onset_idx=0)))
        self.assertEqual(a["onset"], {"seq": 9, "slot": 0, "idx": 0, "slot_vis": None, "idx_vis": None})
        self.assertEqual((a["forward"], a["flags"], a["t_sample"], a["chunk"]), (0.5, wire.ACK_FIRST, 100, 4))
        self.assertAlmostEqual(a["slot_ms"], 250.0, places=4)
        none = wire.decode(body(wire.encode_ack(5, None, 0, 200, 250.0, [0] * 6)))
        self.assertIsNone(none["onset"])
        self.assertEqual(none["onset_seq"], wire.NONE_U32)

    def test_ack_echo(self):
        # A chunk generated with the poses of a client CONTROL echoes them and that CONTROL's t_client,
        # so the client knows where its next window of camera motion starts. A server that only knows
        # keys sends the fixed 53 bytes; whether there is an echo is read off the length.
        eye = [[float(i == j) for j in range(4)] for i in range(4)]
        poses = [[float(i + 16 * k) / 8 for i in range(16)] for k in range(4)]   # multiples of 1/8 are exact in float32
        m = wire.decode(body(wire.encode_ack(10, 77, wire.ACK_FIRST, 100, 250.0, [0.5, 0, 0, 0, 0, 0],
                                             applied_t_client=-98_765_432_109, poses=poses)))
        self.assertEqual(m["applied_t_client"], -98_765_432_109)
        self.assertEqual((m["n_poses"], m["poses"]), (4, poses))
        self.assertEqual((m["forward"], m["onset"]["seq"], m["flags"]), (0.5, 77, wire.ACK_FIRST))   # the fixed part is where it was
        fixed = lambda **kw: body(wire.encode_ack(10, 77, 0, 100, 250.0, [0] * 6, **kw))[wire._HEAD.size:]   # without the common header
        self.assertEqual(len(fixed(applied_t_client=5, poses=poses)), 53 + 9 + 4 * 64)
        self.assertEqual(len(fixed()), 53)                                   # no echo for a keys-only server
        single = wire.decode(body(wire.encode_ack(6, None, 0, 200, 250.0, [0] * 6, applied_t_client=1, poses=[eye])))
        eye_flat = [v for row in eye for v in row]
        self.assertEqual((single["n_poses"], single["poses"]), (1, [eye_flat]))   # each pose is flat, like CONTROL's
        plain = wire.decode(body(wire.encode_ack(5, None, 0, 200, 250.0, [0] * 6)))
        self.assertEqual((plain["applied_t_client"], plain["n_poses"], plain["poses"]), (None, 0, []))
        # an echo with fewer bytes than its poses says so; poses without the CONTROL they came from are a bug
        with self.assertRaises(struct.error):
            wire.decode(wire._HEAD.pack(wire.VERSION, wire.T_ACK, 0) + fixed() + wire._ACK_ECHO.pack(5, 4) + bytes(64))
        with self.assertRaises(wire.ProtocolError):
            wire.encode_ack(5, None, 0, 200, 250.0, [0] * 6, poses=poses)

    def test_control_roundtrip_with_poses(self):
        eye = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        m = wire.decode(body(wire.encode_control(3, wire.KEY_BITS["KeyW"] | wire.KEY_BITS["ShiftLeft"], 12.5,
                                                 -3.0, buffer_depth=17, poses=[eye, eye], t_client=99,
                                                 buffer_target=12)))
        self.assertEqual((m["type"], m["seq"], m["t_client"], m["buffer_depth"]), (wire.T_CONTROL, 3, 99, 17))
        self.assertEqual(m["buffer_target"], 12)
        self.assertEqual((m["keys"], m["dx"], m["dy"]),
                         (wire.KEY_BITS["KeyW"] | wire.KEY_BITS["ShiftLeft"], 12.5, -3.0))
        self.assertEqual((m["flags"], m["n_poses"]), (wire.CTRL_POSES, 2))
        self.assertEqual(m["poses"][0][:4], [1.0, 0.0, 0.0, 0.0])
        plain = wire.decode(body(wire.encode_control(4)))
        self.assertEqual((plain["keys"], plain["flags"], plain["n_poses"], plain["poses"]), (0, 0, 0, []))
        self.assertEqual((plain["buffer_depth"], plain["buffer_target"]), (0, 0))   # B1: the last u16 is the target, 0 by default
        self.assertNotIn("reserved", plain)

    def test_ping_pong_offset(self):
        ping = wire.decode(body(wire.encode_ping(7, t_send=1_000_000_000)))
        pong = wire.decode(body(wire.encode_pong(ping, t_recv=9_000_000_500)))
        est = wire.OffsetEstimator()
        rtt, offset = est.add(ping, pong, t_now=2_000_000_000)  # the reply came back 1 s after the ping left
        self.assertEqual(rtt, 1_000_000_000)
        self.assertEqual(offset, 9_000_000_500 - (1_000_000_000 + 500_000_000))
        self.assertEqual((est.best_rtt_ns, est.offset_ns, est.samples), (rtt, offset, 1))
        with self.assertRaises(wire.ProtocolError):
            est.add(ping, dict(pong, id=8), t_now=2_000_000_000)

    def test_unknown_type_and_trailing_bytes(self):
        unknown = wire._HEAD.pack(wire.VERSION, 0x7F, 0) + b"whatever"
        self.assertEqual(wire.decode(unknown), {"type": 0x7F, "raw": b"whatever"})
        padded = body(wire.encode_frame(0, 1, 16, 4, 4, wire.CODEC_RAW, bytes(48), 1, 2, 3)) + b"future-field"
        m = wire.decode(padded)  # bytes after the fields this build knows are ignored
        self.assertEqual((m["idx"], m["data"]), (1, bytes(48)))
        with self.assertRaises(wire.ProtocolError):
            wire.decode(wire._HEAD.pack(99, wire.T_PING, 0) + bytes(12))
        with self.assertRaises(wire.ProtocolError):
            wire.decode(b"\x01")

    def test_reader_reassembles_fragments(self):
        rng = random.Random(3)
        messages = [wire.encode_hello(64, 36, 16, 16),
                    wire.encode_frame(0, 0, 16, 64, 36, wire.CODEC_RAW, bytes(64 * 36 * 3), 1, 2),
                    wire.encode_control(1, keys=1), wire.encode_ping(1), wire.encode_log("hi", 2)]
        stream = b"".join(messages)
        rd, got, i = wire.MessageReader(), [], 0
        while i < len(stream):  # arbitrary fragmentation, including splits inside a header
            n = rng.randint(1, 9000)
            got.extend(rd.feed(stream[i:i + n]))
            i += n
        self.assertEqual([m["type"] for m in got],
                         [wire.T_HELLO, wire.T_FRAME, wire.T_CONTROL, wire.T_PING, wire.T_LOG])
        self.assertEqual((got[1]["data"], got[4]["text"]), (bytes(64 * 36 * 3), "hi"))
        with self.assertRaises(wire.ProtocolError):
            wire.MessageReader().feed((wire.MAX_PAYLOAD + 1).to_bytes(4, "little"))

    def test_key_bits(self):
        self.assertEqual(wire.keys_to_bits(["KeyW", "ShiftRight"]),
                         wire.KEY_BITS["KeyW"] | wire.KEY_BITS["ShiftLeft"])
        # both Shift names are one bit on the wire, and that bit names both of them: the engine's
        # InputState only knows ShiftLeft and ShiftRight, so a bare "Shift" would never make it run
        self.assertEqual(wire.keys_to_bits(["ShiftLeft", "ShiftRight"]), 1 << 10)
        self.assertEqual(wire.bits_to_keys(wire.KEY_BITS["ShiftRight"]), {"ShiftLeft", "ShiftRight"})
        self.assertEqual(wire.bits_to_keys(wire.keys_to_bits(["KeyA", "ArrowUp", "not-a-key"])),
                         {"KeyA", "ArrowUp"})

    def test_shift_runs(self):
        # the engine scales walking by 0.5 and running by 1.0 (WALK_SCALE); Shift selects the run.
        # InputState averages over the time a key was held, so each key is held for a whole chunk.
        for shift, expected in (("ShiftLeft", 1.0), ("ShiftRight", 1.0), (None, 0.5)):
            t = [100.0]
            inp = mock.HistoryInput(4, clock=lambda: t[0])
            keys = {"KeyW"} | ({shift} if shift else set())
            for _ in range(4):
                inp.update(keys)
                t[0] += 0.25
            slots, summary = inp.sample(0)
            self.assertAlmostEqual(summary["axes"]["forward"], expected, msg=str(shift))


class PlannerAndInputTests(unittest.TestCase):
    def test_jitter_statistics(self):
        rng = random.Random(7)
        plans = [mock.plan_chunk(rng, 1.0, 40.0, k, 0, 0, 0.0) for k in range(4000)]
        gens = [p.gen_s for p in plans]
        self.assertLess(abs(statistics.mean(gens) - 1.0), 0.005)
        self.assertLess(abs(statistics.stdev(gens) - 0.040), 0.004)
        exact = [mock.plan_chunk(rng, 1.0, 0.0, k, 0, 0, 0.0).gen_s for k in range(50)]
        self.assertEqual(set(exact), {1.0})

    def test_drop_and_stall_schedule(self):
        rng = random.Random(1)
        plans = [mock.plan_chunk(rng, 1.0, 0.0, k, drop_every=3, stall_every=4, stall_ms=250.0)
                 for k in range(12)]
        self.assertEqual([k for k, p in enumerate(plans) if p.drop], [2, 5, 8, 11])
        self.assertEqual([k for k, p in enumerate(plans) if p.stall_s > 0], [3, 7, 11])
        self.assertEqual(plans[3].stall_s, 0.25)

    def test_chunk_layouts(self):
        self.assertEqual(mock.chunk_groups(0, 4), [1, 4, 4, 4])
        self.assertEqual(mock.chunk_groups(5, 4), [4, 4, 4, 4])
        self.assertEqual([mock.slot_first_frame(s, True) for s in range(4)], [0, 1, 5, 9])
        self.assertEqual([mock.slot_first_frame(s, False) for s in range(4)], [0, 4, 8, 12])

    def test_history_mode_lag(self):
        t = [0.0]
        inp = mock.HistoryInput(4, clock=lambda: t[0])
        inp.update(["KeyW"], seq=1)          # W pressed at t = 0, while chunk 0 is being generated
        t[0] = 0.4
        inp.update([])                       # released after 0.4 s
        t[0] = 1.0                           # chunk 1 starts: the last second is replayed into 4 slots
        slots, summary = inp.sample(1)
        for got, want in zip([s["forward"] for s in slots], [0.5, 0.3, 0.0, 0.0]):
            self.assertAlmostEqual(got, want, places=6)  # 1.0 and 0.6 of a slot, at walking scale 0.5
        self.assertEqual(summary["onset"], dict(seq=1, slot=0, idx=0))
        self.assertFalse(summary["first"])
        self.assertAlmostEqual(summary["slot_ms"], 250.0, places=6)
        t[0] = 2.0                           # nothing is replayed twice
        slots, summary = inp.sample(2)
        self.assertEqual([s["forward"] for s in slots], [0.0] * 4)
        self.assertIsNone(summary["onset"])
        inp.update([], reset=True)           # a reset is consumed by the sample that follows it
        t[0] = 3.0
        self.assertTrue(inp.sample(3)[1]["reset"])
        self.assertFalse(inp.sample(4)[1]["reset"])


class PatternTests(unittest.TestCase):
    def test_chunk_marker_and_progress_bar(self):
        p = mock.SyntheticPattern(64, 36)
        first = p.frame(3, 0, 16, 0, 0.0)
        before = p.frame(3, 14, 16, 0, 0.0)
        last = p.frame(3, 15, 16, 0, 0.0)
        self.assertEqual({len(first), len(before), len(last)}, {64 * 36 * 3})
        self.assertEqual(first[:3], rgb(p.MARK))            # yellow edges on a chunk's first frame
        self.assertEqual(first[-3:], rgb(p.MARK))
        self.assertEqual(last[-3:], rgb(p.BACK))
        top_right = 3 * 63
        self.assertEqual(before[top_right:top_right + 3], rgb(p.BACK))   # the bar fills over the chunk
        self.assertEqual(last[top_right:top_right + 3], rgb((255, 255, 255)))
        self.assertNotEqual(last[:3], rgb(p.MARK))            # only a chunk's first frame is edged

    def test_scroll_follows_the_camera(self):
        step = mock.SyntheticPattern.step
        self.assertGreater(step(0.0, {"forward": 1.0}, 4.0), step(0.0, {"forward": 0.0}, 4.0))
        self.assertLess(step(0.0, {"forward": -1.0}, 4.0), 0.0)
        p = mock.SyntheticPattern(64, 36)
        self.assertNotEqual(p.frame(0, 1, 16, 0, 0.0), p.frame(0, 1, 16, 0, 4.0))  # the stripes moved

    def test_key_blocks(self):
        p = mock.SyntheticPattern(64, 36)
        row = (36 - p.band) * 64 * 3         # first pixel of the key row
        idle = p.frame(0, 1, 16, 0, 0.0)[row:row + 64 * 3]
        held = p.frame(0, 1, 16, wire.KEY_BITS["KeyW"], 0.0)[row:row + 64 * 3]
        self.assertNotIn(rgb((240, 240, 240)), idle)
        self.assertIn(rgb((240, 240, 240)) * 2, held)


def pose(yaw_deg: float = 0.0, dz: float = 0.0) -> list[float]:
    """A level camera's relative pose for one latent: a turn of yaw_deg about y and dz ahead."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return [c, 0.0, s, 0.0, 0.0, 1.0, 0.0, 0.0, -s, 0.0, c, dz, 0.0, 0.0, 0.0, 1.0]


def f32(v: float) -> float:
    """What the wire carries: a Python float rounded to float32."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def write_recording(root: Path, count: int = 3, frames: int = 4) -> dict:
    """A recording of `count` chunks (at least 2), `frames` frames each, in the format of PROTOCOL.md
    appendix A under `root`; the first chunk is warm-up. Returns the frames' payloads by (chunk, idx)."""
    payloads, rows = {}, []
    (root / "frames").mkdir()
    for chunk in range(count):
        warm = chunk == 0
        ready = [chunk * 1_000_000_000 + 600_000_000 + i * 100_000_000 for i in range(frames)]
        for i in range(frames):
            payloads[(chunk, i)] = bytes([chunk * 10 + i % 10]) * (8 * 6 * 3)
            (root / "frames" / f"chunk_{chunk:06d}_f{i:02d}.rgb").write_bytes(payloads[(chunk, i)])
        rows.append(dict(chunk=chunk, frames=frames, warm=warm, t_gen_start_ns=chunk * 1_000_000_000,
                         t_dit_end_ns=None if chunk == count - 1 else chunk * 1_000_000_000 + 400_000_000,
                         t_decode_end_ns=ready[0], t_ready_ns=ready,
                         s_per_chunk=None if chunk <= 1 else 1.0,     # gaps and timing can be missing
                         dropped_chunks=0, vram_used_mb=26400, vram_total_mb=32607))
    (root / "session.json").write_text(json.dumps(dict(
        protocol_version=1, width=8, height=6, fps=160, frames_per_chunk=16, codec="raw",
        scene="unit", prompt="p")))
    (root / "chunks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return payloads


class Client:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.messages: list[dict] = []
        self.eof = False
        self.offset = wire.OffsetEstimator()
        self._task = asyncio.create_task(self._read())

    async def _read(self):
        rd = wire.MessageReader()
        try:
            while True:
                data = await self.reader.read(1 << 16)
                if not data:
                    self.eof = True
                    return
                self.messages.extend(rd.feed(data))
        except (asyncio.IncompleteReadError, ConnectionResetError):
            self.eof = True

    def of(self, mtype: int) -> list[dict]:
        return [m for m in self.messages if m["type"] == mtype]

    async def until(self, condition, timeout: float = 5.0):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not condition():
            if loop.time() > deadline:
                raise AssertionError("timed out waiting for the condition")
            await asyncio.sleep(0.005)

    async def ping(self, pid: int):
        raw = wire.encode_ping(pid)      # decode the very bytes that go out: t_send must match
        ping = wire.decode(body(raw))
        self.writer.write(raw)
        await self.writer.drain()
        await self.until(lambda pid=pid: any(p["id"] == pid for p in self.of(wire.T_PONG)))
        return self.offset.add(ping, next(p for p in self.of(wire.T_PONG) if p["id"] == pid))

    async def hold(self, keys, seq: int, seconds: float, hz: float = 50.0, release: bool = True):
        """Report `keys` held at `hz` for `seconds`, as the renderer's input loop will."""
        bits = wire.keys_to_bits(keys)
        loop = asyncio.get_running_loop()
        end = loop.time() + seconds
        while loop.time() < end:
            self.writer.write(wire.encode_control(seq, keys=bits))
            await self.writer.drain()
            await asyncio.sleep(1.0 / hz)
        if release:
            self.writer.write(wire.encode_control(seq))

    async def close(self):
        self._task.cancel()
        self.writer.close()
        try:
            await self.writer.wait_closed()
        except (ConnectionResetError, BrokenPipeError):
            pass


class ServerCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.srv = None
        self.clients: list[Client] = []

    async def asyncTearDown(self):
        for c in self.clients:
            await c.close()
        if self.srv is not None:
            await self.srv.stop()

    async def start(self, **overrides) -> int:
        self.srv = mock.MockServer(mock.Config(**overrides))
        return await self.srv.start(port=0)

    async def connect(self, port: int) -> Client:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        client = Client(reader, writer)
        self.clients.append(client)
        return client


class StreamTests(ServerCase):
    async def test_stream_shape(self):
        port = await self.start(width=64, height=36, fps=100, frames_per_chunk=16, gen_ms=160)
        c = await self.connect(port)
        await c.until(lambda: len(c.of(wire.T_STATS)) >= 5)
        hello = c.messages[0]
        self.assertEqual((hello["type"], hello["width"], hello["height"]), (wire.T_HELLO, 64, 36))
        self.assertEqual((hello["frames_per_chunk"], hello["codec"], hello["scene"]),
                         (16, wire.CODEC_RAW, "mock"))
        self.assertAlmostEqual(hello["fps"], 100.0, places=5)
        frames = c.of(wire.T_FRAME)
        ids = [(f["chunk"], f["idx"]) for f in frames]
        self.assertTrue(all(b > a for a, b in zip(ids, ids[1:])), ids)      # never out of order or repeated
        # B3b：连上时引擎正在放一轮，先发在途的那一块（mid-rollout，16 帧，不带 FIRST）。这个客户端不发
        # RESET，所以没有哪一块是新一轮的首块，都是 16 帧；带 RESET 的路径在 replay 的几条里
        self.assertEqual([f["idx"] for f in frames if f["chunk"] == 0], list(range(16)))
        self.assertEqual([f["idx"] for f in frames if f["chunk"] == 1], list(range(16)))
        self.assertEqual({len(f["data"]) for f in frames}, {64 * 36 * 3})
        self.assertTrue(all(f["t_gen_start"] <= f["t_ready"] <= f["t_send"] for f in frames))
        self.assertEqual([s["frames"] for s in c.of(wire.T_STATS)[:2]], [16, 16])
        firsts = [f for f in frames if f["flags"] & wire.FRAME_FIRST_OF_CHUNK]
        self.assertEqual([f["idx"] for f in firsts], [0] * len(firsts))
        self.assertEqual({f["data"][:3] for f in firsts}, {rgb(mock.SyntheticPattern.MARK)})  # the test card
        acks, stats = c.of(wire.T_ACK), c.of(wire.T_STATS)
        self.assertTrue({s["chunk"] for s in stats} <= {a["chunk"] for a in acks})  # every chunk is acknowledged
        self.assertIn(len(acks), (len(stats), len(stats) + 1))   # an ACK leads its chunk's STATS

    async def test_ping_offset_on_one_machine(self):
        port = await self.start(width=64, height=36, fps=100, frames_per_chunk=4, gen_ms=40)
        c = await self.connect(port)
        for pid in range(5):
            await c.ping(pid)
        self.assertLess(abs(c.offset.offset_ns), 5_000_000)      # both clocks are the same clock
        self.assertLess(c.offset.best_rtt_ns, 300_000_000)
        self.assertEqual(self.srv.stats["pings"], 5)

    async def test_control_is_consumed_by_the_next_chunk(self):
        port = await self.start(width=64, height=36, fps=50, frames_per_chunk=16)   # a chunk per 0.32 s
        c = await self.connect(port)
        await c.until(lambda: len(c.of(wire.T_ACK)) >= 2)
        acks_before = len(c.of(wire.T_ACK))
        await c.hold(["KeyW"], seq=1, seconds=0.4, release=False)
        self.assertEqual(wire.bits_to_keys(self.srv.last_control["keys"]), {"KeyW"})
        c.writer.write(wire.encode_control(1))
        await c.writer.drain()
        await c.until(lambda: any(a["onset"] for a in c.of(wire.T_ACK)), timeout=3.0)
        ack = next(a for a in c.of(wire.T_ACK) if a["onset"])
        self.assertEqual(ack["onset"]["seq"], 1)
        self.assertIn(ack["chunk"], (acks_before, acks_before + 1))   # history mode: one chunk of lag
        self.assertGreater(ack["forward"], 0.0)
        self.assertEqual(ack["onset"]["idx"] % 4, 0)
        self.assertEqual(ack["onset"]["slot"], ack["onset"]["idx"] // 4)

    async def send_poses(self, c: Client, poses, seconds: float) -> dict:
        """CONTROLs with poses at 50 Hz, as the renderer sends them with --poses. Returns {t_client: poses}."""
        sent = {}
        loop = asyncio.get_running_loop()
        end = loop.time() + seconds
        while loop.time() < end:
            t_client = wire.now_ns()
            sent[t_client] = poses
            c.writer.write(wire.encode_control(1, poses=poses, t_client=t_client))
            await c.writer.drain()
            await asyncio.sleep(0.02)
        return sent

    def stripe_step(self, frames, chunk: int, total: int) -> int | None:
        """How far the card's stripes moved between frames 5 and 6 of `chunk`, in pixels. The offset the
        card was drawn at is found by trying every multiple of the scroll speed."""
        p = mock.SyntheticPattern(64, 36)
        a = next(f for f in frames if (f["chunk"], f["idx"]) == (chunk, 5))
        b = next(f for f in frames if (f["chunk"], f["idx"]) == (chunk, 6))
        for o in range(0, p.period, 4):
            if p.frame(chunk, 5, total, 0, float(o)) == a["data"]:
                return next((step for step in (4, 8, 12)
                             if p.frame(chunk, 6, total, 0, float(o + step)) == b["data"]), None)
        return None

    async def test_poses_drive_the_card_and_are_echoed(self):
        # The newest CONTROL that carries four poses is what the chunk that starts next is made from:
        # the ACK echoes it and the card scrolls by the poses, though no key is held.
        port = await self.start(width=64, height=36, fps=100, frames_per_chunk=16, gen_ms=160)
        c = await self.connect(port)
        await c.until(lambda: len(c.of(wire.T_STATS)) >= 4)
        await asyncio.sleep(0.08)                                  # into chunk 4: the next one to start is 5
        ahead = list(wire.IDENTITY_POSE)
        ahead[11] = 0.5                                             # half speed ahead, no turn
        poses = [ahead] * 4
        sent = await self.send_poses(c, poses, 1.0)
        await c.until(lambda: len(c.of(wire.T_STATS)) >= 7)        # chunks 5 and 6 are out
        acks = {a["chunk"]: a for a in c.of(wire.T_ACK)}
        for chunk in (5, 6):
            a = acks[chunk]
            self.assertIn(a["applied_t_client"], sent)            # the CONTROL that was the newest when it started
            self.assertEqual(a["poses"], poses)                   # echoed as they were applied
            self.assertAlmostEqual(a["forward"], 0.5, places=6)   # the six axes come from the poses
            self.assertEqual(a["yaw"], 0.0)
        self.assertEqual(self.srv.last_control["keys"], 0)
        self.assertGreaterEqual(self.srv.stats["pose_chunks"], 2)
        frames = c.of(wire.T_FRAME)
        self.assertEqual(self.stripe_step(frames, 1, 16), 4)      # keys alone, nothing held: the card crawls
        for chunk in (5, 6):
            self.assertEqual(self.stripe_step(frames, chunk, 16), 8)   # half speed ahead is twice that

    async def test_reset_starts_a_new_rollout(self):
        # R ends the rollout. The chunk that follows is the first of a new one: 13 frames, ACK with
        # RESET and FIRST, identity poses whatever the CONTROL asked for, and the card back at its
        # first frame. The stream's chunk number goes on.
        port = await self.start(width=64, height=36, fps=100, frames_per_chunk=16, gen_ms=80)
        c = await self.connect(port)
        await c.until(lambda: len(c.of(wire.T_STATS)) >= 3)
        ahead = list(wire.IDENTITY_POSE)
        ahead[11] = 0.5
        c.writer.write(wire.encode_control(1, flags=wire.CTRL_RESET, poses=[ahead] * 4, t_client=777))
        await c.writer.drain()
        await c.until(lambda: any(a["flags"] & wire.ACK_RESET for a in c.of(wire.T_ACK)))
        acks = c.of(wire.T_ACK)
        i = next(i for i, a in enumerate(acks) if a["flags"] & wire.ACK_RESET)
        a = acks[i]
        k = a["chunk"]
        self.assertIn(k, (3, 4))                                   # the chunk that started after R reached the server
        self.assertEqual(a["flags"], wire.ACK_RESET | wire.ACK_FIRST)
        self.assertEqual((a["applied_t_client"], a["poses"], a["forward"]), (777, [wire.IDENTITY_POSE] * 4, 0.0))
        await c.until(lambda: len(c.of(wire.T_STATS)) >= k + 2)    # the chunk after the new rollout's first
        frames = c.of(wire.T_FRAME)
        self.assertEqual([f["idx"] for f in frames if f["chunk"] == k], list(range(13)))   # 1+4+4+4
        self.assertEqual([s["frames"] for s in c.of(wire.T_STATS) if s["chunk"] == k], [13])
        self.assertEqual(len([f for f in frames if f["chunk"] == k + 1]), 16)
        after = next(x for x in c.of(wire.T_ACK) if x["chunk"] == k + 1)
        self.assertEqual((after["flags"] & wire.ACK_FIRST, after["applied_t_client"]), (0, None))   # poses were used once
        p = mock.SyntheticPattern(64, 36)
        first = next(f for f in frames if (f["chunk"], f["idx"]) == (k, 1))
        self.assertEqual(first["data"], p.frame(k, 1, 13, 0, 8.0))  # one base step per frame from where the stream began
        self.assertEqual((self.srv.stats["resets"], self.srv.stats["pose_chunks"]), (1, 1))

    async def test_rollout_ends_after_rollout_frames(self):
        # Like the engine after --frame_num: 13 + 16 frames is past 20, so every second chunk starts a rollout
        port = await self.start(width=64, height=36, fps=100, frames_per_chunk=16, gen_ms=20, rollout_frames=20)
        c = await self.connect(port)
        await c.until(lambda: len(c.of(wire.T_STATS)) >= 5)
        stats, acks = c.of(wire.T_STATS), c.of(wire.T_ACK)
        # B3b：头一块是剩块（16 帧，计入 rollout_frames）；这个客户端不发 RESET，此后每 20 帧重开：
        # 16 + 16 过了 20，所以 chunk 2、4 是新一轮的首块（13 帧）
        self.assertEqual([s["frames"] for s in stats[:5]], [16, 16, 13, 16, 13])
        self.assertEqual([s["chunk"] for s in stats[:5]], [0, 1, 2, 3, 4])          # the number goes on
        self.assertEqual([bool(a["flags"] & wire.ACK_FIRST) for a in acks[:5]], [False, False, True, False, True])
        self.assertEqual(self.srv.stats["resets"], 0)                              # nobody pressed R

    async def test_poses_with_the_wrong_count_are_not_used(self):
        port = await self.start(width=64, height=36, fps=100, frames_per_chunk=16, gen_ms=60)
        c = await self.connect(port)
        c.writer.write(wire.encode_control(1, poses=[wire.IDENTITY_POSE] * 2, t_client=5))
        await c.writer.drain()
        with self.assertLogs(mock.log, level="WARNING") as logs:       # said once
            await c.until(lambda: len(c.of(wire.T_STATS)) >= 4)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("2 poses", logs.output[0])
        self.assertTrue(all(a["applied_t_client"] is None for a in c.of(wire.T_ACK)))   # that chunk was on keys
        self.assertEqual(self.srv.stats["pose_chunks"], 0)

    async def test_drop_every(self):
        port = await self.start(width=64, height=36, fps=100, frames_per_chunk=16, gen_ms=160, drop_every=3)
        c = await self.connect(port)
        await c.until(lambda: len(c.of(wire.T_STATS)) >= 8)
        seen = sorted({f["chunk"] for f in c.of(wire.T_FRAME)})
        self.assertEqual(seen, [0, 1, 3, 4, 6, 7])                    # 2 and 5 were dropped
        dropped = [s for s in c.of(wire.T_STATS) if s["chunk"] in (2, 5)]
        self.assertEqual([s["frames"] for s in dropped], [0, 0])      # announced, but with no frames
        self.assertGreaterEqual(self.srv.stats["chunks_dropped"], 2)
        self.assertGreaterEqual(dropped[-1]["dropped_chunks"], 2)

    async def test_jitter_shows_up_in_chunk_times(self):
        async def spread(jitter_ms: float) -> float:
            port = await self.start(width=64, height=36, fps=100, frames_per_chunk=16, gen_ms=100,
                                    jitter_ms=jitter_ms, seed=1)
            c = await self.connect(port)
            await c.until(lambda: len(c.of(wire.T_STATS)) >= 12)
            gaps = [s["s_per_chunk"] for s in c.of(wire.T_STATS)[1:]]
            await c.close()
            await self.srv.stop()
            return statistics.stdev(gaps)

        quiet, loud = await spread(0.0), await spread(60.0)
        self.assertLess(quiet, 0.02)          # only scheduler noise (a few ms on a laptop)
        self.assertGreater(loud, 0.025)       # about the 60 ms sigma

    async def test_duration_ends_the_stream(self):
        port = await self.start(width=64, height=36, fps=100, frames_per_chunk=4, gen_ms=40, duration_s=0.3)
        c = await self.connect(port)
        await c.until(lambda: c.eof, timeout=3.0)                    # the server closed the connection
        self.assertTrue(any(m.get("text", "").startswith("stream ended") for m in c.messages))

    async def test_jpeg_quality_sets_the_size(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow is not installed; the mock only needs it for --codec jpeg")

        async def median_kb(**overrides) -> float:
            port = await self.start(width=256, height=144, fps=100, frames_per_chunk=16, gen_ms=160,
                                    codec="jpeg", **overrides)
            c = await self.connect(port)
            await c.until(lambda: len(c.of(wire.T_FRAME)) >= 13)
            frames = c.of(wire.T_FRAME)
            await c.close()
            await self.srv.stop()
            self.assertEqual({(f["codec"], f["width"], f["height"]) for f in frames},
                             {(wire.CODEC_JPEG, 256, 144)})
            self.assertTrue(all(f["data"][:2] == b"\xff\xd8" for f in frames))   # complete JPEG images
            return statistics.median(len(f["data"]) for f in frames) / 1024.0

        coarse, fine = await median_kb(jpeg_quality=30), await median_kb(jpeg_quality=95)
        self.assertLess(coarse, fine)
        self.assertLess(await median_kb(jpeg_subsampling="4:2:0"), await median_kb(jpeg_subsampling="4:4:4"))
        with self.assertRaises(ValueError):
            mock.Config(codec="jpeg", jpeg_quality=0)

    async def test_replay_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            payloads = write_recording(Path(tmp))
            port = await self.start(replay=tmp, replay_timing="uniform")
            c = await self.connect(port)
            await c.until(lambda: len(c.of(wire.T_STATS)) >= 2)
            frames = c.of(wire.T_FRAME)
            self.assertEqual([(f["chunk"], f["idx"]) for f in frames],
                             [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3)])  # warm-up skipped
            self.assertTrue(all(f["data"] == payloads[(f["chunk"], f["idx"])] for f in frames))
            hello = c.messages[0]
            self.assertEqual((hello["width"], hello["height"], hello["codec"], hello["scene"]),
                             (8, 6, wire.CODEC_RAW, "unit"))
            stats = c.of(wire.T_STATS)
            self.assertEqual([(s["chunk"], s["frames"], s["vram_used_mb"]) for s in stats], [(1, 4, 26400), (2, 4, 26400)])
            self.assertTrue(math.isnan(stats[0]["s_per_chunk"]) and stats[1]["s_per_chunk"] == 1.0)
            self.assertAlmostEqual(stats[0]["t_dit_end"] - stats[0]["t_gen_start"], 400_000_000, delta=5)
            self.assertAlmostEqual(stats[0]["t_decode_end"] - stats[0]["t_gen_start"], 600_000_000, delta=5)
            self.assertEqual(stats[1]["t_dit_end"], stats[1]["t_gen_start"])  # a missing dit_end falls back
            # B3b：头一块是剩块（不带 FIRST）；这个客户端不发 RESET，所以没有哪一块是新一轮的首块；
            # 不发位姿就没有回显
            self.assertEqual([(a["chunk"], bool(a["flags"] & wire.ACK_FIRST), a["applied_t_client"], a["poses"])
                              for a in c.of(wire.T_ACK)[:2]], [(1, False, None, []), (2, False, None, [])])

    async def test_replay_echoes_the_client_poses(self):
        # A replay answers poses the way the test card does, so the renderer's reprojection can be run on
        # real pictures. Chunk 1 starts before any CONTROL can get there, so it has no echo. The RESET the
        # client sends as it connects makes chunk 2 the first of a rollout of its own: FIRST, with the
        # anchor's identity poses whatever the CONTROL asked for. A CONTROL with poses is used once, so
        # chunk 3 takes one sent after chunk 2 started: it echoes it, and its six axes come from the poses.
        # The frames are the recording's throughout.
        with tempfile.TemporaryDirectory() as tmp:
            payloads = write_recording(Path(tmp), count=4)
            port = await self.start(replay=tmp)               # a chunk every 0.1 s
            c = await self.connect(port)
            turn = pose(11.25)
            c.writer.write(wire.encode_control(1, flags=wire.CTRL_RESET, poses=[turn] * 4, t_client=55))
            await c.writer.drain()
            await c.until(lambda: len(c.of(wire.T_ACK)) >= 2)      # chunk 2 has taken the RESET's poses
            sent = await self.send_poses(c, [turn] * 4, seconds=0.03)   # two more, for chunk 3
            await c.until(lambda: len(c.of(wire.T_STATS)) >= 3)
            acks = c.of(wire.T_ACK)[:3]
            self.assertEqual([a["chunk"] for a in acks], [1, 2, 3])             # the warm-up chunk is skipped
            # B3b：chunk 1 是连上时在途的剩块（不带 FIRST，RESET 也不吃）；chunk 2 才是 RESET 换来的新一轮首块
            self.assertEqual((acks[0]["flags"] & wire.ACK_FIRST, acks[0]["applied_t_client"]), (0, None))
            self.assertEqual((acks[1]["flags"], acks[1]["applied_t_client"], acks[1]["poses"], acks[1]["yaw"]),
                             (wire.ACK_RESET | wire.ACK_FIRST, 55, [wire.IDENTITY_POSE] * 4, 0.0))
            self.assertEqual((acks[2]["flags"], acks[2]["poses"], acks[2]["yaw"]),
                             (0, [[f32(v) for v in turn]] * 4, wire.pose_axes(turn)["yaw"]))
            self.assertIn(acks[2]["applied_t_client"], sent)
            frames = c.of(wire.T_FRAME)
            self.assertTrue(all(f["data"] == payloads[(f["chunk"], f["idx"])] for f in frames))
            self.assertEqual(self.srv.stats["pose_chunks"], 2)

    async def test_replay_rollout_frames(self):
        # `--rollout-frames` cuts a replay's rollouts the way it cuts the test card's, in the ACKs only:
        # four frames a chunk here, so with five frames to a rollout every other chunk is FIRST.
        with tempfile.TemporaryDirectory() as tmp:
            write_recording(Path(tmp), count=4)
            port = await self.start(replay=tmp, rollout_frames=5)
            c = await self.connect(port)
            await c.until(lambda: len(c.of(wire.T_STATS)) >= 3)
            # B3b：头一块是剩块（4 帧）；此后每 5 帧重开：chunk 3 是下一个 FIRST
            self.assertEqual([(a["chunk"], bool(a["flags"] & wire.ACK_FIRST)) for a in c.of(wire.T_ACK)[:3]],
                             [(1, False), (2, False), (3, True)])

    async def test_replay_first_chunk_has_13_frames(self):
        # A chunk flagged FIRST has the 1+4+4+4 layout, so a replay sends only the first 13 frames of a
        # chunk that opens a rollout: the first one it sends, and the one after a client's RESET. A chunk
        # in the middle of a rollout keeps all its frames.
        with tempfile.TemporaryDirectory() as tmp:
            write_recording(Path(tmp), count=4, frames=16)
            port = await self.start(replay=tmp)
            c = await self.connect(port)
            c.writer.write(wire.encode_control(1, flags=wire.CTRL_RESET))
            await c.writer.drain()
            await c.until(lambda: len(c.of(wire.T_STATS)) >= 3)
            frames = c.of(wire.T_FRAME)
            # B3b：chunk 1 是剩块，16 帧照发；chunk 2 是 RESET 换来的新一轮首块（13 帧）
            self.assertEqual([f["idx"] for f in frames if f["chunk"] == 1], list(range(16)))
            self.assertEqual([f["idx"] for f in frames if f["chunk"] == 2], list(range(13)))
            self.assertEqual([s["frames"] for s in c.of(wire.T_STATS)[:2]], [16, 13])
            await c.until(lambda: len([f for f in c.of(wire.T_FRAME) if f["chunk"] == 3]) == 16)
            self.assertEqual([bool(a["flags"] & wire.ACK_FIRST) for a in c.of(wire.T_ACK)[:3]], [False, True, False])


if __name__ == "__main__":
    unittest.main()
