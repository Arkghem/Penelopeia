"""Tests for bridge/bridge.py. The protocol half is driven by a fake frame source, without the
engine; the last test runs the whole bridge as a process against the engine's CPU stand-in model.
Standard library only (Pillow for the JPEG paths).

    python3 -m unittest discover -s mock -v
"""
from __future__ import annotations

import importlib.util
import json
import os
import queue
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (_HERE.parent / "protocol", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import backpressure  # noqa: E402
import wire  # noqa: E402

# by file: the directory `bridge/` would otherwise shadow the module of the same name
_spec = importlib.util.spec_from_file_location("bridge_main", _ROOT / "bridge" / "bridge.py")
bridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bridge)

W, H, STRIDE, FPS = 16, 9, 16, 16.0     # a raw frame is 432 bytes, so nothing depends on socket buffers
ENGINE = _ROOT / "third_party" / "lingbot-world-v2-realtime"


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class FakeFrame:
    def __init__(self, chunk, idx, t_ready, t_gen_start, rgb):
        self.chunk, self.idx, self.stride = chunk, idx, STRIDE
        self.t_ready, self.chunk_gen_start, self.rgb = t_ready, t_gen_start, rgb


class FakeSource:
    """What serve() needs from a LiveSource. The test emits chunks one by one; frames come out of a
    queue, one timing row per chunk at its first frame, `ready` once chunk warm_chunks is reached."""
    fps, width, height, frames_per_chunk = FPS, W, H, STRIDE
    error = None
    rollouts = 0

    def __init__(self, warm_chunks: int = 0, size=(W, H)):
        self.width, self.height = size
        self.ready = threading.Event()
        self.warm_chunks, self.warm_progress = warm_chunks, 0
        self.timing_rows: list[dict] = []
        self.dropped_chunks = 0
        self._q: queue.Queue = queue.Queue()

    def frames(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            yield item

    def end(self):
        self._q.put(None)

    def chunk(self, n: int, count: int = STRIDE):
        """Chunk `n` with `count` frames (13 for the first of a rollout). Times are in the past, so
        t_gen_start <= t_ready <= t_send holds."""
        t = time.monotonic()
        for idx in range(count):
            if idx == 0:
                self.timing_rows.append(dict(chunk=n, gen_start=t - 1.0, dit_end=t - 0.6, decode_end=t - 0.4,
                                             s_per_chunk=1.0 if n else float("nan"), frames=count))
                if not self.ready.is_set():
                    self.warm_progress = n + 1
                    if n >= self.warm_chunks:
                        self.ready.set()
            self._q.put(FakeFrame(n, idx, t - 0.8 + 0.03 * idx, t - 1.0, bytes([(n * 16 + idx) % 256]) * (self.width * self.height * 3)))
        return self


class Client:
    """A blocking socket with a reader thread, as the renderer's receive side is."""

    def __init__(self, port: int):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self.messages: list[dict] = []
        self.eof = False
        self._rd = wire.MessageReader()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            while True:
                data = self.sock.recv(1 << 16)
                if not data:
                    break
                self.messages.extend(self._rd.feed(data))
        except OSError:
            pass
        self.eof = True

    def send(self, raw: bytes):
        self.sock.sendall(raw)

    def of(self, mtype: int) -> list[dict]:
        return [m for m in self.messages if m["type"] == mtype]

    def until(self, condition, timeout: float = 5.0):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise AssertionError("timed out waiting for the bridge")
            time.sleep(0.005)

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)   # wakes the reader thread; close() alone may not
        except OSError:
            pass
        self.sock.close()


class BridgeCase(unittest.TestCase):
    def start(self, src=None, **opts) -> bridge.BridgeServer:
        """A bridge on a free port, serving `src` (self.src) from a thread. opts go to BridgeServer."""
        self.src = src if src is not None else FakeSource()
        self.srv = bridge.BridgeServer(
            dict(width=self.src.width, height=self.src.height, fps=FPS, frames_per_chunk=STRIDE,
                 scene="fake", prompt="a prompt"),
            "127.0.0.1", 0, log_every=1000, **{"codec": "raw", **opts})
        self.srv.start()
        self.clients: list[Client] = []
        self.errors: list[BaseException] = []

        def consume():
            try:
                self.srv.serve(self.src)
            except BaseException as e:      # a dead consumer would otherwise just look like a timeout
                self.errors.append(e)

        self.consumer = threading.Thread(target=consume, daemon=True)
        self.consumer.start()
        return self.srv

    def tearDown(self):
        if not hasattr(self, "srv"):
            return
        self.srv.stop()
        self.src.end()
        self.consumer.join(5)
        for c in self.clients:
            c.close()
        if self.errors:
            raise self.errors[0]

    def until(self, condition, timeout: float = 5.0):
        deadline = time.monotonic() + timeout
        while not condition():
            if self.errors:
                raise self.errors[0]
            if time.monotonic() > deadline:
                raise AssertionError("timed out waiting for the bridge")
            time.sleep(0.005)

    def connect(self) -> tuple[Client, dict]:
        c = Client(self.srv.port)
        self.clients.append(c)
        c.until(lambda: bool(c.messages))
        self.assertEqual(c.messages[0]["type"], wire.T_HELLO, "the first message of a connection is HELLO")
        return c, c.messages[0]

    def test_stream_shape(self):
        srv = self.start(queue_frames=1000)   # the fake source is faster than any sender: nothing may go
        src = self.src
        c, hello = self.connect()
        self.assertEqual((hello["width"], hello["height"], hello["frames_per_chunk"]), (W, H, STRIDE))
        self.assertEqual((hello["codec"], hello["scene"], hello["prompt"]), (wire.CODEC_RAW, "fake", "a prompt"))
        src.chunk(6, 13).chunk(7).chunk(8)
        c.until(lambda: len(c.of(wire.T_STATS)) >= 3)
        frames, stats = c.of(wire.T_FRAME), c.of(wire.T_STATS)
        self.assertEqual([(f["chunk"], f["idx"]) for f in frames],
                         [(6, i) for i in range(13)] + [(7, i) for i in range(16)] + [(8, i) for i in range(16)])
        self.assertEqual([(s["chunk"], s["frames"]) for s in stats], [(6, 13), (7, 16), (8, 16)])  # one per chunk
        firsts = [(f["chunk"], f["idx"]) for f in frames if f["flags"] & wire.FRAME_FIRST_OF_CHUNK]
        self.assertEqual(firsts, [(6, 0), (7, 0), (8, 0)])
        self.assertEqual({(f["width"], f["height"], f["codec"], len(f["data"])) for f in frames},
                         {(W, H, wire.CODEC_RAW, W * H * 3)})
        self.assertTrue(all(f["t_gen_start"] <= f["t_ready"] <= f["t_send"] for f in frames))
        order = [(m["type"], m.get("chunk"), m.get("idx")) for m in c.messages]
        for s in stats:      # a chunk's STATS follows its frames
            last = order.index((wire.T_FRAME, s["chunk"], s["frames"] - 1))
            self.assertGreater(order.index((wire.T_STATS, s["chunk"], None)), last)
        row = src.timing_rows[1]
        self.assertEqual((stats[1]["t_gen_start"], stats[1]["t_dit_end"]),
                         (bridge.ns(row["gen_start"]), bridge.ns(row["dit_end"])))
        # decode ends when the chunk's last frame reached the host, not with the engine's first group
        last_idx = {6: 12, 7: 15, 8: 15}
        self.assertEqual([s["t_decode_end"] for s in stats], [
            next(f["t_ready"] for f in frames if (f["chunk"], f["idx"]) == (s["chunk"], last_idx[s["chunk"]]))
            for s in stats])
        self.assertEqual((stats[0]["s_per_chunk"], stats[1]["s_per_chunk"]), (1.0, 1.0))
        self.assertEqual((srv.stats["frames"], srv.stats["chunks"]), (45, 3))

    def test_control_ping_and_log(self):
        srv = self.start()
        src = self.src
        calls = []
        srv.on_control = calls.append
        c, _ = self.connect()
        c.send(wire.encode_control(5, wire.KEY_BITS["KeyW"] | wire.SHIFT_BIT, 1.5, -2.0, wire.CTRL_RESET,
                                   buffer_depth=7))
        raw = wire.encode_ping(42)
        c.send(raw)
        c.send(wire.encode_log("hi from the client", 1))
        c.until(lambda: len(calls) >= 1 and len(c.of(wire.T_PONG)) >= 1)
        m = calls[0]
        self.assertEqual((wire.bits_to_keys(m["keys"]), m["dx"], m["dy"], m["seq"], m["buffer_depth"]),
                         ({"KeyW", "ShiftLeft", "ShiftRight"}, 1.5, -2.0, 5, 7))
        self.assertEqual(m["flags"], wire.CTRL_RESET)
        self.assertEqual(srv.last_control["seq"], 5)
        pong = c.of(wire.T_PONG)[0]      # decodes the very bytes that went out, so t_send matches
        self.assertEqual((pong["id"], pong["t_echo"]), (42, wire.decode(raw[4:])["t_send"]))
        # pause is not handled in v0: said once, then left alone. A CONTROL with one pose is kept for the
        # chunk that starts next, which finds it is not four: said once too, and that chunk is on keys.
        eye = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        for _ in range(3):
            c.send(wire.encode_control(5, flags=wire.CTRL_PAUSE))
            c.send(wire.encode_control(5, poses=[eye]))
        c.until(lambda: len(c.of(wire.T_LOG)) >= 1)
        self.until(lambda: srv.last_control is not None and len(srv.last_control["poses"]) == 1)
        self.assertIsNone(srv.take_pose_control(4))
        c.until(lambda: len(c.of(wire.T_LOG)) >= 2)
        time.sleep(0.1)
        texts = [m["text"] for m in c.of(wire.T_LOG)]
        self.assertEqual(len(texts), 2, texts)
        self.assertTrue(any("pause" in t for t in texts) and any("poses" in t for t in texts), texts)
        self.assertIsNone(srv.take_pose_control(4))      # the three CONTROLs were one waiting pose at a time

    def test_throttle_follows_the_control(self):
        """B1: with a backpressure installed, the CONTROLs that arrive over the socket move the rule
        the generation thread waits on; without one nothing is held and the pause is only mentioned."""
        srv = self.start(queue_frames=1000)
        self.assertEqual(srv.throttle(), "")                   # v0: no backpressure, never held
        bp = backpressure.Backpressure()
        srv.backpressure = bp
        c, _ = self.connect()
        self.assertEqual(srv.throttle(), "")                   # a client that said nothing yet
        # paused: throttle() blocks on another thread until a CONTROL without the flag arrives
        c.send(wire.encode_control(1, flags=wire.CTRL_PAUSE, buffer_depth=30, buffer_target=12))
        self.until(lambda: bp.hold(time.monotonic())[1] == "pause")
        out = []
        th = threading.Thread(target=lambda: out.append(srv.throttle()))
        th.start()
        th.join(0.1)
        self.assertTrue(th.is_alive(), "held once the paused CONTROL has arrived")
        snap = bp.snapshot()
        self.assertEqual((snap["depth"], snap["target"]), (30, 12))
        c.send(wire.encode_control(2, buffer_depth=30, buffer_target=12))
        th.join(5)
        self.assertEqual(out, ["pause"])
        self.assertEqual(bp.stats["pause_waits"], 1)
        # deeper than the target plus the margin: held; at the margin: go
        c.send(wire.encode_control(3, buffer_depth=17, buffer_target=12))
        self.until(lambda: bp.hold(time.monotonic())[1] == "depth")
        c.send(wire.encode_control(4, buffer_depth=16, buffer_target=12))
        self.until(lambda: bp.hold(time.monotonic()) == (0.0, ""))
        # the client goes away while paused: nothing is held any more
        c.send(wire.encode_control(5, flags=wire.CTRL_PAUSE))
        self.until(lambda: bp.hold(time.monotonic())[1] == "pause")
        c.close()
        self.until(lambda: bp.hold(time.monotonic()) == (0.0, ""))
        # and v0 again: no backpressure, a pause is mentioned once and nobody waits
        srv.backpressure = None
        c2, _ = self.connect()
        c2.send(wire.encode_control(6, flags=wire.CTRL_PAUSE))
        c2.until(lambda: any("pause" in m["text"] for m in c2.of(wire.T_LOG)))
        self.assertEqual(srv.throttle(), "")

    def test_disconnect_and_reconnect(self):
        srv = self.start()
        src = self.src
        released = []
        srv.on_disconnect = lambda: released.append(1)
        c, _ = self.connect()
        src.chunk(6)
        c.until(lambda: len(c.of(wire.T_FRAME)) >= 16)
        c.close()
        c.until(lambda: c.eof)
        self.until(lambda: len(released) == 1)           # the keys do not stick
        src.chunk(7)                                       # nobody is listening: consumed and dropped
        self.until(lambda: srv.stats["chunks"] == 2)
        self.assertEqual(srv.stats["frames"], 16)
        c2, hello = self.connect()
        self.assertEqual(hello["type"], wire.T_HELLO)
        src.chunk(8)
        c2.until(lambda: len(c2.of(wire.T_FRAME)) >= 16)
        self.assertEqual([(f["chunk"], f["idx"]) for f in c2.of(wire.T_FRAME)], [(8, i) for i in range(16)])
        self.assertEqual((srv.stats["clients"], srv.stats["frames"]), (2, 32))   # chunk ids went on

    def test_quit_closes_the_connection_only(self):
        srv = self.start()
        src = self.src
        c, _ = self.connect()
        src.chunk(6)
        c.until(lambda: len(c.of(wire.T_FRAME)) >= 16)
        c.send(wire.encode_control(0, flags=wire.CTRL_QUIT))
        c.until(lambda: c.eof)                            # the bridge closed the socket
        self.until(lambda: not srv.has_client())
        self.assertTrue(srv.quit_seen)
        self.assertFalse(srv.stopped)
        src.chunk(7)
        self.until(lambda: srv.stats["chunks"] == 2)      # the engine side goes on
        c2, hello = self.connect()                        # and the next client is served
        self.assertEqual(hello["type"], wire.T_HELLO)
        src.chunk(8)
        c2.until(lambda: len(c2.of(wire.T_FRAME)) >= 16)

    def test_exit_on_quit_stops_the_bridge(self):
        srv = self.start(exit_on_quit=True)
        src = self.src
        c, _ = self.connect()
        c.send(wire.encode_control(0, flags=wire.CTRL_QUIT))
        self.until(lambda: srv.stopped)
        src.chunk(6)                                      # serve() ends at its next frame
        self.consumer.join(5)
        self.assertFalse(self.consumer.is_alive())
        self.assertEqual((srv.stats["chunks"], srv.stats["frames"]), (0, 0))

    def test_queue_full_and_warm_up(self):
        src = FakeSource(warm_chunks=1)
        srv = self.start(src, queue_frames=20)
        src = self.src
        gate, out = threading.Event(), []
        real = srv._send

        def held(sock, data):        # HELLO goes out; everything else waits until the test says so
            if out:
                gate.wait(5)
            out.append(data)
            real(sock, data)

        srv._send = held
        c, _ = self.connect()
        src.chunk(0)                                      # before the warm-up: not streamed
        self.until(lambda: srv.stats["warm_dropped"] == 16)
        src.chunk(6).chunk(7)                             # the 21st waiting frame is one too many
        self.until(lambda: srv.dropped_chunks == 1 and srv.queue_depth() == 16)
        self.assertEqual(srv.frames_dropped, 16)          # chunk 6 whole, STATS included
        gate.set()
        c.until(lambda: len(c.of(wire.T_STATS)) >= 1)
        frames = c.of(wire.T_FRAME)
        self.assertEqual([(f["chunk"], f["idx"]) for f in frames], [(7, i) for i in range(16)])
        stats = c.of(wire.T_STATS)
        self.assertEqual([(s["chunk"], s["frames"], s["dropped_chunks"]) for s in stats], [(7, 16, 1)])
        self.assertTrue(any("warming" in m["text"] for m in c.of(wire.T_LOG)))

    def test_ack(self):
        srv = self.start()
        src = self.src
        c, _ = self.connect()
        summary = dict(forward=0.5, strafe=0.0, vertical=0.0, pitch=0.0, yaw=0.25, roll=0.0, seq=3, reset=False,
                       first=False, slot_ms=250.0, time_scale=1.0,
                       onset=dict(seq=3, slot=2, slot_vis=3, idx=8, idx_vis=12))
        srv.note_ack(7, summary, 123_456)                 # as the engine's thread does at the chunk start
        src.chunk(7)
        c.until(lambda: len(c.of(wire.T_STATS)) >= 1)
        acks = c.of(wire.T_ACK)
        self.assertEqual(len(acks), 1)                    # one per chunk, ahead of its frames
        a = acks[0]
        self.assertEqual((a["chunk"], a["t_sample"], a["forward"], a["yaw"], a["slot_ms"], a["time_scale"],
                          a["flags"], a["onset_seq"]),
                         (7, 123_456, 0.5, 0.25, 250.0, 1.0, 0, 3))
        self.assertEqual(a["onset"], {"seq": 3, "slot": 2, "idx": 8, "slot_vis": 3, "idx_vis": 12})
        order = [(m["type"], m.get("chunk")) for m in c.messages]
        self.assertLess(order.index((wire.T_ACK, 7)), order.index((wire.T_FRAME, 7)))
        srv.note_ack(8, dict(summary, reset=True, first=True, onset=None), 1)   # R, at the start of a rollout
        src.chunk(8)
        c.until(lambda: len(c.of(wire.T_ACK)) >= 2)
        self.assertEqual((c.of(wire.T_ACK)[1]["flags"], c.of(wire.T_ACK)[1]["onset"]),
                         (wire.ACK_RESET | wire.ACK_FIRST, None))
        self.assertEqual((srv.rollout, srv.stats["acks"]), (2, 2))   # two rollouts started, two samples
        self.assertEqual((srv.acks[7][0], srv.acks[8][0]), (0, 1))    # the first ACK seen starts rollout 0

    def test_ack_echoes_poses(self):
        # The chunk takes the newest CONTROL that carries poses, once. Its ACK echoes that CONTROL's
        # t_client and the poses, and its six axes come from the poses, not from the keys.
        srv = self.start()
        src = self.src
        c, _ = self.connect()
        summary = dict(forward=0.5, strafe=0.0, vertical=0.0, pitch=0.0, yaw=0.25, roll=0.0, seq=3, reset=False,
                       first=False, slot_ms=250.0, time_scale=1.0, onset=None)
        turn = [0.9807852804032304, 0.0, 0.19509032201612825, 0.0, 0.0, 1.0, 0.0, 0.0,
                -0.19509032201612825, 0.0, 0.9807852804032304, 0.5, 0.0, 0.0, 0.0, 1.0]   # 11.25 degrees right, half speed
        ahead = list(wire.IDENTITY_POSE)
        ahead[11] = 0.25
        poses = [list(wire.IDENTITY_POSE), ahead, turn, list(wire.IDENTITY_POSE)]
        f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
        flat_poses = [[f32(v) for v in p] for p in poses]       # what the wire carries
        for t_client in (111, 222):
            c.send(wire.encode_control(6, poses=poses, t_client=t_client))
        self.until(lambda: srv.last_control is not None and srv.last_control["t_client"] == 222)
        taken = srv.take_pose_control(4)
        self.assertEqual((taken["seq"], taken["t_client"], taken["poses"]), (6, 222, flat_poses))
        self.assertIsNone(srv.take_pose_control(4))             # used once
        srv.note_ack(7, summary, 123_456, applied=(taken["t_client"], taken["poses"]))
        src.chunk(7)
        c.until(lambda: len(c.of(wire.T_STATS)) >= 1)
        a = c.of(wire.T_ACK)[0]
        self.assertEqual((a["chunk"], a["applied_t_client"], a["poses"], a["onset_seq"]),
                         (7, 222, flat_poses, wire.NONE_U32))
        self.assertAlmostEqual(a["forward"], (0.0 + 0.25 + 0.5 + 0.0) / 4, places=6)   # from the poses, not 0.5 from the keys
        self.assertAlmostEqual(a["yaw"], 0.25, places=6)
        self.assertEqual((a["pitch"], a["roll"], a["slot_ms"]), (0.0, 0.0, 250.0))
        self.assertEqual((srv.acks[7][1]["applied"], srv.stats["acks"]), ((222, flat_poses), 1))

    def test_jpeg(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow is not installed; the bridge only needs it for --codec jpeg")
        src = FakeSource(size=(64, 36))
        srv = self.start(src, codec="jpeg", jpeg_quality=60)
        src = self.src
        c, hello = self.connect()
        self.assertEqual(hello["codec"], wire.CODEC_JPEG)
        src.chunk(6)
        c.until(lambda: len(c.of(wire.T_STATS)) >= 1)
        frames = c.of(wire.T_FRAME)
        self.assertEqual(len(frames), 16)
        self.assertEqual({(f["codec"], f["width"], f["height"]) for f in frames}, {(wire.CODEC_JPEG, 64, 36)})
        self.assertTrue(all(f["data"][:2] == b"\xff\xd8" and f["data"][-2:] == b"\xff\xd9" for f in frames))
        self.assertTrue(all(100 < len(f["data"]) < 3000 for f in frames))
        self.assertEqual(len(srv.encoder.ms), 16)
        with self.assertRaises(ValueError):
            bridge.Encoder(64, 36, "jpeg", quality=0)
        with self.assertRaises(ValueError):
            bridge.Encoder(64, 36, "h264")


class StandInTests(unittest.TestCase):
    def test_hooks_pass_the_client_poses_to_the_engine(self):
        """install_hooks on the CPU stand-in, in this process: what the engine's pipeline gets back from
        pipe.pose_provider is the client's poses while its newest CONTROL carries four, identity for the
        first chunk of a rollout, and the ACK that follows echoes exactly what was handed over."""
        if not (ENGINE / "lingbot" / "play" / "live.py").exists() or importlib.util.find_spec("torch") is None:
            self.skipTest("needs the engine source and torch: the CPU stand-in of lingbot play")
        if str(ENGINE) not in sys.path:
            sys.path.insert(0, str(ENGINE))
        import numpy as np
        args = bridge.build_parser().parse_args(["--dry", "--dry-chunk-seconds", "0.05"])
        src, control, torch = bridge.build_source(args, None)
        server = bridge.BridgeServer(dict(width=832, height=464, fps=16, frames_per_chunk=16, scene="dry", prompt=""),
                                     "127.0.0.1", 0, codec="raw", log_every=1000)
        bridge.install_hooks(args, server, src, control, torch)
        calls, acks = [], []

        hook = src.pipe.pose_provider

        def spy(chunk_id, n_latents):          # what the pipeline is handed, per chunk
            rel = hook(chunk_id, n_latents)
            calls.append((chunk_id, n_latents, rel.copy()))
            return rel

        real_note = server.note_ack

        def note(chunk, summary, t_sample_ns, applied=None):
            acks.append((chunk, summary["first"], applied))
            return real_note(chunk, summary, t_sample_ns, applied=applied)

        src.pipe.pose_provider = spy
        server.note_ack = note
        ahead = list(wire.IDENTITY_POSE)
        ahead[11] = 0.25                                           # what the client asks for: a quarter speed
        poses, sent = [ahead] * 4, {}
        try:
            deadline = time.monotonic() + 30
            for f in src.frames():
                if server._pose_control is None and src.ready.is_set():   # keep one waiting, as the renderer does
                    t_client = wire.now_ns()
                    sent[t_client] = poses
                    server._handle(None, wire.decode(wire.encode_control(1, poses=poses, t_client=t_client)[4:]))
                if len(acks) >= 7 or src.error is not None or time.monotonic() > deadline:   # into a second rollout
                    break
        finally:
            src.close()
            server.stop()
        self.assertIsNone(src.error)
        self.assertGreaterEqual(len(acks), 7, f"{len(calls)} chunks, {len(acks)} ACKs in 30 s")
        self.assertEqual({c[1] for c in calls}, {4})                     # the pipeline asks for a chunk's four poses
        want = np.asarray(poses, dtype=np.float32).reshape(4, 4, 4)
        eye = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)     # the anchor chunk: four identities
        first = next(i for i, c in enumerate(calls) if np.array_equal(c[2], want))
        for chunk_id, _, rel in calls[first:]:                           # from then on a CONTROL is always waiting
            np.testing.assert_array_equal(rel, eye if chunk_id == 0 else want)
        used = [(chunk, is_first, applied) for chunk, is_first, applied in acks if applied is not None]
        self.assertGreaterEqual(len(used), 6)                            # at most the first streamed chunk had none
        for chunk, is_first, applied in used:
            self.assertIn(applied[0], sent)
            self.assertEqual(applied[1], [wire.IDENTITY_POSE] * 4 if is_first else poses)
        self.assertTrue(any(is_first for _, is_first, _ in used) and any(not is_first for _, is_first, _ in used))

    def test_scene_intrinsics_follow_the_engine(self):
        """scene_intrinsics is the engine's rule (lingbot_world.py: the first row of the scene's intrinsics.npy,
        given for 832x480, scaled to the stream with get_Ks_transformed and no crop), not an import of it:
        importing wan asks for a CUDA device on import. Checked on a file of two rows and on the engine's own
        lake scene, whose values the renderer has always assumed."""
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("needs numpy")
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            rows = np.asarray([[500.0, 480.0, 416.0, 240.0], [900.0, 900.0, 1.0, 1.0]], dtype=np.float64)
            np.save(os.path.join(d, "intrinsics.npy"), rows)
            self.assertEqual(bridge.scene_intrinsics(d, 832, 480), (500.0, 480.0, 416.0, 240.0))   # the originals, first row
            np.testing.assert_allclose(bridge.scene_intrinsics(d, 832, 464), [500.0, 464.0, 416.0, 232.0], rtol=0, atol=1e-3)
            np.testing.assert_allclose(bridge.scene_intrinsics(d, 416, 232), [250.0, 232.0, 208.0, 116.0], rtol=0, atol=1e-4)
        if not (ENGINE / "examples" / "03" / "intrinsics.npy").exists():
            return
        lake = bridge.scene_intrinsics(ENGINE / "examples" / "03", 832, 464)
        fx, fy, cx, cy = np.load(ENGINE / "examples" / "03" / "intrinsics.npy")[0]     # what the engine does, in double
        np.testing.assert_allclose(lake, [fx, fy * 464 / 480, cx, cy * 464 / 480], rtol=0, atol=2e-4)
        self.assertAlmostEqual(lake[0], 415.53, places=2)
        self.assertAlmostEqual(lake[1], 401.84, places=2)


class DryRunTests(unittest.TestCase):
    def _bridge_process(self, port, out, env, extra=()):
        return subprocess.Popen(
            [sys.executable, str(_ROOT / "bridge" / "bridge.py"), "--dry", "--port", str(port), "--out", out,
             "--keys", "client", "--dry-chunk-seconds", "0.2", "--exit-on-quit", *extra], cwd=_ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def test_throttle_on_the_cpu_stand_in(self, extra=(), held=("pause", "depth")):
        """The whole bridge as a process: the rule reaches the engine's real chunk gate (LiveSource.throttle
        on the CPU stand-in). ACKs are written at each chunk's start, so 'no new ACK' means 'no chunk
        started'. With held=() the bridge runs --no-throttle and the same CONTROLs must change nothing."""
        if not (ENGINE / "lingbot" / "play" / "live.py").exists() or importlib.util.find_spec("torch") is None:
            self.skipTest("needs the engine source and torch: the CPU stand-in of lingbot play")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ENGINE) + os.pathsep + env.get("PYTHONPATH", "")
        port, out = free_port(), tempfile.TemporaryDirectory()
        p = self._bridge_process(port, out.name, env, extra)
        try:
            deadline = time.monotonic() + 60
            while True:
                try:
                    c = Client(port)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.2)

            def say(seconds, **ctl):
                """CONTROLs every 20 ms for `seconds`, so they never go stale."""
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    c.send(wire.encode_control(1, **ctl))
                    time.sleep(0.02)

            def settled():
                """ACKs once the chunk in flight is through."""
                n = len(c.of(wire.T_ACK))
                time.sleep(0.6)
                return n, len(c.of(wire.T_ACK))

            def free(n, why, seconds=20):
                """Nothing is held: n more chunks start (the stand-in's pace depends on how busy the Mac is)."""
                end = time.monotonic() + seconds
                while len(c.of(wire.T_ACK)) < n:
                    self.assertLess(time.monotonic(), end, why)
                    say(0.2)

            c.until(lambda: len(c.of(wire.T_ACK)) >= 6, timeout=60)
            n0 = len(c.of(wire.T_ACK))
            free(n0 + 4, "chunks start when nothing is held")
            # paused: at most the chunk in flight goes on, then nothing until the flag clears
            # (--no-throttle: v0, the chunks go on through the pause)
            say(0.6, flags=wire.CTRL_PAUSE, buffer_depth=12, buffer_target=12)
            a, b = settled()
            self.assertLessEqual(b - a, 1 if held else 99, "one chunk may be in flight when the pause arrives")
            say(1.0, flags=wire.CTRL_PAUSE, buffer_depth=12, buffer_target=12)
            if held:
                self.assertEqual(len(c.of(wire.T_ACK)), b, "no chunk starts while the client is paused")
            else:
                free(b + 2, "v0: the engine goes on through a pause")
            free(b + 4, "chunks start again once the flag clears")
            if "depth" in held:
                # deeper than the target plus the margin: held without a pause flag; drains: goes
                say(0.6, buffer_depth=40, buffer_target=12)
                a, b = settled()
                self.assertLessEqual(b - a, 1)
                say(0.6, buffer_depth=40, buffer_target=12)
                self.assertEqual(len(c.of(wire.T_ACK)), b, "no chunk starts while the buffer is too deep")
                free(b + 4, "chunks start again once the buffer drains")
            c.send(wire.encode_control(0, flags=wire.CTRL_QUIT))
            stdout, stderr = p.communicate(timeout=30)
            c.close()
            names = ["bridge_chunks.jsonl", "summary.json"] + (["throttle.jsonl"] if held else [])
            files = {name: (Path(out.name) / name).read_text() for name in names}
        except Exception:
            p.kill()
            p.communicate()
            raise
        finally:
            out.cleanup()
        self.assertEqual(p.returncode, 0, stderr[-3000:])
        summary = json.loads(files["summary.json"])
        self.assertIsNone(summary["error"])
        if held:
            events = [json.loads(line) for line in files["throttle.jsonl"].splitlines()]
            self.assertEqual([e["reason"] for e in events], list(held), events)
            self.assertTrue(all(0.5 <= e["seconds"] <= 3.5 for e in events), events)
            t = summary["throttle"]
            self.assertEqual((t["waits"], t["pause_waits"], t["depth_waits"]), (len(held), held.count("pause"), held.count("depth")))
            self.assertIn(" THROTTLE waits ", stdout)
        else:
            self.assertIsNone(summary["throttle"])
            self.assertNotIn("THROTTLE waits", stdout)
            self.assertNotIn("HELD reason", stderr)

    def test_no_throttle_on_the_cpu_stand_in(self):
        """--no-throttle is v0: the engine goes on through a pause, nothing is written."""
        self.test_throttle_on_the_cpu_stand_in(extra=("--no-throttle",), held=())

    def test_end_to_end_on_the_cpu_stand_in(self):
        """The whole bridge as a process: build_source, the hooks, ACKs from the real InputState,
        the output files, both key modes, client poses on top of the keys, and a clean stop."""
        if not (ENGINE / "lingbot" / "play" / "live.py").exists() or importlib.util.find_spec("torch") is None:
            self.skipTest("needs the engine source and torch: the CPU stand-in of lingbot play")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ENGINE) + os.pathsep + env.get("PYTHONPATH", "")

        def connect_when_up(port: int) -> Client:
            deadline = time.monotonic() + 40           # importing torch and building the stand-in
            while True:
                try:
                    return Client(port)
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.2)

        def drive(p, c):
            """Scripted taps, then the keys of a client, then the script again: SIGUSR1 in between."""
            def wait_acks(n):
                c.until(lambda: len(c.of(wire.T_ACK)) >= n, timeout=20)

            def switch(where):
                n = len(c.of(wire.T_ACK))
                p.send_signal(signal.SIGUSR1)
                c.until(lambda: any(f"keys now come from the {where}" in m.get("text", "") for m in c.messages),
                        timeout=10)
                c.until(lambda: len(c.of(wire.T_ACK)) > n, timeout=10)   # a sample taken under the new source
                return len(c.of(wire.T_ACK))

            wait_acks(8)                                     # the script's first tap is at 0.1 s
            scripted = c.of(wire.T_ACK)
            n = switch("client")
            end = time.monotonic() + 1.2
            while time.monotonic() < end:                    # W and Shift held, as the renderer sends them
                c.send(wire.encode_control(1, wire.KEY_BITS["KeyW"] | wire.SHIFT_BIT))
                time.sleep(0.02)
            c.until(lambda: len(c.of(wire.T_ACK)) >= n + 8, timeout=20)
            steered = c.of(wire.T_ACK)[n:]
            n = len(c.of(wire.T_ACK))
            # the same keys with poses on the CONTROL: the chunk is made from the poses, and the ACK
            # says which CONTROL it took them from
            slow = list(wire.IDENTITY_POSE)
            slow[11] = 0.25                                           # a quarter speed, where the keys say run
            sent = {}
            end = time.monotonic() + 1.2
            while time.monotonic() < end:
                t_client = wire.now_ns()
                sent[t_client] = [slow] * 4
                c.send(wire.encode_control(1, wire.KEY_BITS["KeyW"] | wire.SHIFT_BIT, poses=[slow] * 4,
                                           t_client=t_client))
                time.sleep(0.02)
            c.until(lambda: len(c.of(wire.T_ACK)) >= n + 8, timeout=20)
            posed = c.of(wire.T_ACK)[n:]
            n = switch("script")
            c.until(lambda: len(c.of(wire.T_ACK)) >= n + 8, timeout=20)
            return scripted, steered, posed, sent, c.of(wire.T_ACK)[n:]

        port, out = free_port(), tempfile.TemporaryDirectory()
        p = subprocess.Popen(
            [sys.executable, str(_ROOT / "bridge" / "bridge.py"), "--dry", "--port", str(port), "--out", out.name,
             "--keys", "script", "--dry-chunk-seconds", "0.2", "--exit-on-quit"], cwd=_ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            c = connect_when_up(port)
            c.until(lambda: c.of(wire.T_HELLO))
            hello = c.of(wire.T_HELLO)[0]                            # HELLO names the scene's camera
            self.assertEqual(hello["flags"] & wire.HELLO_INTRINSICS, wire.HELLO_INTRINSICS)
            self.assertEqual(len(hello["intrinsics"]), 4)
            for got, want in zip(hello["intrinsics"], (415.53, 401.84, 415.78, 231.79)):   # the lake, on 832x464
                self.assertAlmostEqual(got, want, places=2)
            scripted, steered, posed, sent, back = drive(p, c)
            c.send(wire.encode_control(0, flags=wire.CTRL_QUIT))
            stdout, stderr = p.communicate(timeout=30)
            c.close()
            files = {name: (Path(out.name) / name).read_text()
                     for name in ("bridge_chunks.jsonl", "summary.json", "timing.tsv")}
        except Exception:
            p.kill()
            p.communicate()
            raise
        finally:
            out.cleanup()
        self.assertEqual(p.returncode, 0, stderr[-3000:])
        self.assertRegex(stdout, r"BRIDGE chunks=\d+ frames=\d+ ")
        summary = json.loads(files["summary.json"])
        self.assertIsNone(summary["error"])
        rows = [json.loads(line) for line in files["bridge_chunks.jsonl"].splitlines()]
        self.assertEqual(len(rows), summary["chunks"])
        self.assertTrue(all(r["ack"] and r["frames"] == r["produced"] and r["enc_ms"] is not None
                            for r in rows[:-1]), rows[:2])          # the last one was in flight at the quit
        self.assertGreaterEqual(len(files["timing.tsv"].splitlines()) - 1, summary["chunks"])   # warm-up too

        # history mode averages the hold over the chunk's window: a 0.4 s tap on a 0.3 s chunk shows
        # as part of 0.5 (walking), a key held throughout as the full 1.0 (Shift: running)
        for name, acks, (low, high) in (("scripted", scripted, (0.1, 0.5)), ("steered", steered, (1.0, 1.0)),
                                        ("back to the script", back, (0.1, 0.5))):
            forwards = [a["forward"] for a in acks]
            self.assertTrue(low <= max(forwards) <= high + 1e-6, f"{name}: {sorted(forwards)[-4:]}")
            self.assertTrue(all(a["flags"] & ~3 == 0 for a in acks))   # only RESET and FIRST are used
            chunks = [a["chunk"] for a in acks]
            self.assertEqual(chunks, sorted(set(chunks)))              # one per chunk, never going back
        self.assertTrue(all(a["applied_t_client"] is None for a in steered), steered[:2])   # keys alone: no echo
        slow = list(wire.IDENTITY_POSE)
        slow[11] = 0.25

        # with poses on the CONTROL they are what the chunk is made from (0.25, not the 1.0 the keys say),
        # and each ACK names the CONTROL: one of ours, the newest when the chunk started
        echoed = [a for a in posed if a["applied_t_client"] is not None]
        self.assertGreaterEqual(len(echoed), 3, [(a["chunk"], a["forward"], a["applied_t_client"]) for a in posed])
        for a in echoed:
            self.assertIn(a["applied_t_client"], sent)
            if a["flags"] & wire.ACK_FIRST:                            # a rollout's first chunk is the anchor
                self.assertEqual((a["poses"], a["forward"]), ([wire.IDENTITY_POSE] * 4, 0.0))
            else:
                self.assertEqual((a["poses"], a["forward"]), ([slow] * 4, 0.25))
        self.assertTrue(any(not (a["flags"] & wire.ACK_FIRST) for a in echoed))
        # the chunks that started before the first CONTROL with poses arrived, and after the last one
        # was used (each is used once): the keys alone, running
        for a in posed:
            if a["applied_t_client"] is None:
                self.assertEqual(a["forward"], 1.0, a)
        self.assertTrue(any(r["ack"]["poses"] for r in rows), "bridge_chunks.jsonl does not say which chunks used poses")
