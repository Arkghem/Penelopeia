#!/usr/bin/env python3
"""Bridge v1: the live engine as a frame source for the renderer (protocol/PROTOCOL.md).

On the GPU pod, inside the engine's virtual environment:

    python ~/bridge.py --port 9000 --keys script --out ~/g2 --exit-on-quit --seconds 1500

The renderer reaches it through an SSH tunnel (PROTOCOL.md appendix B):

    ssh -N -L 9000:127.0.0.1:9000 penelopeia-pod
    renderer/build/penelopeia_renderer --port 9000 --buffer-ms 750 --source engine

Without a GPU it runs on the engine's CPU stand-in, which is how it is checked on the Mac:

    PYTHONPATH=third_party/lingbot-world-v2-realtime python3 bridge/bridge.py --dry --port 9000
    renderer/build/penelopeia_renderer --port 9000 --headless --duration-s 8 --screenshot /tmp/bridge_dry.png

The model, the pacing and the input model are the engine's. The bridge wires them the way
`lingbot play` does (see bridge/record_chunks.py and lingbot/cli.py) and touches the engine only
through its hooks:

  frame_sink     LiveSource's own: decoded frames come back on the host through src.frames()
  pose_provider  wrapped. The engine samples the input here at each chunk start. The wrapper stamps
                 t_sample and turns what the sample left in control.consumed into the ACK. It never
                 calls sample() itself: sample() consumes keys and mouse, so a second call would
                 take the model's input away from it. When the newest CONTROL carries four poses
                 (the renderer's --poses), the poses it returns are the client's instead of the
                 engine's, and the ACK echoes them, so the client knows which window of camera
                 motion the chunk was made from
  chunk_gate     wrapped: torch.cuda.empty_cache() at chunk 0 of every rollout
                 (data/metrics/2026-12-08_G1b_vram: 25 to 32 ms, and the card stays under 21 GB)
  throttle       set since v1 (B1, 12 月 15 日): before each chunk the bridge waits while the client's
                 newest CONTROL says pause, or says its buffer is deeper than its target plus a margin
                 (protocol/backpressure.py, one rule for this bridge and the mock). --no-throttle is v0

With --depth-adapter, D1's depth-conditioned adapter (train/depth_adapter.py, docs/深度条件训练方案.md)
replaces pipe.model before anything is traced, and pose_provider sets its condition at every chunk from
the labels of a recording (train/depth_source.py), until the client has a map to send:

    python ~/bridge.py --port 9000 --keys script --seconds 60 --out ~/d1/g4 \
        --depth-adapter ~/d1/runs/pilot4/adapter.npy --depth-script ~/d1/recordings/stonehenge_forward_s119

The fast preset compiles the whole DiT, so pipe.model is torch.compile's wrapper: the adapter goes
around it (OuterDepthAdapter), exchanging the convolution inside before the first trace.

Frames are sent as the engine produces them; the pacing is the client's. v1 adds the backpressure
above: a pause stops the engine within one chunk, and an engine faster than the player is held at
the client's target depth. Without a client, or when the client's CONTROLs stop for 2 s, nothing
is held. Frames from before the warm-up are dropped, as the engine's own play loop does.

Written against kaarelkaarelson/lingbot-world-v2-realtime at commit 89e8b7f.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import logging
import math
import os
import signal
import socket
import statistics
import struct
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol"))
try:
    import backpressure  # noqa: E402
    import wire  # noqa: E402
except ImportError:
    sys.exit("bridge: protocol/wire.py or protocol/backpressure.py was not found. Keep this file in the "
             "repository's bridge/ directory (copy bridge/bridge.py, protocol/wire.py and "
             "protocol/backpressure.py together).")

log = logging.getLogger("bridge")

LOG_INFO, LOG_WARN = 0, 1          # the protocol leaves the level to the sender
FRAMES_PER_LATENT = 4              # engine constant: the queue unit under LINGBOT_DECODE_FIRST
SUBSAMPLING = {"4:2:0": 2, "4:2:2": 1, "4:4:4": 0}   # libjpeg's values for these names


def ns(t: float) -> int:
    return int(t * 1e9)


def median(xs):
    return statistics.median(xs) if xs else None


class Encoder:
    """One frame's RGB, an (H, W, 3) uint8 array or the same as bytes, to a FRAME payload. Keeps the
    encode time and size of everything it has encoded, for the summary."""

    def __init__(self, width: int, height: int, codec: str, quality: int = 75, subsampling: str = "4:2:0"):
        if codec not in ("raw", "jpeg"):
            raise ValueError(f"unknown codec {codec!r}, expected raw or jpeg")
        if not 1 <= quality <= 100:
            raise ValueError("jpeg quality must be between 1 and 100")
        self.codec = wire.CODEC_JPEG if codec == "jpeg" else wire.CODEC_RAW
        self.width, self.height, self.quality = width, height, quality
        self.subsampling = SUBSAMPLING[subsampling]
        self.ms: list[float] = []    # encode time and payload size of every frame, for the summary
        self.kb: list[float] = []
        self.last_ms = 0.0

    def __call__(self, rgb) -> bytes:
        t0 = time.perf_counter()
        if self.codec == wire.CODEC_RAW:
            data = rgb.tobytes() if hasattr(rgb, "tobytes") else bytes(rgb)
            if len(data) != self.width * self.height * 3:
                raise ValueError(f"a {self.width}x{self.height} frame is {self.width * self.height * 3} bytes, got {len(data)}")
        else:
            from PIL import Image  # only needed for --codec jpeg
            if isinstance(rgb, (bytes, bytearray, memoryview)):
                image = Image.frombytes("RGB", (self.width, self.height), bytes(rgb))
            else:
                image = Image.fromarray(rgb)
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=self.quality, subsampling=self.subsampling)
            data = buf.getvalue()
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.ms.append(self.last_ms)
        self.kb.append(len(data) / 1024.0)
        return data


class _Session:
    """One client connection. It has its own `end` event, so a receive thread that finishes late
    cannot end the next client's session."""

    __slots__ = ("sock", "end")

    def __init__(self, sock):
        self.sock, self.end = sock, threading.Event()


class BridgeServer:
    """The protocol half: frames and callbacks in, TCP messages out, one client at a time. It knows
    nothing about the engine, so the tests drive it with a fake source.

    Threads after start(): the session thread accepts a client, sends HELLO and sends whatever is
    queued until the client goes away, then accepts the next. Each client also gets a receive thread
    for CONTROL, PING and LOG. serve() runs on the calling thread and pulls frames from the source.
    """

    def __init__(self, hello: dict, host="127.0.0.1", port=9000, *, codec="jpeg", jpeg_quality=75,
                 jpeg_subsampling="4:2:0", queue_frames=24, exit_on_quit=False, sndbuf=512 * 1024,
                 log_every=10):
        self.hello = dict(hello)
        self.host = host
        self.encoder = Encoder(hello["width"], hello["height"], codec, jpeg_quality, jpeg_subsampling)
        self.queue_frames = max(1, int(queue_frames))
        self.exit_on_quit = exit_on_quit
        self.sndbuf = sndbuf
        self.log_every = log_every
        self.on_control = None       # callable(message): keys and mouse reach the engine's InputState here
        self.on_disconnect = None    # callable(): release the keys when a client goes away
        self.last_control = None     # the latest CONTROL, keys or not
        self.last_control_at = 0.0   # time.monotonic() of the latest CONTROL
        self.backpressure = None     # backpressure.Backpressure once installed (B1); None: v0, nothing is held
        self._pose_control = None    # the latest CONTROL that carries poses, for the chunk that starts next
        self.acks: dict[int, tuple] = {}   # chunk -> (rollout, summary) of the latest samples
        self.rollout = 0             # rollouts whose first chunk has been sampled so far
        self.dropped_chunks = 0      # whole chunks dropped from the send queue
        self.frames_dropped = 0
        self.quit_seen = False
        self.served_s = 0.0          # from the first frame sent to the end of serve()
        self.stats = dict(clients=0, frames=0, chunks=0, bytes=0, pings=0, controls=0, acks=0, warm_dropped=0)

        self._sock = None
        self._port = int(port)
        self._sess: _Session | None = None
        self._client_sock = None        # the same socket, for request_stop(), read without the lock
        self._cv = threading.Condition()
        self._ctl = collections.deque()      # small messages go first: ACK, LOG, PONG
        self._frames = collections.deque()   # (chunk, is_frame, message): FRAME, then the chunk's STATS
        self._per_chunk = collections.Counter()   # frames of each chunk waiting in _frames, oldest first
        self._stop = threading.Event()
        self._pause_warned = self._bad_poses_warned = False

    # --- lifecycle ---------------------------------------------------------
    @property
    def port(self) -> int:
        return self._port

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self._port))
        self._sock.listen(1)
        self._port = self._sock.getsockname()[1]
        threading.Thread(target=self._accept_loop, name="bridge-session", daemon=True).start()

    def stop(self):
        """End serve() at its next frame and close the sockets. Safe to call twice."""
        self.request_stop()
        with self._cv:
            self._cv.notify_all()

    def request_stop(self):
        """What a signal handler may call: sets the flag and closes the sockets, without taking a
        lock the interrupted thread might hold."""
        self._stop.set()
        for s in (self._sock, self._client_sock):
            if s is None:
                continue
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass

    def has_client(self) -> bool:
        sess = self._sess
        return sess is not None and not sess.end.is_set()

    def queue_depth(self) -> int:
        with self._cv:
            return sum(self._per_chunk.values())

    # --- the engine side calls these, from any thread ----------------------
    def log(self, text: str, level: int = LOG_INFO) -> bool:
        """A LOG line for the client. Dropped when nobody is connected."""
        return self._put_ctl(wire.encode_log(text, level))

    def send_frame(self, chunk: int, msg: bytes) -> bool:
        """Queue one FRAME. Over queue_frames the oldest chunk goes, whole: a half chunk is no use
        to the player, and dropping by chunks keeps the renderer's frame numbering intact (a gap of
        k chunks is k * stride frame ids). Returns False when nobody is listening."""
        dropped = 0
        with self._cv:
            sess = self._sess
            if sess is None or sess.end.is_set() or self._stop.is_set():
                return False
            self._frames.append((chunk, True, msg))
            self._per_chunk[chunk] += 1
            # len > 1: a chunk never drops itself, however small queue_frames is
            while sum(self._per_chunk.values()) > self.queue_frames and len(self._per_chunk) > 1:
                old = next(iter(self._per_chunk))
                while self._frames and self._frames[0][0] == old:
                    _, is_frame, _ = self._frames.popleft()
                    dropped += is_frame
                del self._per_chunk[old]
                self.dropped_chunks += 1
            self._cv.notify_all()
        if dropped:
            self.frames_dropped += dropped
            log.warning("send queue over %d frames: dropped chunk %d (%d frames)", self.queue_frames, old, dropped)
        return True

    def take_pose_control(self, n_latents: int):
        """The poses for the chunk that starts now, read the way the engine's pipeline reads them:
        the newest CONTROL that carries poses, used once. None when the client only sends keys, or
        sent a number of poses this chunk cannot use: the engine's own poses are used then."""
        with self._cv:
            m, self._pose_control = self._pose_control, None
        if m is None:
            return None
        if len(m["poses"]) != n_latents:
            if not self._bad_poses_warned:
                self._bad_poses_warned = True
                self.log(f"a CONTROL carried {len(m['poses'])} poses, not {n_latents}: that chunk was "
                         "driven by the keys", LOG_WARN)
            return None
        return m

    def note_ack(self, chunk: int, summary: dict, t_sample_ns: int, applied=None) -> bool:
        """Called on the engine's generation thread right after it sampled the input for `chunk`.
        `summary` is what InputState.sample() appended to control.consumed: the six axes as
        top-level keys, `onset` None or {seq, slot, slot_vis, idx, idx_vis}. `applied` is
        (t_client, poses) when the chunk was generated with the poses of a client's CONTROL: the ACK
        echoes them and its six axes come from them. Queues the ACK."""
        self.stats["acks"] += 1
        # the first chunk of a rollout says so, except after the warm-up: its rollout's first chunk was
        # never streamed, so the first ACK seen starts rollout 0
        if summary["first"] or self.rollout == 0:
            self.rollout += 1
        axes = {a: summary[a] for a in wire.AXES}
        echo = {}
        if applied is not None:
            each = [wire.pose_axes(p) for p in applied[1]]
            axes = {a: sum(x[a] for x in each) / len(each) for a in wire.AXES}
            echo = dict(applied_t_client=applied[0], poses=applied[1])
        self.acks[chunk] = (self.rollout - 1, dict(summary, applied=applied, **axes))
        for k in list(self.acks)[:-4]:
            del self.acks[k]
        on = summary["onset"]
        if on or any(axes.values()) or summary["reset"]:
            # what the model was given, once per chunk while there is input: to line up with the
            # renderer's log of the key presses
            log.info("ACK chunk=%d seq=%s forward=%+.2f strafe=%+.2f yaw=%+.2f onset=%s%s%s", chunk,
                     on["seq"] if on else None, axes["forward"], axes["strafe"], axes["yaw"],
                     f"slot {on['slot']}, frame {on['idx']}" if on else "none",
                     " RESET" if summary["reset"] else "", " poses" if applied is not None else "")
        flags = (wire.ACK_RESET if summary["reset"] else 0) | (wire.ACK_FIRST if summary["first"] else 0)
        return self._put_ctl(wire.encode_ack(
            chunk, on["seq"] if on else None, flags, t_sample_ns, summary["slot_ms"],
            [axes[a] for a in wire.AXES],
            onset_slot=on["slot"] if on else None, onset_idx=on["idx"] if on else None,
            onset_slot_vis=on.get("slot_vis") if on else None,
            onset_idx_vis=on.get("idx_vis") if on else None,
            time_scale=summary.get("time_scale", 1.0), **echo))

    def _put_ctl(self, msg: bytes) -> bool:
        with self._cv:
            sess = self._sess
            if sess is None or sess.end.is_set() or self._stop.is_set():
                return False
            self._ctl.append(msg)
            self._cv.notify_all()
            return True

    def _tail(self, chunk: int, msg: bytes) -> bool:
        """A chunk's STATS: it waits behind the chunk's frames, so it is dropped with them; once
        they are gone it goes straight out."""
        with self._cv:
            sess = self._sess
            if sess is None or sess.end.is_set() or self._stop.is_set():
                return False
            if self._per_chunk.get(chunk):
                self._frames.append((chunk, False, msg))
            else:
                self._ctl.append(msg)
            self._cv.notify_all()
            return True

    # --- session thread ----------------------------------------------------
    def _accept_loop(self):
        self._sock.settimeout(0.5)   # accept() does not always wake on close(); poll the stop flag
        while not self._stop.is_set():
            try:
                sock, addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._session(sock, addr)
            if self.quit_seen and self.exit_on_quit:
                log.warning("the client asked to quit and --exit-on-quit is set: stopping")
                self.stop()

    def _session(self, sock, addr):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:   # Linux doubles it; about 1 MB, so a backlog shows up here and not inside the kernel
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, self.sndbuf)
        except OSError:
            pass
        sess = _Session(sock)
        self._client_sock = sock
        with self._cv:
            self._sess = sess
        self.stats["clients"] += 1
        log.info("client %s connected", addr[0])
        threading.Thread(target=self._recv_loop, args=(sess,), name="bridge-recv", daemon=True).start()
        h = self.hello
        try:
            self._send(sock, wire.encode_hello(h["width"], h["height"], h["fps"], h["frames_per_chunk"],
                                               self.encoder.codec, scene=h["scene"], prompt=h["prompt"],
                                               intrinsics=h.get("intrinsics")))
            while not sess.end.is_set() and not self._stop.is_set():
                msg = self._next_message()
                if msg is None:
                    continue
                self._send(sock, msg)
                self.stats["bytes"] += len(msg)
        except OSError as e:
            log.info("client %s disconnected (%s)", addr[0], e.strerror or e)
        finally:
            with self._cv:
                self._sess = None
                self._ctl.clear()
                self._frames.clear()
                self._per_chunk.clear()
                sess.end.set()
                self._cv.notify_all()
            try:
                sock.close()
            except OSError:
                pass
            self._client_sock = None
            if self.backpressure is not None:
                self.backpressure.on_disconnect(time.monotonic())   # a pause ends with the client
            if self.on_disconnect is not None:
                self.on_disconnect()
            log.info("client %s disconnected; %d frames and %.1f MB sent so far", addr[0], self.stats["frames"],
                     self.stats["bytes"] / 2**20)

    @staticmethod
    def _send(sock, data: bytes):
        sock.sendall(data)

    def _next_message(self, timeout: float = 0.25):
        """The next message for the client: small ones before frames. Blocks up to `timeout`."""
        with self._cv:
            if not self._ctl and not self._frames:
                self._cv.wait(timeout)
            if self._ctl:
                return self._ctl.popleft()
            if self._frames:
                chunk, is_frame, msg = self._frames.popleft()
                if is_frame:
                    self._per_chunk[chunk] -= 1
                    self.stats["frames"] += 1
                return msg
            return None

    # --- receive thread of a client ----------------------------------------
    def _recv_loop(self, sess: _Session):
        rd = wire.MessageReader()
        try:
            while not sess.end.is_set() and not self._stop.is_set():
                data = sess.sock.recv(1 << 16)
                if not data:
                    break
                try:
                    for m in rd.feed(data):
                        self._handle(sess, m)
                except (wire.ProtocolError, struct.error, UnicodeDecodeError) as e:
                    self.log(f"closing the connection: malformed message ({e})", LOG_WARN)
                    break
        except OSError:
            pass
        finally:
            sess.end.set()
            with self._cv:
                self._cv.notify_all()

    def _handle(self, sess: _Session, m: dict):
        t = m["type"]
        if t == wire.T_PING:
            self.stats["pings"] += 1
            self._put_ctl(wire.encode_pong(m))
        elif t == wire.T_CONTROL:
            self.stats["controls"] += 1
            self.last_control = m
            flags = m["flags"]
            if flags & wire.CTRL_QUIT:
                self.quit_seen = True
                log.info("the client asked to quit")
                sess.end.set()      # the session thread closes the socket and, with --exit-on-quit, stops
                return
            if self.on_control is not None:
                self.on_control(m)
            self.last_control_at = time.monotonic()
            if self.backpressure is not None:
                self.backpressure.on_control(m, self.last_control_at)
            elif flags & wire.CTRL_PAUSE and not self._pause_warned:
                self._pause_warned = True
                self.log("pause is not handled: the throttle is off (--no-throttle), the engine goes on", LOG_WARN)
            if flags & wire.CTRL_POSES:
                # swapped out under the same lock by take_pose_control() on the engine's thread, so a
                # CONTROL that arrives while that runs is kept for the next chunk, not lost
                with self._cv:
                    self._pose_control = m
        elif t == wire.T_LOG:
            log.info("client says: %s", m["text"])

    def throttle(self):
        """For LiveSource.throttle: on the engine's generation thread, before each chunk. Returns as
        soon as the bridge is stopping, so close() is not kept waiting by a pause."""
        if self.backpressure is None:
            return ""
        return self.backpressure.block(self._stop)

    # --- the consumer: frames from the source ------------------------------
    def serve(self, src, vram_of=None, chunks_f=None):
        """Pull frames from `src` until it ends or stop() is called. `src` is a LiveSource, or
        anything with frames(), ready, error, warm_chunks, warm_progress, timing_rows,
        dropped_chunks, frames_per_chunk. `vram_of()` returns (used_mb, total_mb)."""
        w, h, enc = self.hello["width"], self.hello["height"], self.encoder
        stride = getattr(src, "frames_per_chunk", 16)
        cur, last_warm, t_serve = None, -1, None
        try:
            for f in src.frames():
                if self._stop.is_set() or src.error is not None:
                    break
                if not src.ready.is_set():
                    self.stats["warm_dropped"] += 1
                    if src.warm_progress != last_warm:
                        last_warm = src.warm_progress
                        self.log(f"warming up: chunk {last_warm} of {src.warm_chunks}")
                    continue
                if t_serve is None:
                    t_serve = time.monotonic()
                    log.warning("warm-up done at chunk %d: streaming from now on", f.chunk)
                    self.log("warm-up done: streaming now")
                if cur is None or f.chunk != cur["chunk"]:
                    if cur is not None:
                        self._close_chunk(cur, src, vram_of, chunks_f, stride)
                    cur = dict(chunk=f.chunk, frames=0, produced=0, bytes=0, ms=[], gen_start=f.chunk_gen_start,
                               last_ready=0.0, first_send=0)
                cur["produced"] += 1
                cur["last_ready"] = f.t_ready
                if self.has_client():
                    data = enc(f.rgb)
                    t_send = wire.now_ns()
                    msg = wire.encode_frame(f.chunk, f.idx, f.stride, w, h, enc.codec, data,
                                            ns(f.chunk_gen_start), ns(f.t_ready), t_send)
                    if self.send_frame(f.chunk, msg):
                        cur["frames"] += 1
                        cur["bytes"] += len(msg)
                        cur["ms"].append(enc.last_ms)
                        cur["first_send"] = cur["first_send"] or t_send
                if f.idx == f.stride - 1:      # the first chunk of a rollout has 13: it closes on the next one
                    self._close_chunk(cur, src, vram_of, chunks_f, stride)
                    cur = None
            if cur is not None:
                self._close_chunk(cur, src, vram_of, chunks_f, stride)
        finally:
            self.served_s = 0.0 if t_serve is None else time.monotonic() - t_serve
            if src.error is not None:
                log.error("the source failed: %r", src.error)
                self.log(f"the engine stopped: {src.error}", LOG_WARN)
                self.stop()

    def _close_chunk(self, c: dict, src, vram_of, chunks_f, stride: int):
        """The chunk's frames are queued: announce it (STATS), log it, write its row."""
        self.stats["chunks"] += 1
        row = self._timing_row(src, c["chunk"])
        used = total = 0
        if vram_of is not None:
            used, total = vram_of()
        # the engine counts queue items, one latent group of 4 frames under LINGBOT_DECODE_FIRST
        dropped = src.dropped_chunks // max(1, stride // FRAMES_PER_LATENT) + self.dropped_chunks
        queued = self.queue_depth()
        if self.has_client():
            self._tail(c["chunk"], wire.encode_stats(
                c["chunk"], ns(row["gen_start"]) if row else ns(c["gen_start"]),
                ns(row["dit_end"]) if row else 0, ns(c["last_ready"]), row["s_per_chunk"] if row else math.nan,
                c["frames"], dropped_chunks=dropped, queue_chunks=queued // stride,
                vram_used_mb=used, vram_total_mb=total))
        ack = self.acks.get(c["chunk"])
        rollout = ack[0] if ack else None
        if chunks_f is not None:
            spc = row["s_per_chunk"] if row else math.nan
            rec = dict(chunk=c["chunk"], rollout=rollout, frames=c["frames"], produced=c["produced"],
                       kb=round(c["bytes"] / 1024.0 / c["frames"], 2) if c["frames"] else None,
                       enc_ms=round(statistics.median(c["ms"]), 3) if c["ms"] else None,
                       s_per_chunk=None if spc != spc else round(spc, 4),
                       t_gen_start_ns=ns(row["gen_start"]) if row else ns(c["gen_start"]),
                       t_dit_end_ns=ns(row["dit_end"]) if row else None,
                       t_last_ready_ns=ns(c["last_ready"]), t_first_send_ns=c["first_send"] or None,
                       queue_frames=queued, dropped_engine=src.dropped_chunks, dropped_bridge=self.dropped_chunks,
                       vram_used_mb=used, vram_total_mb=total)
            if ack:
                s = ack[1]
                on = s["onset"]
                rec["ack"] = dict(forward=round(s["forward"], 3), strafe=round(s["strafe"], 3),
                                  yaw=round(s["yaw"], 3), seq=s["seq"], reset=s["reset"],
                                  onset=None if on is None else {k: on[k] for k in ("seq", "slot", "idx")},
                                  poses=s["applied"] is not None)
            chunks_f.write(json.dumps(rec) + "\n")
        if self.stats["chunks"] % self.log_every == 0 or 0 < c["frames"] < c["produced"]:
            kb = f"{c['bytes'] / 1024.0 / c['frames']:.1f}" if c["frames"] else "-"
            enc = f"{statistics.median(c['ms']):.2f}" if c["ms"] else "-"
            gap = f"{row['s_per_chunk']:.3f}" if row and row["s_per_chunk"] == row["s_per_chunk"] else "-"
            log.info("CHUNK chunk=%d rollout=%s frames=%d/%d kb=%s enc_ms=%s s_per_chunk=%s queue=%d "
                     "dropped=%d ack_forward=%s",
                     c["chunk"], rollout, c["frames"], c["produced"], kb, enc, gap, queued, dropped,
                     f"{ack[1]['forward']:+.2f}" if ack else "-")

    @staticmethod
    def _timing_row(src, chunk: int):
        """The engine's timing row of `chunk`. Rows come in chunk order, so it is at the end."""
        for r in reversed(src.timing_rows):
            if r["chunk"] == chunk:
                return r
            if r["chunk"] < chunk:
                break
        return None


# --- the engine half ---------------------------------------------------------
def build_source(args, out_dir):
    """Late imports: --help and the tests must work without the engine, which lives in its own
    venv. The wiring is the non-dry branch of cmd_play (lingbot/cli.py), or its dry branch."""
    from lingbot import cli  # the engine repository, installed editable
    if args.scene not in cli.SCENES:
        raise SystemExit(f"bridge: unknown scene {args.scene!r}; choose from {sorted(cli.SCENES)}")
    # The environment cmd_play sets (cli._env): the Inductor cache and CUDA on the PATH.
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(cli.REPO, ".inductor_cache"))
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
    scene_dir = os.path.join(cli.REPO, cli.SCENES[args.scene])
    with contextlib.closing(open(os.path.join(scene_dir, "prompt.txt"), encoding="utf-8")) as f:
        prompt = args.prompt or f.read().strip()

    import torch
    from lingbot.play.control import InputState
    from lingbot.play.live import DryPipe, LiveSource, build_pipe, output_size
    control = InputState(mode=args.input_mode)
    if args.dry and args.depth_adapter:
        raise SystemExit("bridge: --depth-adapter needs the real model; the stand-in has no DiT")
    if args.dry:
        # one warm chunk, not none: the stand-in samples its first chunk the moment it starts, before
        # the hooks below are in place, and warm-up chunks get no ACK by design
        for k, v in {"LINGBOT_VAE_FUSED": "1", "LINGBOT_VAE_STREAM": "1", "LINGBOT_DECODE_FIRST": "1",
                     "LINGBOT_WARM_CHUNKS": "1"}.items():
            os.environ.setdefault(k, v)
        # about real time by default (a chunk a second), so the renderer's pacing gets something
        # realistic; shorter chunks make the wiring checks fast
        pipe = DryPipe(n_chunks=3, chunk_seconds=args.dry_chunk_seconds, h=464, w=832, decode_first=True)
        width, height, img = 832, 464, None
    else:
        from PIL import Image
        img = Image.open(args.image or os.path.join(scene_dir, "image.jpg")).convert("RGB")
        width, height = output_size(*img.size)
        pipe = build_pipe(os.path.join(cli.REPO, cli.CKPT_DIR), os.path.join(cli.REPO, cli.ASSETS_DIR),
                          preset=args.preset, local_attn_size=args.local_attn_size,
                          sink_size=args.sink_size, decoder_device_id=args.decoder_gpu)
        if args.depth_adapter:
            attach_depth_adapter(pipe, args)
    # the queue holds what the engine made and this process has not taken yet; 4 chunks is also the
    # pinned-buffer pool, beyond that the engine drops at the sink
    src = LiveSource(pipe, img, args.action_path or scene_dir, prompt, frame_num=args.frame_num,
                     chunk_size=args.chunk_size, seed=args.seed,
                     timing_tsv=str(out_dir / "timing.tsv") if out_dir else None, width=width, height=height,
                     loop=True, control=control, max_chunks_queued=4)
    # The scene's intrinsics go out in HELLO: the six example scenes do not share one camera (lake and wall
    # fx 415.5, castle/alley/dragon 502.9, stonehenge 476.9), and the renderer's reprojection must use the
    # one the model sees
    src.intrinsics = scene_intrinsics(args.action_path or scene_dir, width, height)
    return src, control, torch


def scene_intrinsics(action_path, width, height):
    """The scene's intrinsics on the stream, the way the engine uses them (pipelines/lingbot_world.py): the
    first row of intrinsics.npy, given for the 832x480 originals, scaled to width x height and not cropped
    (reference/wan/utils/cam_utils.py, get_Ks_transformed), in float32 like the engine's tensors. The formula
    is copied rather than imported: importing wan runs reference/wan/modules/t5.py, which wants a CUDA device
    the moment it is imported, and the tests run on the Mac."""
    import numpy as np
    scale = np.asarray([width / 832.0, height / 480.0, width / 832.0, height / 480.0], dtype=np.float32)
    ks = np.load(os.path.join(action_path, "intrinsics.npy"))          # .npy: read whole, nothing left open
    return tuple(float(v) for v in np.asarray(ks[0], dtype=np.float32) * scale)


def attach_depth_adapter(pipe, args):
    """D1's adapter around the engine's model (train/depth_adapter.py), with its weights and the source
    of its condition (train/depth_source.py). The engine is not touched: pipe.model is replaced, as the
    recording script's tap replaces it, and that before LiveSource is built and anything is traced.
    The fast preset compiles the whole DiT, so pipe.model is torch.compile's wrapper: the adapter then
    goes around it (OuterDepthAdapter: the convolution is exchanged inside, the depth channels are
    joined to y outside, and the blocks stay compiled). A plain model gets DepthAdapter, as in training.
    The source is kept on the adapter as depth_source; install_hooks reads it at every chunk."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
    import numpy as np
    import torch
    from depth_adapter import DEPTH_CHANNELS, DepthAdapter, OuterDepthAdapter
    from depth_source import ScriptDepth
    if not args.depth_script:
        raise SystemExit("bridge: --depth-adapter needs --depth-script (where the condition comes from)")
    source = ScriptDepth(args.depth_script, tag=args.depth_tag, scale=args.depth_scale)
    adapter = OuterDepthAdapter(pipe.model) if getattr(pipe.model, "_orig_mod", None) is not None \
        else DepthAdapter(pipe.model)
    path = Path(args.depth_adapter).expanduser()
    if not path.is_file():
        raise SystemExit(f"bridge: no adapter at {path}")
    if path.suffix == ".npz":
        adapter.load(path)
    else:
        with torch.no_grad():
            adapter.depth_weight.copy_(torch.from_numpy(np.load(path)).to(adapter.depth_weight.device))
    adapter.scale = args.alpha
    adapter.depth_source = source
    first = torch.from_numpy(source(0))                                   # [F, lat_h, lat_w]
    adapter.set_condition(torch.zeros(DEPTH_CHANNELS, *first.shape))     # NO_INFORMATION until a chunk asks
    pipe.model = adapter
    log.warning("depth adapter %s: %.3f m/u, %d chunks of labels from %s, strength %.2f", path.name, source.a,
                len(source), source.dir.name, args.alpha)
    return adapter


def install_hooks(args, server: BridgeServer, src, control, torch):
    """Wrap the two hooks LiveSource left on the pipe. Both wrappers run on the engine's generation
    thread and only queue messages, never do I/O."""
    import numpy as np
    pipe = src.pipe
    gate, provider = pipe.chunk_gate, pipe.pose_provider
    depth = getattr(getattr(pipe, "model", None), "depth_source", None)   # the adapter's condition, when there is one

    def chunk_gate(chunk_id):
        # G1b (data/metrics/2026-12-08_G1b_vram): every rollout decodes on a new CUDA stream, so the
        # caching allocator cannot hand it the blocks the last one freed; released here, at the
        # rollout's start, the card stays at about 20 GB instead of climbing to 32 GB
        if chunk_id == 0 and not args.no_empty_cache and torch.cuda.is_available():
            t = time.perf_counter()
            torch.cuda.empty_cache()
            log.info("empty_cache at the start of a rollout: %.1f ms", (time.perf_counter() - t) * 1000.0)
        return gate(chunk_id)

    def pose_provider(chunk_id, n_latents):
        t_sample = wire.now_ns()
        if depth is not None:                               # this chunk's labels, before the chunk's forwards
            # Onto the card here, once: the engine has just synchronised for the late sample. Left on the
            # host, the adapter would copy it inside every forward, and a copy from pageable memory waits for
            # the stream, so the host could no longer run ahead of the GPU between two denoising steps.
            pipe.model.set_depth(torch.from_numpy(depth(chunk_id)).to(pipe.model.depth_weight.device))
        applied = None          # (t_client, poses) when this chunk is made with the poses of a client's CONTROL
        try:
            rel = provider(chunk_id, n_latents)     # the engine samples the input here, or raises RolloutReset
            ctl = server.take_pose_control(n_latents)
            if ctl is not None:
                poses = ctl["poses"]
                if chunk_id == 0:
                    # the first chunk of a rollout is the anchor. The engine only forces its first pose
                    # to identity; the rest are replaced too, so both sides start from the same place.
                    poses = [wire.IDENTITY_POSE] * n_latents
                rel = np.asarray(poses, dtype=np.float32).reshape(n_latents, 4, 4)
                applied = (ctl["t_client"], poses)
            return rel
        finally:
            # the sample is logged whether or not this raised RolloutReset (a reset by the player);
            # chunks before the warm-up are not streamed, so they get no ACK either
            if control.consumed and control.consumed[-1][0] >= src.warm_chunks:
                server.note_ack(*control.consumed[-1], t_sample_ns=t_sample, applied=applied)

    pipe.chunk_gate, pipe.pose_provider = chunk_gate, pose_provider


class KeySource:
    """Where the keys come from: the script or the client. Switchable while the model stays loaded,
    so one bridge serves the scripted run and then the hands-on one. SIGUSR1 only asks; the input
    thread does the switch, because a signal handler must not take locks."""

    def __init__(self, client: bool):
        self.client = client
        self._asked = False

    def ask_to_switch(self):
        self._asked = True

    def switched(self) -> bool:
        if self._asked:
            self._asked, self.client = False, not self.client
            return True
        return False


def feed_input(src, control, server: BridgeServer, keys: KeySource, stop: threading.Event):
    """The input thread. In script mode it polls the engine's scripted taps into InputState at the rate
    lingbot play does: W for 0.4 s every 2.5 s, counted from the end of the warm-up, as play_loop
    does. In client mode it idles, and the server's receive thread feeds the keys."""
    from lingbot.play.window import POLL_HZ, ScriptedKeys
    script, seq, prev = None, 0, set()
    while not stop.wait(1.0 / POLL_HZ):
        if keys.switched():
            control.release_all()      # whatever was held does not carry over to the other source
            script = None              # the taps count from the switch
            where = "client" if keys.client else "script"
            log.warning("keys now come from the %s", where)
            server.log(f"keys now come from the {where}")
        if keys.client:
            continue
        if script is None:
            if not src.ready.is_set():
                control.update(set())
                continue
            script = ScriptedKeys(time.monotonic())
        held, reset, _, dx, dy = script.poll()
        if held and not prev:
            seq += 1
        control.update(held, dx, dy, seq=seq, reset=reset)
        prev = held


def vram_of(torch):
    def vram():
        if not torch.cuda.is_available():
            return 0, 0
        free, total = torch.cuda.mem_get_info()
        return int((total - free) / 2**20), int(total / 2**20)
    return vram


def stop_after(src, seconds: float, server: BridgeServer):
    src.ready.wait()
    time.sleep(seconds)
    log.warning("--seconds %g reached: stopping", seconds)
    server.stop()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bridge", description=__doc__.split("\n\n")[1],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--host", default="127.0.0.1", help="the renderer arrives through an SSH tunnel")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--scene", default="lake", help="one of the engine's example scenes")
    p.add_argument("--image", default=None, help="first frame (default: the scene's image.jpg)")
    p.add_argument("--action_path", default=None, help="directory with intrinsics.npy (default: the scene's)")
    p.add_argument("--prompt", default=None, help="default: the scene's prompt.txt")
    p.add_argument("--preset", choices=("fast", "exact"), default="fast")
    p.add_argument("--chunk_size", type=int, default=4, help="latents per chunk (4 = 16 frames)")
    p.add_argument("--frame_num", type=int, default=361, help="frames per rollout, as lingbot play")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input-mode", choices=("history", "hold"), default="history")
    p.add_argument("--local_attn_size", type=int, default=18)
    p.add_argument("--sink_size", type=int, default=6)
    p.add_argument("--decoder-gpu", default=None, help="decode on this GPU")
    p.add_argument("--keys", choices=("script", "client"), default="script",
                   help="script: W for 0.4 s every 2.5 s, the headless schedule of lingbot play; "
                        "client: the keys and mouse the renderer sends. SIGUSR1 switches between "
                        "them while the bridge runs (pkill -USR1 -f \"[b]ridge.py\")")
    p.add_argument("--codec", choices=("raw", "jpeg"), default="jpeg")
    p.add_argument("--jpeg-quality", type=int, default=75)
    p.add_argument("--jpeg-subsampling", choices=tuple(SUBSAMPLING), default="4:2:0")
    p.add_argument("--queue-ms", type=float, default=1500.0,
                   help="frames may wait this long in the send queue before the oldest chunk is dropped")
    p.add_argument("--no-empty-cache", action="store_true",
                   help="do not release the CUDA allocator's cache at the start of a rollout")
    p.add_argument("--out", default=None, help="write timing.tsv, bridge_chunks.jsonl and summary.json here")
    p.add_argument("--seconds", type=float, default=0.0, help="stop this long after the warm-up (0: never)")
    p.add_argument("--exit-on-quit", action="store_true", help="stop when the client asks to quit")
    p.add_argument("--depth-adapter", default=None,
                   help="D1's adapter around the engine's model: the depth weights (train/depth_adapter.py's "
                        ".npz, or a .npy of them). Needs --depth-script")
    p.add_argument("--depth-script", default=None,
                   help="a recording directory: its labels, on its gauge, are the condition chunk by chunk "
                        "(train/depth_source.py), until the client has a map to send")
    p.add_argument("--depth-scale", type=float, default=None,
                   help="metres per u for --depth-script (default: the recording's gauge)")
    p.add_argument("--depth-tag", default="_metric", help="the recording's label set (train/pseudo_depth.py --tag)")
    p.add_argument("--alpha", type=float, default=1.0, help="the condition's strength (train/depth_adapter.py)")
    p.add_argument("--dry", action="store_true", help="CPU stand-in model: checks the wiring, no GPU")
    p.add_argument("--dry-chunk-seconds", type=float, default=1.0,
                   help="with --dry: how long the stand-in takes per chunk (1.0 is about real time)")
    p.add_argument("--no-throttle", action="store_true",
                   help="v0: never hold the engine, whatever the client's CONTROL says (pause, buffer depth)")
    p.add_argument("--throttle-margin", type=int, default=backpressure.DEFAULT_MARGIN_FRAMES,
                   help="hold the next chunk while the client's buffer is deeper than its target plus this many frames")
    p.add_argument("--throttle-stale-s", type=float, default=backpressure.DEFAULT_STALE_S,
                   help="no CONTROL for this long: nothing is held (no client, or the client stopped)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    out = None
    if args.out:
        out = Path(args.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)

    t_build = time.monotonic()
    try:
        src, control, torch = build_source(args, out)   # starts generating and warming up
    except (ImportError, OSError, RuntimeError, ValueError) as e:   # RuntimeError: LiveSource's env check
        print(f"bridge: {e}", file=sys.stderr)
        return 2
    build_s = time.monotonic() - t_build
    server = BridgeServer(dict(width=src.width, height=src.height, fps=src.fps, frames_per_chunk=src.frames_per_chunk,
                               scene=args.scene, prompt=src.prompt, intrinsics=getattr(src, "intrinsics", None)),
                          args.host, args.port, codec=args.codec, jpeg_quality=args.jpeg_quality,
                          jpeg_subsampling=args.jpeg_subsampling, queue_frames=round(args.queue_ms / 1000.0 * src.fps),
                          exit_on_quit=args.exit_on_quit)
    try:
        server.start()
    except OSError as e:
        print(f"bridge: {e}", file=sys.stderr)
        src.close()
        return 2
    for sig in (signal.SIGTERM, signal.SIGINT):   # both end the bridge the same way
        signal.signal(sig, lambda *_: server.request_stop())
    log.warning("bridge listening on %s:%d (%dx%d, %s, keys from %s); model built in %.1f s, warming up",
                args.host, server.port, src.width, src.height, args.codec, args.keys, build_s)

    stop_input = threading.Event()
    keys = KeySource(args.keys == "client")
    signal.signal(signal.SIGUSR1, lambda *_: keys.ask_to_switch())
    warned = []

    def on_control(m):
        if keys.client:
            control.update(wire.bits_to_keys(m["keys"]), m["dx"], m["dy"], seq=m["seq"],
                           reset=bool(m["flags"] & wire.CTRL_RESET))
        elif m["keys"] and not warned:
            warned.append(True)
            server.log("keys come from the script here: SIGUSR1 to the bridge switches to the client",
                       LOG_WARN)

    rc = 0
    try:
        install_hooks(args, server, src, control, torch)
        throttle_f = None
        if not args.no_throttle:
            server.backpressure = backpressure.Backpressure(args.throttle_margin, args.throttle_stale_s)
            if out:
                throttle_f = open(out / "throttle.jsonl", "w")

                def on_event(e, f=throttle_f):      # the generation thread: write and go
                    f.write(json.dumps(e) + "\n")
                    f.flush()
                    log.info("HELD reason=%s seconds=%.3f depth=%d target=%d", e["reason"], e["seconds"], e["depth"],
                             e["target"])
                    server.log(f"held {e['seconds']:.3f} s ({e['reason']}; buffer {e['depth']} of {e['target']} + margin)", LOG_WARN)
            server.backpressure.on_event = on_event
            src.throttle = server.throttle
        server.on_control = on_control
        server.on_disconnect = control.release_all
        threading.Thread(target=feed_input, args=(src, control, server, keys, stop_input),
                         name="input", daemon=True).start()
        if args.seconds > 0:
            threading.Thread(target=stop_after, args=(src, args.seconds, server), name="bridge-timer",
                             daemon=True).start()
        with (open(out / "bridge_chunks.jsonl", "w") if out else contextlib.nullcontext()) as chunks_f:
            server.serve(src, vram_of=vram_of(torch), chunks_f=chunks_f)
        if src.error is not None:
            rc = 1
    finally:
        stop_input.set()
        server.stop()
        src.close()
        if throttle_f is not None:
            throttle_f.close()

    s, enc = server.stats, server.encoder
    spc = [r["s_per_chunk"] for r in src.timing_rows[1:] if r["s_per_chunk"] == r["s_per_chunk"]]
    summary = dict(
        chunks=s["chunks"], frames=s["frames"], bytes=s["bytes"], clients=s["clients"], acks=s["acks"],
        controls=s["controls"], pings=s["pings"], warm_dropped_frames=s["warm_dropped"], served_s=round(server.served_s, 1),
        encode_ms_p50=median(enc.ms), kb_p50=median(enc.kb), s_per_chunk_median=median(spc),
        dropped_engine=src.dropped_chunks, dropped_bridge_chunks=server.dropped_chunks,
        dropped_bridge_frames=server.frames_dropped, rollouts=server.rollout, build_s=round(build_s, 1),
        error=repr(src.error) if src.error else None,
        throttle=None if server.backpressure is None else server.backpressure.summary(),
        config=vars(args))
    if out:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"BRIDGE chunks={summary['chunks']} frames={summary['frames']} sent={summary['bytes'] / 2**20:.1f}MB "
          f"enc_ms_p50={summary['encode_ms_p50']} kb_p50={summary['kb_p50']} "
          f"s_per_chunk_median={summary['s_per_chunk_median']} "
          f"dropped_engine={summary['dropped_engine']} dropped_bridge={summary['dropped_bridge_chunks']} "
          f"rollouts={summary['rollouts']} warm_dropped={summary['warm_dropped_frames']} "
          f"clients={summary['clients']} served={summary['served_s']}s error={summary['error']}"
          + ("" if summary["throttle"] is None else " THROTTLE " + backpressure.describe(summary["throttle"])))
    if src.error is not None:
        print(f"bridge: the source failed: {src.error}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
