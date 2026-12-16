#!/usr/bin/env python3
"""Mock bridge: stands in for the cloud pod so the renderer can be built on the Mac.

Speaks protocol/PROTOCOL.md like the real bridge will, but instead of the world model it either
synthesises test frames or replays a recording. Standard library only (JPEG output needs Pillow).

    python3 mock/mock_bridge.py --port 9000 --jitter-ms 40 --drop-every 7
    python3 mock/mock_bridge.py --replay data/recordings/g1_lake --replay-timing recorded

The synthetic frame is a test card: scrolling colour stripes for motion, a progress bar that fills
over one chunk and resets for pacing, yellow edges on a chunk's first frame, and one block per key.

Timing follows the engine (lingbot/play/live.py and control.py): a chunk takes `gen` seconds, its
frames leave in groups of four (the first group about half way through the chunk), and input is
sampled once per chunk start in the engine's default `history` mode, which costs every key one
chunk period of lag.

Camera poses are handled the way the engine's pipeline does: the newest CONTROL that carries four
relative poses (the renderer's `--poses`) is used by the chunk that starts next and echoed in its
ACK, and the card scrolls by those poses instead of by the keys. A reset, or `--rollout-frames`
frames into a rollout, starts a new rollout: its first chunk has 13 frames, as the engine's has,
and the stream's chunk number goes on.

Backpressure (B1, 12 月 15 日) is the real bridge's rule, shared from protocol/backpressure.py:
before each chunk the mock waits while the newest CONTROL says pause, or says the client's buffer is
deeper than its target plus a margin; with no CONTROL for 2 s nothing is held. `--no-throttle` is the
old behaviour (the pause only froze the client's picture).

A recording replays with the ACKs the test card would send for rollouts: the first chunk sent, the
chunk after a client's RESET, and every `--rollout-frames` frames, is flagged FIRST and echoes the
anchor's identity poses; the other chunks echo the client's poses. The frames are the recording's
and were not made from the client's poses, so the echo only lets the client's maths (reprojection)
run on real pictures, and a reset does not rewind the pictures.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import io
import json
import logging
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol"))
import backpressure  # noqa: E402
import wire  # noqa: E402

log = logging.getLogger("mock")

FRAMES_PER_LATENT = 4
SLOT_SECONDS = 0.25                   # engine constant: TEMPORAL_STRIDE / FPS
DIT_SHARE = 0.65                      # the DiT's share of a chunk (0.64 s of 0.98 s measured)
MOUSE_PIXELS_PER_FULL_AXIS = 1200.0   # engine constants from lingbot/play/control.py
WALK_SCALE = 0.5
SUBSAMPLING = {"4:2:0": 2, "4:2:2": 1, "4:4:4": 0}   # the names libjpeg and Pillow use for these values


# 引擎 lake 场景的内参，按 832x464 的像素（上游 examples/03/intrinsics.npy 的第一行，原图 832x480：x 不变，y 乘 464/480）。
# 和渲染器 camera/Reproject.h 的 kLakeIntrinsics 是同一组数。
LAKE_INTRINSICS = (415.529785, 415.6922 * 464.0 / 480.0, 415.777863, 239.777786 * 464.0 / 480.0)


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 9000
    width: int = 832
    height: int = 464
    fps: float = 16.0
    frames_per_chunk: int = 16
    gen_ms: float | None = None       # None: exactly real time (frames_per_chunk / fps)
    first_frame_share: float = 0.5    # the first frame group is ready this far into the chunk
    latency_ms: float = 0.0           # delay before the first chunk (first-chunk latency)
    jitter_ms: float = 0.0            # sigma of the per-chunk generation time
    drop_every: int = 0               # drop every Nth chunk (0: never)
    stall_every: int = 0              # every Nth chunk starts late by stall_ms
    stall_ms: float = 0.0
    codec: str = "raw"                # raw | jpeg
    jpeg_quality: int = 75            # the bridge's default, see data/metrics/2026-12-09_jpeg_quality
    jpeg_subsampling: str = "4:2:0"
    speed: float = 4.0                # scroll speed of the test card, pixels per frame
    duration_s: float = 0.0           # 0: until the client disconnects
    replay: str | None = None
    replay_timing: str = "uniform"    # uniform | recorded
    include_warm: bool = False        # replay warm-up chunks too
    scene: str = "mock"
    prompt: str = ""
    # HELLO 里带的内参，按 832x464 的像素：默认是引擎 lake 场景的（上游 examples/03 的 intrinsics.npy 第一行，
    # fy、cy 乘 464/480），长城是同一组；回放的录制也来自这两个场景
    intrinsics: tuple | None = None
    rollout_frames: int = 0          # end a rollout after this many frames and start a new one, as the
                                     # engine does after --frame_num (361: about 22 s). 0: never
    # B3b（12 月 16 日）：一轮的首块比正常节奏晚这么多才生成（真引擎量到 0.37 到 0.8 秒，见
    # docs/sessions/B3b-起步的缓冲.md；B1 的四遍是 1.33 到 1.60 秒对稳态的 0.94 到 0.96）
    rollout_start_ms: float = 500.0
    seed: int = 1
    throttle: bool = True            # B1: hold the next chunk on the client's pause flag and buffer depth
    throttle_margin: int = backpressure.DEFAULT_MARGIN_FRAMES

    @property
    def period(self) -> float:
        return self.frames_per_chunk / self.fps

    @property
    def latents(self) -> int:
        if self.frames_per_chunk % FRAMES_PER_LATENT:
            raise ValueError(f"frames_per_chunk must be a multiple of {FRAMES_PER_LATENT}")
        return self.frames_per_chunk // FRAMES_PER_LATENT

    @property
    def gen(self) -> float:
        return self.period if self.gen_ms is None else self.gen_ms / 1000.0

    @property
    def codec_id(self) -> int:
        return wire.CODEC_JPEG if self.codec == "jpeg" else wire.CODEC_RAW

    def __post_init__(self):
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg quality must be between 1 and 100")


def slot_first_frame(slot: int, first: bool, stride: int = FRAMES_PER_LATENT) -> int:
    """Index within the chunk of the first RGB frame decoded from latent `slot`. The stream's first
    chunk has the 1+4+4+4 layout (the anchor latent decodes to one frame), later chunks 4+4+4+4."""
    if first:
        return 0 if slot == 0 else 1 + stride * (slot - 1)
    return stride * slot


def chunk_groups(chunk: int, latents: int) -> list[int]:
    """Frames per emission of a chunk (see slot_first_frame)."""
    if chunk == 0:
        return [1] + [FRAMES_PER_LATENT] * (latents - 1)
    return [FRAMES_PER_LATENT] * latents


@dataclass
class ChunkPlan:
    gen_s: float
    drop: bool
    stall_s: float


def plan_chunk(rng: random.Random, gen_s: float, jitter_ms: float, chunk: int, drop_every: int,
               stall_every: int, stall_ms: float) -> ChunkPlan:
    """Generation time, drop and stall of chunk `chunk`. The jitter draw happens for every chunk,
    so the schedule depends only on the seed."""
    g = gen_s + (rng.gauss(0.0, jitter_ms / 1000.0) if jitter_ms else 0.0)
    return ChunkPlan(
        max(0.01, g),
        bool(drop_every and chunk % drop_every == drop_every - 1),
        stall_ms / 1000.0 if stall_every and chunk % stall_every == stall_every - 1 else 0.0,
    )


class HistoryInput:
    """The engine's InputState in its default `history` mode (lingbot/play/control.py), trimmed to
    what the mock needs: the keys held since the previous sample are cut into `slots` equal bins,
    so a tap lands in the latent it was made in and every key costs one chunk period of lag."""

    def __init__(self, slots: int, clock=time.monotonic):
        self.slots = slots
        self._clock = clock
        self.held: set[str] = set()
        self._segments: list[tuple[float, float, frozenset]] = []
        self._mouse: list[tuple[float, float, float]] = []
        self._onsets: list[tuple[float, int | None]] = []
        self._t_last = clock()
        self._t_sample = self._t_last
        self._reset = False
        self.seq = 0
        self.pose_control: dict | None = None   # the latest CONTROL that carries poses, for the chunk that starts next
        self._bad_poses = False

    def take_poses(self):
        """The poses the chunk that starts now is generated with, read the way the engine's pipeline
        reads them: the newest CONTROL that carries poses, used once. (t_client, poses), or None when
        the client only sends keys or sent a number of poses a chunk cannot use."""
        m, self.pose_control = self.pose_control, None
        if m is None:
            return None
        if m["n_poses"] != self.slots:
            if not self._bad_poses:
                self._bad_poses = True
                log.warning("a CONTROL came with %d poses, not %d: that chunk is driven by the keys",
                            m["n_poses"], self.slots)
            return None
        return m["t_client"], m["poses"]

    def update(self, keys, dx: float = 0.0, dy: float = 0.0, seq: int | None = None, reset: bool = False):
        now = self._clock()
        self._close(now)
        if keys and not self.held:
            self._onsets.append((now, seq))
        self.held = set(keys)
        if dx or dy:
            self._mouse.append((now, float(dx), float(dy)))
        if seq is not None:
            self.seq = int(seq)
        self._reset = self._reset or bool(reset)

    def _close(self, now: float):
        if self.held and now > self._t_last:
            self._segments.append((self._t_last, now, frozenset(self.held)))
        self._t_last = now

    def pending_reset(self) -> bool:
        """A RESET arrived since the last sample but has not been consumed yet (the engine would see it
        at the next chunk start)."""
        return self._reset

    def sample(self, chunk_id: int, ignore_reset: bool = False):
        """One axes dict per latent of the next chunk, plus a summary (the ACK). With ignore_reset the
        chunk pretends it started before the client's RESET arrived (B3b: the chunk in flight when the
        client connects is a leftover of the old rollout); the RESET stays pending for the next chunk."""
        now = self._clock()
        self._close(now)
        t0, t1 = self._t_sample, now
        self._t_sample = t1
        # only the last slots x 250 ms count: older input is discarded, as after a stall
        t0 = max(t0, t1 - self.slots * SLOT_SECONDS)
        width = max(t1 - t0, 1e-3) / self.slots
        held = [dict() for _ in range(self.slots)]
        for a, b, keys in self._segments:
            a, b = max(a, t0), min(b, t1)
            if b <= a:
                continue
            for i in range(self.slots):
                ov = min(b, t0 + (i + 1) * width) - max(a, t0 + i * width)
                if ov > 0:
                    for k in keys:
                        held[i][k] = held[i].get(k, 0.0) + ov / width
        mouse = [[0.0, 0.0] for _ in range(self.slots)]
        for t, dx, dy in self._mouse:
            if t >= t0:
                i = min(self.slots - 1, int((t - t0) / width))
                mouse[i][0] += dx
                mouse[i][1] += dy
        onset = None
        in_window = [(t, sq) for t, sq in self._onsets if t0 <= t < t1]
        self._onsets = [(t, sq) for t, sq in self._onsets if t >= t1]
        if in_window:
            t_on, seq_on = in_window[0]
            slot = min(self.slots - 1, int((t_on - t0) / width))
            onset = dict(seq=seq_on, slot=slot, idx=slot_first_frame(slot, chunk_id == 0))
        self._segments.clear()
        self._mouse.clear()
        reset, self._reset = self._reset, False
        if ignore_reset and reset:
            self._reset = True          # 留给下一块的开头（B3b）
            reset = False
        slots = []
        for i in range(self.slots):
            axes = dict(forward=0.0, strafe=0.0, vertical=0.0, pitch=0.0, yaw=0.0, roll=0.0)
            for k, f in held[i].items():
                if k in wire.AXIS_OF_KEY:
                    axis, sign = wire.AXIS_OF_KEY[k]
                    axes[axis] += sign * min(1.0, f)
            shift = max(held[i].get("ShiftLeft", 0.0), held[i].get("ShiftRight", 0.0))
            scale = WALK_SCALE + (1.0 - WALK_SCALE) * min(1.0, shift)
            for a in ("forward", "strafe", "vertical"):
                axes[a] = max(-1.0, min(1.0, axes[a])) * scale
            per_slot = MOUSE_PIXELS_PER_FULL_AXIS * width
            axes["yaw"] = max(-1.0, min(1.0, axes["yaw"] + mouse[i][0] / per_slot))
            axes["pitch"] = max(-1.0, min(1.0, axes["pitch"] - mouse[i][1] / per_slot))
            slots.append(axes)
        mean = {a: sum(s[a] for s in slots) / len(slots) for a in wire.AXES}
        summary = dict(chunk=chunk_id, seq=self.seq, reset=reset, first=chunk_id == 0, onset=onset,
                       axes=mean, slot_ms=width * 1000.0)
        return slots, summary


class SyntheticPattern:
    """The test card. Pure Python: a frame is a few dozen row slices."""
    STRIPE = 16
    COLOURS = ((196, 64, 64), (64, 196, 96), (64, 96, 220), (232, 208, 64),
               (150, 70, 190), (64, 196, 208), (230, 130, 50), (120, 220, 80))
    BAND = 24
    EDGE = 8
    MARK = (255, 230, 0)
    BACK = (28, 28, 36)
    KEY_ORDER = ("KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE",
                 "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Shift")
    KEY_COLOUR = {"KeyW": (240, 240, 240), "KeyA": (240, 240, 240), "KeyS": (240, 240, 240),
                  "KeyD": (240, 240, 240), "KeyQ": (80, 220, 230), "KeyE": (80, 220, 230),
                  "ArrowLeft": (240, 150, 60), "ArrowRight": (240, 150, 60),
                  "ArrowUp": (240, 150, 60), "ArrowDown": (240, 150, 60), "Shift": (190, 110, 230)}

    def __init__(self, width: int, height: int):
        if width < 8 or height < 8:
            raise ValueError("the test card needs at least 8x8 pixels")
        self.w, self.h, self.w3 = width, height, width * 3
        unit = b"".join(bytes(c) * self.STRIPE for c in self.COLOURS)
        self.period = len(unit)
        reps = -(-(self.period + self.w3) // self.period)
        self._unit = unit * reps
        self._dim = bytes(int(b * 0.55) for b in unit) * reps
        self.band = min(self.BAND, self.h // 4)

    @staticmethod
    def step(offset: float, axes: dict, speed: float) -> float:
        """Scroll offset after one frame shown under `axes`, the slot's applied camera control."""
        return offset + speed * (1.0 + 2.0 * axes.get("forward", 0.0)) + 12.0 * axes.get("yaw", 0.0)

    def frame(self, chunk: int, idx: int, frames_in_chunk: int, keys_bits: int, offset: float,
              marker: bool | None = None) -> bytes:
        """One raw RGB frame. `marker` defaults to the first frame of a chunk."""
        w, w3, band = self.w, self.w3, self.band
        mid_h = self.h - 2 * band
        marker = idx == 0 if marker is None else marker
        mark = bytes(self.MARK)
        edge = mark * self.EDGE

        def row(r: bytes) -> bytes:
            return edge + r[3 * self.EDGE:-3 * self.EDGE] + edge if marker else r

        if marker:
            top = mark * w
        else:
            fill = round((idx + 1) / frames_in_chunk * w)
            top = bytes((255, 255, 255)) * fill + bytes(self.BACK) * (w - fill)
        parts = [row(top) * band]
        off = int(round(offset)) * 3 % self.period
        g = 0
        while g * 16 < mid_h:
            n = min(16, mid_h - g * 16)
            ph = (off + g * 12) % self.period
            r = row(self._unit[ph:ph + w3])
            parts.append(row(self._dim[ph:ph + w3]) * 2 + r * (n - 2) if n >= 4 else r * n)
            g += 1
        parts.append(row(self._keys_row(keys_bits)) * band)
        return b"".join(parts)

    def _keys_row(self, keys_bits: int) -> bytes:
        if self.w < 32:
            return bytes(self.BACK) * self.w
        ba = bytearray(bytes(self.BACK) * self.w)
        slot = (self.w - 16) / len(self.KEY_ORDER)
        bw = max(2, int(slot) - 6)
        for i, name in enumerate(self.KEY_ORDER):
            bit = wire.SHIFT_BIT if name == "Shift" else wire.KEY_BITS[name]
            if keys_bits & bit:
                x0 = min(8 + int(i * slot) + 3, self.w - bw)
                ba[3 * x0:3 * (x0 + bw)] = bytes(self.KEY_COLOUR[name]) * bw
        return bytes(ba)


def load_recording(root: Path):
    """A recording in the format of PROTOCOL.md appendix A: (session dict, list of chunk dicts)."""
    session = json.loads((root / "session.json").read_text())
    ext = "jpg" if session.get("codec") == "jpeg" else "rgb"
    chunks = []
    with open(root / "chunks.jsonl") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                c["files"] = [root / "frames" / f"chunk_{c['chunk']:06d}_f{i:02d}.{ext}"
                              for i in range(c["frames"])]
                chunks.append(c)
    return session, chunks


def _ns(t: float) -> int:
    return int(t * 1e9)


class MockServer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.replay = load_recording(Path(cfg.replay)) if cfg.replay else None
        self.pattern = None if self.replay else SyntheticPattern(cfg.width, cfg.height)
        if self.replay:
            s = self.replay[0]
            cfg.width, cfg.height = s["width"], s["height"]
            cfg.fps, cfg.frames_per_chunk = s["fps"], s["frames_per_chunk"]
            cfg.codec = "jpeg" if s.get("codec") == "jpeg" else "raw"
            cfg.scene, cfg.prompt = s.get("scene", "replay"), s.get("prompt", "")
        self.stats = dict(clients=0, controls=0, frames_sent=0, chunks_sent=0, chunks_dropped=0,
                          stalls=0, pings=0, resets=0, pose_chunks=0, held=0, held_s=0.0)
        self.last_control: dict | None = None
        self.bp = backpressure.Backpressure(cfg.throttle_margin) if cfg.throttle else None
        self.acks = collections.deque(maxlen=256)
        self._server = None
        self._handlers: set[asyncio.Task] = set()

    async def start(self, host: str | None = None, port: int = 0) -> int:
        """Listen; returns the actual port (pass 0 for any free port)."""
        self._server = await asyncio.start_server(self._on_client, host or self.cfg.host, port)
        return self._server.sockets[0].getsockname()[1]

    async def serve_forever(self, verbose: bool = False):
        async with self._server:
            if verbose:
                asyncio.create_task(self._status())
            await self._server.serve_forever()

    async def stop(self):
        for t in list(self._handlers):
            t.cancel()
        if self._handlers:
            await asyncio.gather(*self._handlers, return_exceptions=True)
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _status(self):
        last, last_t = 0, time.monotonic()
        while True:
            await asyncio.sleep(1.0)
            now, n = time.monotonic(), self.stats["frames_sent"]
            log.info("sent %5.1f fps | chunks %d dropped %d stalls %d held %d (%.2f s) | controls %d pings %d "
                     "| clients %d",
                     (n - last) / max(now - last_t, 1e-6), self.stats["chunks_sent"],
                     self.stats["chunks_dropped"], self.stats["stalls"], self.stats["held"],
                     self.stats["held_s"], self.stats["controls"], self.stats["pings"], self.stats["clients"])
            last, last_t = n, now

    @property
    def describe(self) -> str:
        c = self.cfg
        return (f"{c.width}x{c.height} @ {c.fps:g} fps, {c.frames_per_chunk} frames/chunk, {c.codec}, "
                f"gen {c.gen * 1000:.0f} ms, jitter {c.jitter_ms:.0f} ms"
                + (f", replay {c.replay} ({c.replay_timing})" if c.replay else ""))

    def _hello(self) -> bytes:
        c = self.cfg
        return wire.encode_hello(c.width, c.height, c.fps, c.frames_per_chunk, c.codec_id,
                                 scene=c.scene, prompt=c.prompt,
                                 intrinsics=getattr(c, "intrinsics", None) or LAKE_INTRINSICS)

    def _encode(self, rgb: bytes) -> bytes:
        if self.cfg.codec_id == wire.CODEC_RAW:
            return rgb
        from PIL import Image  # only needed for --codec jpeg
        buf = io.BytesIO()
        Image.frombytes("RGB", (self.cfg.width, self.cfg.height), rgb).save(
            buf, "JPEG", quality=self.cfg.jpeg_quality, subsampling=SUBSAMPLING[self.cfg.jpeg_subsampling])
        return buf.getvalue()

    async def _on_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        task = asyncio.current_task()
        self._handlers.add(task)
        try:
            await self._handle(reader, writer)
        finally:
            self._handlers.discard(task)

    async def _handle(self, reader, writer):
        self.stats["clients"] += 1
        peer = writer.get_extra_info("peername")
        log.info("client %s connected (%d connected)", peer, self.stats["clients"])
        inp = HistoryInput(self.cfg.latents)
        stop = asyncio.Event()
        gen = asyncio.create_task(self._generate(writer, inp, stop), name="mock-generate")
        rx = asyncio.create_task(self._receive(reader, writer, inp, stop), name="mock-receive")
        try:
            await asyncio.wait({gen, rx}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop.set()
            for task in (gen, rx):   # the receive side sits in a blocking read; only cancel() ends it
                task.cancel()
            results = await asyncio.gather(gen, rx, return_exceptions=True)
            for task, res in zip((gen, rx), results):
                if isinstance(res, asyncio.CancelledError):
                    continue
                if isinstance(res, (ConnectionResetError, BrokenPipeError)):
                    continue    # the peer went away; the other task can see it before its cancel() lands
                if isinstance(res, BaseException):
                    log.error("%s failed for %s", task.get_name(), peer, exc_info=res)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionResetError, BrokenPipeError):
                pass
            if self.bp is not None:
                self.bp.on_disconnect(time.monotonic())     # a pause ends with the client
            self.stats["clients"] -= 1
            log.info("client %s disconnected", peer)

    async def _hold(self, stop: asyncio.Event) -> float:
        """B1: wait until the backpressure rule says go (the real bridge blocks on its generation
        thread for the same reason). Returns how long it waited."""
        if self.bp is None:
            return 0.0
        reason, t0 = "", 0.0
        while not stop.is_set():
            wait, why = self.bp.hold(time.monotonic())
            if wait <= 0.0:
                break
            if not reason:
                reason, t0 = why, time.monotonic()
            await asyncio.sleep(wait)
        if not reason:
            return 0.0
        held = time.monotonic() - t0
        self.bp.note_wait(reason, held, time.monotonic())
        self.stats["held"] += 1
        self.stats["held_s"] += held
        snap = self.bp.snapshot()
        log.warning("held %.3f s before a chunk (%s; buffer %d of target %d + margin)", held, reason,
                    snap["depth"], snap["target"])
        return held

    async def _receive(self, reader, writer, inp: HistoryInput, stop: asyncio.Event):
        rd = wire.MessageReader()
        try:
            while True:
                data = await reader.read(1 << 16)
                if not data:
                    break
                for m in rd.feed(data):
                    t = m["type"]
                    if t == wire.T_CONTROL:
                        self.stats["controls"] += 1
                        self.last_control = m
                        if self.bp is not None:
                            self.bp.on_control(m, time.monotonic())
                        inp.update(wire.bits_to_keys(m["keys"]), m["dx"], m["dy"], seq=m["seq"],
                                   reset=bool(m["flags"] & wire.CTRL_RESET))
                        if m["flags"] & wire.CTRL_POSES:
                            inp.pose_control = m
                        if m["flags"] & wire.CTRL_QUIT:
                            stop.set()
                    elif t == wire.T_PING:
                        self.stats["pings"] += 1
                        writer.write(wire.encode_pong(m))
                        await writer.drain()
                    elif t == wire.T_LOG:
                        log.info("client says: %s", m["text"])
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            stop.set()

    async def _generate(self, writer, inp: HistoryInput, stop: asyncio.Event):
        cfg = self.cfg
        writer.write(self._hello())
        await writer.drain()
        if self.replay:
            await self._generate_replay(writer, inp, stop)
            return
        await self._sleep(0.001 + cfg.latency_ms / 1000.0, stop)
        rng = random.Random(cfg.seed)
        prev_start = None
        offset = 0.0
        t_stream = time.monotonic()
        chunk = 0                # the stream's chunk number: it goes on across rollouts, as the engine's does
        # B3b：连上时引擎正在放一轮，先发在途的那一块（mid-rollout，16 帧），客户端的 RESET 在下一块开头
        # 才被采到——真引擎就是这样（B1 的数据：客户端收到的头一块是 16 帧的剩块）
        rollout_chunk = 1        # the chunk's place in its rollout; 0 is the first, with the 1+4+4+4 layout
        leftover = True
        rollout_frames = 0
        while not stop.is_set() and (cfg.duration_s <= 0 or time.monotonic() - t_stream < cfg.duration_s):
            await self._hold(stop)       # the engine's chunk gate: before the chunk starts, before its input is sampled
            if stop.is_set():
                break
            if cfg.rollout_frames and rollout_frames >= cfg.rollout_frames:
                rollout_chunk = 0        # the engine starts a new rollout after --frame_num frames
            if not leftover and (rollout_chunk == 0 or inp.pending_reset()):
                # B3b：一轮的首块比正常节奏晚（真引擎量到 0.37 到 0.8 秒）。RESET 在采样的时候才被看到，
                # 但引擎的重开账务（empty_cache 那一段）在生成开始以前
                await self._sleep(cfg.rollout_start_ms / 1000.0, stop)
                if stop.is_set():
                    break
            plan = plan_chunk(rng, cfg.gen, cfg.jitter_ms, chunk, cfg.drop_every, cfg.stall_every,
                              cfg.stall_ms)
            if plan.stall_s > 0:
                self.stats["stalls"] += 1
                await self._sleep(plan.stall_s, stop)
                if stop.is_set():
                    break
            t_start = time.monotonic()
            axes, summary = inp.sample(rollout_chunk, ignore_reset=leftover)  # the engine samples the input as the chunk starts
            summary["chunk"] = chunk                   # ...but the stream numbers chunks across rollouts
            if leftover:
                leftover = False
            elif summary["reset"] and rollout_chunk != 0:
                rollout_chunk = 0        # R ends the rollout: this chunk is the first of the next one
                self.stats["resets"] += 1
            first = rollout_chunk == 0
            summary["first"] = first
            if first:
                offset = 0.0             # a new rollout begins at its first frame, and so does the card
                rollout_frames = 0
            applied = inp.take_poses()   # (t_client, poses) when the client sent them, else None
            if applied is not None:
                if first:
                    applied = (applied[0], [wire.IDENTITY_POSE] * cfg.latents)   # the anchor latent stands still
                axes = self._posed(summary, applied)     # the card moves by the poses, not by the keys
            self._send_ack(writer, summary, t_start, applied)
            idx, t_ready = 0, t_start
            if plan.drop:
                self.stats["chunks_dropped"] += 1
                await self._sleep(plan.gen_s, stop)
            else:
                groups = chunk_groups(rollout_chunk, cfg.latents)
                for j, n in enumerate(groups):
                    ready = t_start + plan.gen_s * (
                        cfg.first_frame_share + (1.0 - cfg.first_frame_share) * (j + 1) / len(groups))
                    await self._sleep(ready - time.monotonic(), stop)
                    if stop.is_set():
                        break
                    t_ready = time.monotonic()
                    slot = axes[min(j, len(axes) - 1)]
                    for _ in range(n):
                        offset = SyntheticPattern.step(offset, slot, cfg.speed)
                        rgb = self.pattern.frame(chunk, idx, sum(groups), wire.keys_to_bits(inp.held), offset)
                        writer.write(wire.encode_frame(chunk, idx, cfg.frames_per_chunk, cfg.width,
                                                       cfg.height, cfg.codec_id, self._encode(rgb),
                                                       _ns(t_start), _ns(t_ready)))
                        idx += 1
                    await writer.drain()
                self.stats["frames_sent"] += idx
                self.stats["chunks_sent"] += 1
                rollout_frames += idx
            s_per_chunk = math.nan if prev_start is None else t_start - prev_start
            writer.write(wire.encode_stats(chunk, _ns(t_start), _ns(t_start + plan.gen_s * DIT_SHARE),
                                           _ns(t_ready), s_per_chunk, idx,
                                           dropped_chunks=self.stats["chunks_dropped"]))
            await writer.drain()
            prev_start = t_start
            chunk += 1
            rollout_chunk += 1
        if not stop.is_set():
            writer.write(wire.encode_log("stream ended: duration reached"))

    async def _generate_replay(self, writer, inp: HistoryInput, stop: asyncio.Event):
        """Send recorded chunks. `uniform` timing starts each chunk when the previous one has been
        sent and spreads its frames over one chunk period; `recorded` reproduces the capture's
        chunk starts and frame-ready times."""
        cfg = self.cfg
        session, chunks = self.replay
        if not cfg.include_warm:
            chunks = [c for c in chunks if not c.get("warm")]
        if not chunks:
            raise ValueError("the recording has no chunks to replay")
        codec = cfg.codec_id
        base = chunks[0]["t_gen_start_ns"]
        t_stream = time.monotonic()
        # B3b：连上时引擎正在放一轮，先发在途的那一块（不带 FIRST，RESET 也不吃），下一块才是新一轮的
        # 首块。录制的节奏原样发，不加人为的延迟
        first = False
        leftover = True
        rollout_frames = 0
        for c in chunks:
            if stop.is_set():
                return
            rel_start = (c["t_gen_start_ns"] - base) / 1e9 if cfg.replay_timing == "recorded" else None
            t_stream += await self._hold(stop)   # a hold moves the recording's clock with it
            if stop.is_set():
                return
            if rel_start is not None:
                await self._sleep(t_stream + rel_start - time.monotonic(), stop)
            t_start = time.monotonic()
            axes, summary = inp.sample(c["chunk"], ignore_reset=leftover)
            if leftover:
                leftover = False
            # The ACKs keep the test card's rules for rollouts (see _generate): a client's RESET, or
            # rollout_frames frames into a rollout, makes the chunk that starts next the first of a new one,
            # which echoes the anchor's identity poses whatever the CONTROL asked for. A first chunk has the
            # 1+4+4+4 layout, so only its first 13 frames are sent. The frames themselves are the
            # recording's and go on from where it is: a reset does not rewind the pictures. The chunk in
            # flight when the client connects is a leftover of the old rollout (B3b): no FIRST, and the
            # client's RESET stays pending for the chunk that starts next.
            elif summary["reset"]:
                self.stats["resets"] += 1
                first = True
            if cfg.rollout_frames and rollout_frames >= cfg.rollout_frames:
                first = True
            summary["first"] = first
            applied = inp.take_poses()
            if applied is not None:
                if first:
                    applied = (applied[0], [wire.IDENTITY_POSE] * cfg.latents)
                self._posed(summary, applied)
            self._send_ack(writer, summary, t_start, applied)
            payload = [p.read_bytes() for p in c["files"]]
            if first:
                payload = payload[:1 + (cfg.latents - 1) * FRAMES_PER_LATENT]
            if first:
                rollout_frames = 0
            for i, data in enumerate(payload):
                if cfg.replay_timing == "recorded":
                    rel = (c["t_ready_ns"][i] - c["t_gen_start_ns"]) / 1e9
                else:
                    rel = cfg.period * (cfg.first_frame_share
                                        + (1.0 - cfg.first_frame_share) * (i + 1) / len(payload))
                await self._sleep(t_start + rel - time.monotonic(), stop)
                if stop.is_set():
                    return
                writer.write(wire.encode_frame(c["chunk"], i, cfg.frames_per_chunk, cfg.width, cfg.height,
                                               codec, data, _ns(t_start), _ns(time.monotonic())))
            await writer.drain()
            dit = (c["t_dit_end_ns"] - c["t_gen_start_ns"]) / 1e9 if c.get("t_dit_end_ns") else 0.0
            dec = (c["t_decode_end_ns"] - c["t_gen_start_ns"]) / 1e9 if c.get("t_decode_end_ns") else cfg.period
            gap = c.get("s_per_chunk")          # None for a recording's first chunk
            writer.write(wire.encode_stats(c["chunk"], _ns(t_start), _ns(t_start + dit), _ns(t_start + dec),
                                           math.nan if gap is None else gap, len(payload),
                                           dropped_chunks=c.get("dropped_chunks", 0),
                                           vram_used_mb=c.get("vram_used_mb", 0),
                                           vram_total_mb=c.get("vram_total_mb", 0)))
            await writer.drain()
            self.stats["frames_sent"] += len(payload)
            self.stats["chunks_sent"] += 1
            rollout_frames += len(payload)
            first = False

    def _posed(self, summary: dict, applied) -> list:
        """A chunk made from a client's poses, `applied` being (t_client, poses): the six axes of its ACK
        come from the poses, not from the keys, as the engine's pipeline reports them."""
        axes = [wire.pose_axes(p) for p in applied[1]]
        summary["axes"] = {a: sum(x[a] for x in axes) / len(axes) for a in wire.AXES}
        self.stats["pose_chunks"] += 1
        return axes

    def _send_ack(self, writer, summary: dict, t_sample: float, applied=None):
        """`applied` is (t_client, poses) when the chunk was generated with the poses of a client's
        CONTROL: the ACK echoes them."""
        on = summary["onset"]
        flags = (wire.ACK_RESET if summary["reset"] else 0) | (wire.ACK_FIRST if summary["first"] else 0)
        echo = {} if applied is None else dict(applied_t_client=applied[0], poses=applied[1])
        writer.write(wire.encode_ack(summary["chunk"], on["seq"] if on else None, flags, _ns(t_sample),
                                     summary["slot_ms"], [summary["axes"][a] for a in wire.AXES],
                                     onset_slot=on["slot"] if on else None,
                                     onset_idx=on["idx"] if on else None, **echo))
        self.acks.append(dict(summary, applied=applied))

    @staticmethod
    async def _sleep(seconds: float, stop: asyncio.Event):
        if seconds <= 0:
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mock_bridge", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--host", default=Config.host)
    p.add_argument("--port", type=int, default=Config.port)
    p.add_argument("--width", type=int, default=Config.width)
    p.add_argument("--height", type=int, default=Config.height)
    p.add_argument("--fps", type=float, default=Config.fps)
    p.add_argument("--frames-per-chunk", type=int, default=Config.frames_per_chunk)
    p.add_argument("--gen-ms", type=float, default=None,
                   help="generation time per chunk (default: exactly real time)")
    p.add_argument("--first-frame-share", type=float, default=Config.first_frame_share)
    p.add_argument("--latency-ms", type=float, default=Config.latency_ms)
    p.add_argument("--jitter-ms", type=float, default=Config.jitter_ms)
    p.add_argument("--drop-every", type=int, default=Config.drop_every)
    p.add_argument("--stall-every", type=int, default=Config.stall_every)
    p.add_argument("--stall-ms", type=float, default=Config.stall_ms)
    p.add_argument("--codec", choices=("raw", "jpeg"), default=Config.codec)
    p.add_argument("--jpeg-quality", type=int, default=Config.jpeg_quality,
                   help="test card only: a recording is sent as it was captured")
    p.add_argument("--jpeg-subsampling", choices=tuple(SUBSAMPLING), default=Config.jpeg_subsampling)
    p.add_argument("--speed", type=float, default=Config.speed)
    p.add_argument("--duration-s", type=float, default=Config.duration_s)
    p.add_argument("--replay", default=None, help="replay a recording directory instead of the test card")
    p.add_argument("--replay-timing", choices=("uniform", "recorded"), default=Config.replay_timing)
    p.add_argument("--include-warm", action="store_true", default=Config.include_warm)
    p.add_argument("--scene", default=Config.scene)
    p.add_argument("--prompt", default=Config.prompt)
    p.add_argument("--rollout-frames", type=int, default=Config.rollout_frames,
                   help="end a rollout after this many frames and start a new one, as the engine does "
                        "with its --frame_num (361 is about 22 s)")
    p.add_argument("--rollout-start-ms", type=float, default=Config.rollout_start_ms,
                   help="a rollout's first chunk starts this many ms later than the cadence, as the "
                        "engine's does (B3b: 0.37-0.8 s measured). 0: never")
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--no-throttle", action="store_true",
                   help="the old behaviour: never hold a chunk, whatever the client's CONTROL says")
    p.add_argument("--throttle-margin", type=int, default=Config.throttle_margin,
                   help="hold the next chunk while the client's buffer is deeper than its target plus this many frames")
    p.add_argument("-v", "--verbose", action="store_true", help="log a status line every second")
    return p


async def run(cfg: Config, verbose: bool = False) -> None:
    server = MockServer(cfg)
    port = await server.start(cfg.host, cfg.port)
    log.warning("mock bridge listening on %s:%d  (%s)", cfg.host, port, server.describe)
    log.warning("renderer: connect a TCP socket, the first message is HELLO; Ctrl-C to stop")
    try:
        await server.serve_forever(verbose)
    finally:
        await server.stop()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    verbose = args.verbose
    del args.verbose
    throttle = not args.no_throttle      # B1: on by default; the flag names the off case
    del args.no_throttle
    args.throttle = throttle
    try:
        cfg = Config(**vars(args))
        if cfg.codec == "jpeg" and not cfg.replay:
            import PIL  # noqa: F401  (fail before listening, not at the first frame)
        asyncio.run(run(cfg, verbose))
    except KeyboardInterrupt:
        pass
    except (ValueError, ImportError, OSError) as e:
        print(f"mock_bridge: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
