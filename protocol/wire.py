"""Wire codec for the bridge <-> renderer protocol (protocol/PROTOCOL.md, version 1).

Standard library only. The cloud bridge, the mock bridge and the tests all import this one module,
so the byte layout is defined in exactly one place. PROTOCOL.md is the human-readable description;
when the two disagree, this file wins and PROTOCOL.md gets fixed.
"""
from __future__ import annotations

import math
import struct
import time

VERSION = 1
MAX_PAYLOAD = 8 * 1024 * 1024  # one raw 832x464 RGB frame is 1.16 MB

# Message types, carried in the common header.
T_HELLO = 0x01      # server -> client, the first message of a connection
T_FRAME = 0x02      # server -> client, one video frame
T_STATS = 0x03      # server -> client, once per chunk
T_ACK = 0x04        # server -> client, once per chunk: which input the chunk consumed
T_LOG = 0x05        # either way, a human-readable diagnostics line
T_CONTROL = 0x10    # client -> server, keys, mouse, poses, buffer depth
T_PING = 0x20       # either way
T_PONG = 0x21       # either way

CODEC_RAW = 0       # payload = width * height * 3 bytes, RGB, row-major, top row first
CODEC_JPEG = 1      # payload = one complete JFIF image

FRAME_FIRST_OF_CHUNK = 1 << 0

HELLO_INTRINSICS = 1 << 0   # HELLO 的 flags：场景和提示词后面还带着 4 个 float32 的内参

CTRL_RESET = 1 << 0
CTRL_QUIT = 1 << 1
CTRL_POSES = 1 << 2   # CONTROL carries n_poses matrices after the fixed part
CTRL_PAUSE = 1 << 3

ACK_RESET = 1 << 0   # the sample consumed a reset: this chunk starts a new rollout
ACK_FIRST = 1 << 1   # a rollout's first chunk has the 1+4+4+4 frame layout

NONE_U8 = 0xFF
NONE_U16 = 0xFFFF
NONE_U32 = 0xFFFFFFFF

AXES = ("forward", "strafe", "vertical", "pitch", "yaw", "roll")

# A latent at full rate turns 11.25 degrees (ROTATION_DEG_PER_S * SLOT_SECONDS of the engine's
# CameraMotionPlanner) and moves 1: both sides of the bridge turn an applied pose back into axes with this.
DEG_PER_LATENT = 11.25
IDENTITY_POSE = [float(i // 4 == i % 4) for i in range(16)]   # row-major: the anchor latent of a rollout

# Key names are the KeyboardEvent.code names the engine's InputState.KEY_AXES expects.
# Both Shift keys share one bit.
KEY_BITS = {
    "KeyW": 1 << 0, "KeyA": 1 << 1, "KeyS": 1 << 2, "KeyD": 1 << 3,
    "KeyQ": 1 << 4, "KeyE": 1 << 5,
    "ArrowUp": 1 << 6, "ArrowDown": 1 << 7, "ArrowLeft": 1 << 8, "ArrowRight": 1 << 9,
    "ShiftLeft": 1 << 10, "ShiftRight": 1 << 10,
}
SHIFT_BIT = 1 << 10
KEY_NAMES = {bit: name for name, bit in KEY_BITS.items() if bit != SHIFT_BIT}

AXIS_OF_KEY = {
    "KeyW": ("forward", 1.0), "KeyS": ("forward", -1.0),
    "KeyD": ("strafe", 1.0), "KeyA": ("strafe", -1.0),
    "KeyE": ("vertical", 1.0), "KeyQ": ("vertical", -1.0),
    "ArrowUp": ("pitch", 1.0), "ArrowDown": ("pitch", -1.0),
    "ArrowRight": ("yaw", 1.0), "ArrowLeft": ("yaw", -1.0),
}


class ProtocolError(Exception):
    pass


def now_ns() -> int:
    return time.monotonic_ns()


def keys_to_bits(keys) -> int:
    bits = 0
    for k in keys:
        bits |= KEY_BITS.get(k, 0)
    return bits


def bits_to_keys(bits: int) -> set[str]:
    keys = {name for bit, name in KEY_NAMES.items() if bits & bit}
    if bits & SHIFT_BIT:
        # InputState only knows ShiftLeft and ShiftRight (there is no KeyboardEvent.code "Shift"), so
        # the shared bit names both and a consumer takes their maximum.
        keys.update(("ShiftLeft", "ShiftRight"))
    return keys


_LEN = struct.Struct("<I")
_HEAD = struct.Struct("<BBH")
_HELLO = struct.Struct("<HHHfHBBqqHH")   # fps is a float: the stream may play at a fractional rate
_K = struct.Struct("<4f")               # HELLO 末尾的内参：fx, fy, cx, cy，按 width x height 的像素
_FRAME = struct.Struct("<IHHHHBBqqqI")
_STATS = struct.Struct("<IqqqqfIIIII")
_ACK = struct.Struct("<IIBBBBBqf6ff")
_ACK_ECHO = struct.Struct("<qB")   # the echo after the fixed part: applied_t_client, n_poses; then n_poses poses
_CONTROL = struct.Struct("<IqHHffBBH")
_POSE = struct.Struct("<16f")
_PING = struct.Struct("<qI")
_PONG = struct.Struct("<qqI")
_LOG = struct.Struct("<BH")

_HELLO_F = ("protocol_version", "width", "height", "fps", "frames_per_chunk", "codec", "flags",
            "t_send", "unix_ms", "scene_len", "prompt_len")
_FRAME_F = ("chunk", "idx", "stride", "width", "height", "codec", "flags", "t_gen_start", "t_ready",
            "t_send", "payload_len")
_STATS_F = ("chunk", "t_gen_start", "t_dit_end", "t_decode_end", "t_send", "s_per_chunk", "frames",
            "dropped_chunks", "queue_chunks", "vram_used_mb", "vram_total_mb")
_ACK_F = ("chunk", "onset_seq", "flags", "onset_slot", "onset_slot_vis", "onset_idx", "onset_idx_vis",
          "t_sample", "slot_ms", *AXES, "time_scale")
# 第 26 字节原先是 reserved；12 月 15 日（B1）改成 buffer_target，长度和布局不变
_CONTROL_F = ("seq", "t_client", "keys", "buffer_depth", "dx", "dy", "flags", "n_poses", "buffer_target")
_PING_F = ("t_send", "id")
_PONG_F = ("t_echo", "t_recv", "id")


def _msg(mtype: int, body: bytes) -> bytes:
    payload = _HEAD.pack(VERSION, mtype, 0) + body
    return _LEN.pack(len(payload)) + payload


def frame_message(payload: bytes) -> bytes:
    """Prefix an already-encoded payload (as returned by decode()) with its length, ready for the socket."""
    return _LEN.pack(len(payload)) + payload


def encode_hello(width: int, height: int, fps: int, frames_per_chunk: int, codec: int = CODEC_RAW,
                 scene: str = "", prompt: str = "", flags: int = 0, t_send: int | None = None,
                 unix_ms: int | None = None, intrinsics=None) -> bytes:
    """intrinsics: (fx, fy, cx, cy)，按 width x height 的像素。给了就在末尾带上、flags 的第 0 位置 1；
    渲染器的重投影用它。引擎的六个示例场景内参不一样，所以由桥接按场景给，不让客户端猜。"""
    scene_b, prompt_b = scene.encode("utf-8"), prompt.encode("utf-8")
    k_b = b""
    if intrinsics is not None:
        k = [float(v) for v in intrinsics]
        if len(k) != 4 or not all(math.isfinite(v) for v in k) or k[0] <= 0.0 or k[1] <= 0.0:
            raise ValueError(f"intrinsics must be four finite floats with fx, fy > 0, got {intrinsics!r}")
        flags |= HELLO_INTRINSICS
        k_b = _K.pack(*k)
    body = _HELLO.pack(VERSION, width, height, fps, frames_per_chunk, codec, flags,
                       now_ns() if t_send is None else t_send,
                       int(time.time() * 1000) if unix_ms is None else unix_ms,
                       len(scene_b), len(prompt_b)) + scene_b + prompt_b + k_b
    return _msg(T_HELLO, body)


def encode_frame(chunk: int, idx: int, stride: int, width: int, height: int, codec: int, data: bytes,
                 t_gen_start: int, t_ready: int, t_send: int | None = None, flags: int = 0) -> bytes:
    if t_send is None:
        t_send = now_ns()
    if idx == 0:
        flags |= FRAME_FIRST_OF_CHUNK
    body = _FRAME.pack(chunk, idx, stride, width, height, codec, flags, t_gen_start, t_ready, t_send,
                       len(data)) + data
    return _msg(T_FRAME, body)


def encode_stats(chunk: int, t_gen_start: int, t_dit_end: int, t_decode_end: int, s_per_chunk: float,
                 frames: int, dropped_chunks: int = 0, queue_chunks: int = 0, vram_used_mb: int = 0,
                 vram_total_mb: int = 0, t_send: int | None = None) -> bytes:
    return _msg(T_STATS, _STATS.pack(chunk, t_gen_start, t_dit_end, t_decode_end,
                                     now_ns() if t_send is None else t_send, s_per_chunk, frames,
                                     dropped_chunks, queue_chunks, vram_used_mb, vram_total_mb))


def encode_ack(chunk: int, onset_seq: int | None, flags: int, t_sample: int, slot_ms: float,
               axes, onset_slot: int | None = None, onset_idx: int | None = None,
               onset_slot_vis: int | None = None, onset_idx_vis: int | None = None,
               time_scale: float = 1.0, applied_t_client: int | None = None, poses=None) -> bytes:
    """poses: the relative poses this chunk was generated with, when they came from the client's
    CONTROL. applied_t_client is the t_client of that CONTROL: the client's next window of camera
    motion starts where this one ended. Without poses the ACK is the fixed 53 bytes and has no echo,
    which is what the receiver expects when the client only sends keys."""
    body = _ACK.pack(
        chunk,
        NONE_U32 if onset_seq is None else onset_seq, flags,
        NONE_U8 if onset_slot is None else onset_slot,
        NONE_U8 if onset_slot_vis is None else onset_slot_vis,
        NONE_U8 if onset_idx is None else onset_idx,
        NONE_U8 if onset_idx_vis is None else onset_idx_vis,
        t_sample, slot_ms, *[float(a) for a in axes], time_scale)
    flat = []
    n = 0
    for pose in poses or ():
        flat.extend(float(v) for v in _flatten16(pose))
        n += 1
    if n:
        if applied_t_client is None:
            raise ProtocolError("an ACK that echoes poses needs applied_t_client, the t_client of the "
                                "CONTROL the poses came from")
        body += _ACK_ECHO.pack(int(applied_t_client), n) + struct.pack("<%df" % (16 * n), *flat)
    return _msg(T_ACK, body)


def encode_control(seq: int, keys: int = 0, dx: float = 0.0, dy: float = 0.0, flags: int = 0,
                   buffer_depth: int = 0, poses=None, t_client: int | None = None,
                   buffer_target: int = 0) -> bytes:
    """poses: per latent of the next chunk, 16 floats (a 4x4 matrix, row-major) or anything nested
    that flattens to 16 numbers. buffer_depth is what the client's jitter buffer holds now and
    buffer_target what it aims at, both in frames (B1: the bridge throttles on them)."""
    flat = []
    n = 0
    for pose in poses or ():
        flat.extend(float(v) for v in _flatten16(pose))
        n += 1
    if n:
        flags |= CTRL_POSES
    body = _CONTROL.pack(seq, now_ns() if t_client is None else t_client, keys, buffer_depth, dx, dy,
                         flags, n, buffer_target) + struct.pack("<%df" % (16 * n), *flat)
    return _msg(T_CONTROL, body)


def encode_ping(pid: int, t_send: int | None = None) -> bytes:
    return _msg(T_PING, _PING.pack(now_ns() if t_send is None else t_send, pid))


def encode_pong(ping: dict, t_recv: int | None = None) -> bytes:
    return _msg(T_PONG, _PONG.pack(ping["t_send"], now_ns() if t_recv is None else t_recv, ping["id"]))


def encode_log(text: str, level: int = 0) -> bytes:
    raw = text.encode("utf-8")
    return _msg(T_LOG, _LOG.pack(level, len(raw)) + raw)


def _flatten16(pose):
    out = []
    stack = list(pose)
    while stack:
        v = stack.pop(0)
        if hasattr(v, "__len__") or hasattr(v, "__iter__") and not isinstance(v, (int, float)):
            stack = list(v) + stack
        else:
            out.append(float(v))
    if len(out) != 16:
        raise ProtocolError(f"a pose needs 16 numbers, got {len(out)}")
    return out


def pose_axes(pose) -> dict:
    """The six axes of one applied relative pose (16 numbers, row-major), in the engine's units: the
    translation is (strafe, -vertical, forward) with 1 the full speed of a latent, and a full-rate
    latent turns DEG_PER_LATENT. The rotation is read the way the engine builds it,
    Rz(roll) @ Ry(yaw) @ Rx(-pitch). Values stay within -1 .. 1."""
    m = [float(v) for v in _flatten16(pose)]

    def unit(radians: float) -> float:
        return max(-1.0, min(1.0, math.degrees(radians) / DEG_PER_LATENT))

    def clip(v: float) -> float:
        return max(-1.0, min(1.0, v))

    return {"forward": clip(m[11]), "strafe": clip(m[3]), "vertical": clip(-m[7]),
            "pitch": unit(math.atan2(m[9], m[10])),
            "yaw": unit(math.atan2(-m[8], math.hypot(m[0], m[4]))),
            "roll": unit(math.atan2(m[4], m[0]))}


def decode(payload: bytes) -> dict:
    """Decode one length-stripped payload. Unknown message types come back as {'type': t, 'raw': body}
    so the receiver can skip them; bytes after the fields defined here are ignored."""
    if len(payload) < _HEAD.size:
        raise ProtocolError(f"payload shorter than the { _HEAD.size }-byte header")
    version, mtype, _ = _HEAD.unpack_from(payload, 0)
    if version != VERSION:
        raise ProtocolError(f"unsupported protocol version {version} (this build speaks {VERSION})")
    body = memoryview(payload)[_HEAD.size:]
    m = {"type": mtype}
    if mtype == T_HELLO:
        m.update(zip(_HELLO_F, _HELLO.unpack_from(body, 0)))
        o = _HELLO.size
        m["scene"] = bytes(body[o:o + m["scene_len"]]).decode("utf-8")
        o += m["scene_len"]
        m["prompt"] = bytes(body[o:o + m["prompt_len"]]).decode("utf-8")
        o += m["prompt_len"]
        m["intrinsics"] = None
        if m["flags"] & HELLO_INTRINSICS:
            if len(body) - o < _K.size:
                raise ProtocolError("HELLO 的 flags 说带着内参，消息到这里就完了")
            m["intrinsics"] = list(_K.unpack_from(body, o))
    elif mtype == T_FRAME:
        m.update(zip(_FRAME_F, _FRAME.unpack_from(body, 0)))
        o = _FRAME.size
        m["data"] = bytes(body[o:o + m["payload_len"]])
    elif mtype == T_STATS:
        m.update(zip(_STATS_F, _STATS.unpack_from(body, 0)))
    elif mtype == T_ACK:
        m.update(zip(_ACK_F, _ACK.unpack_from(body, 0)))
        m["onset"] = None
        if m["onset_seq"] != NONE_U32:
            m["onset"] = {k[6:]: (None if m[k] == NONE_U8 else m[k])
                          for k in ("onset_slot", "onset_idx", "onset_slot_vis", "onset_idx_vis")}
            m["onset"]["seq"] = m["onset_seq"]
        # Bytes after the fixed part are the echo: this chunk was generated with the poses of a
        # client CONTROL. Decided by length, so an ACK from a server that only knows keys is 53 bytes.
        o = _ACK.size
        m["applied_t_client"], m["n_poses"], m["poses"] = None, 0, []
        if len(body) >= o + _ACK_ECHO.size:
            applied, n = _ACK_ECHO.unpack_from(body, o)
            o += _ACK_ECHO.size
            poses = []
            for _ in range(n):
                poses.append(list(_POSE.unpack_from(body, o)))
                o += _POSE.size
            m["applied_t_client"], m["n_poses"], m["poses"] = applied, n, poses
    elif mtype == T_CONTROL:
        m.update(zip(_CONTROL_F, _CONTROL.unpack_from(body, 0)))
        poses = []
        o = _CONTROL.size
        for _ in range(m["n_poses"]):
            poses.append(list(_POSE.unpack_from(body, o)))
            o += _POSE.size
        m["poses"] = poses
    elif mtype == T_PING:
        m.update(zip(_PING_F, _PING.unpack_from(body, 0)))
    elif mtype == T_PONG:
        m.update(zip(_PONG_F, _PONG.unpack_from(body, 0)))
    elif mtype == T_LOG:
        level, n = _LOG.unpack_from(body, 0)
        m["level"], m["text"] = level, bytes(body[_LOG.size:_LOG.size + n]).decode("utf-8")
    else:
        m["raw"] = bytes(body)
    return m


class MessageReader:
    """Incremental parser for a TCP byte stream: feed() returns every complete message."""

    def __init__(self):
        self._buf = bytearray()

    def feed(self, data) -> list[dict]:
        self._buf += data
        out = []
        while len(self._buf) >= _LEN.size:
            (n,) = _LEN.unpack_from(self._buf, 0)
            if n > MAX_PAYLOAD:
                raise ProtocolError(f"message of {n} bytes exceeds MAX_PAYLOAD {MAX_PAYLOAD}")
            if len(self._buf) < _LEN.size + n:
                break
            out.append(decode(bytes(self._buf[_LEN.size:_LEN.size + n])))
            del self._buf[:_LEN.size + n]
        return out


class OffsetEstimator:
    """Clock offset of the other machine's monotonic clock, from PING/PONG pairs:
    offset = t_recv - (t_send + rtt / 2), keeping the sample with the smallest round trip."""

    def __init__(self):
        self.best_rtt_ns: int | None = None
        self.offset_ns: int = 0
        self.samples = 0

    def add(self, ping: dict, pong: dict, t_now: int | None = None) -> tuple[int, int]:
        """Returns (rtt_ns, offset_ns) for this sample."""
        if pong["id"] != ping["id"] or pong["t_echo"] != ping["t_send"]:
            raise ProtocolError("pong does not match the ping")
        rtt = (now_ns() if t_now is None else t_now) - ping["t_send"]
        offset = int(pong["t_recv"] - (ping["t_send"] + rtt / 2))
        self.samples += 1
        if self.best_rtt_ns is None or rtt < self.best_rtt_ns:
            self.best_rtt_ns, self.offset_ns = rtt, offset
        return rtt, offset
