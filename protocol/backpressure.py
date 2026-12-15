"""桥接的背压（B1）：按客户端 CONTROL 里的暂停旗子、缓冲深度和目标深度，决定下一个 chunk 要不要等。
真桥接（bridge/bridge.py，在引擎的生成线程上阻塞）和假桥接（mock/mock_bridge.py，asyncio）共用这一份规则。
只用标准库。

规则（PROTOCOL.md 的 CONTROL）：
- 每个 chunk 开始以前问一次 hold()：(0.0, "") 就是走，(正数, 原因) 就是睡这么久再问。
- 最近 stale_s 秒没有收到 CONTROL（没有客户端连着，或者客户端停了）：不挡，照 v0 一样往前生成。
- CONTROL 带暂停旗子（bit 3）：一直等到旗子落下，或者 CONTROL 过期。
- 缓冲深度比“目标深度加余量”还深：等到落回来。目标深度是 CONTROL 的 buffer_target（客户端的 --buffer-ms 换成
  的帧数）；是 0（老版本的客户端）时只管暂停、不管深度。余量默认 4 帧：客户端正常的成簇锯齿的峰比目标高 1 到 3 帧，
  引擎实时时这条不触发。
"""
from __future__ import annotations

import os
import sys
import threading
import time

try:
    import wire
except ImportError:  # the two bridges put protocol/ on sys.path themselves; a test may not
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import wire

DEFAULT_MARGIN_FRAMES = 4
DEFAULT_STALE_S = 2.0
POLL_S = 0.01          # 等的时候多久问一次


class Backpressure:
    def __init__(self, margin_frames: int = DEFAULT_MARGIN_FRAMES, stale_s: float = DEFAULT_STALE_S):
        self.margin_frames = max(0, int(margin_frames))
        self.stale_s = float(stale_s)
        self.on_event = None       # callable(dict)：一段等待结束（真桥接把它写进 throttle.jsonl）
        self._lock = threading.Lock()
        self._ctl: dict | None = None
        self._t = 0.0
        self.stats = dict(waits=0, wait_s=0.0, pause_waits=0, pause_s=0.0, depth_waits=0, depth_s=0.0,
                          max_depth=0, controls=0)

    # --- 接收线程上 ---
    def on_control(self, m: dict, now: float) -> None:
        with self._lock:
            self._ctl, self._t = m, now
            self.stats["controls"] += 1
            self.stats["max_depth"] = max(self.stats["max_depth"], int(m.get("buffer_depth") or 0))

    def on_disconnect(self, now: float) -> None:
        with self._lock:
            self._ctl = None

    # --- 生成的那一边 ---
    def hold(self, now: float) -> tuple[float, str]:
        """(要等的秒数, 原因)。没有 CONTROL 或者过期了就不挡。"""
        with self._lock:
            ctl, t = self._ctl, self._t
        if ctl is None or now - t > self.stale_s:
            return 0.0, ""
        if ctl["flags"] & wire.CTRL_PAUSE:
            return POLL_S, "pause"
        depth = int(ctl.get("buffer_depth") or 0)
        target = int(ctl.get("buffer_target") or 0)
        if target > 0 and depth > target + self.margin_frames:
            return POLL_S, "depth"
        return 0.0, ""

    def snapshot(self) -> dict:
        """最近一条 CONTROL 里的深度和目标（记事件用）。"""
        with self._lock:
            ctl = self._ctl
        return dict(depth=int((ctl or {}).get("buffer_depth") or 0), target=int((ctl or {}).get("buffer_target") or 0))

    def note_wait(self, reason: str, seconds: float, now: float) -> None:
        """一段等待结束了。"""
        with self._lock:
            s = self.stats
            s["waits"] += 1
            s["wait_s"] += seconds
            s[reason + "_waits"] += 1
            s[reason + "_s"] += seconds
            ctl = self._ctl or {}
            event = dict(t_ns=wire.now_ns(), reason=reason, seconds=round(seconds, 4),
                         depth=int(ctl.get("buffer_depth") or 0), target=int(ctl.get("buffer_target") or 0))
        if self.on_event is not None:      # outside the lock: it writes a file
            self.on_event(event)

    def block(self, stop: threading.Event | None = None) -> str:
        """阻塞版（真桥接）：在调用它的线程上等到 hold() 说走，或者 stop 被置位。返回原因，"" 是没等。"""
        reason, t0 = "", 0.0
        while stop is None or not stop.is_set():
            wait, why = self.hold(time.monotonic())
            if wait <= 0.0:
                break
            if not reason:
                reason, t0 = why, time.monotonic()
            if stop is not None:
                stop.wait(wait)
            else:
                time.sleep(wait)
        if reason:
            self.note_wait(reason, time.monotonic() - t0, time.monotonic())
        return reason

    def summary(self) -> dict:
        with self._lock:
            return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.stats.items()}


def describe(s: dict) -> str:
    """summary() 的一行字，给日志用。"""
    return (f"waits {s['waits']} (pause {s['pause_waits']}, depth {s['depth_waits']}), "
            f"waited {s['wait_s']:.2f} s (pause {s['pause_s']:.2f}, depth {s['depth_s']:.2f}), "
            f"deepest buffer {s['max_depth']} frames, controls {s['controls']}")
