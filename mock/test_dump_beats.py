"""Per-beat dumping (--dump-beats, G3 step 6) end to end.

renderer/build/penelopeia_renderer runs headless against a MockServer in this process, with --poses and a scripted
turn, and dumps every beat of a range as a PNG plus a beats.csv index. The files have to show:

  files     one PNG per beat of the range, first and last included and none outside; each is a complete 832x464
            RGBA PNG whose zlib stream decompresses to the right number of bytes
  index     beats.csv has one row per file, in order, and each row's t_submit_ns is the t_submit_ns of a
            client_frames.csv row (so a dumped picture can be looked up in the per-beat metrics) with the same
            neural frame on screen and the same reprojection
  picture   the pictures are the pictures: beats before the turn that show the same neural frame are identical,
            a beat that shows a new neural frame differs from the one before, and the last beat (mid-turn,
            reprojected) differs from the first
  guard     a directory that already holds a dump is refused
  default   without --duration-s the run stops by itself once the last beat of the range has been shown

A GPU is needed, as for the other renderer tests; without the binary the tests are skipped. Standard library only.
The three runs take about fifteen seconds.

    python3 -m unittest discover -s mock -v
"""
from __future__ import annotations

import asyncio
import csv
import os
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent / "protocol", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mock_bridge as mock  # noqa: E402

RENDERER = _HERE.parent / "renderer" / "build" / "penelopeia_renderer"
FIRST, LAST = 100, 139
WIDTH, HEIGHT = 832, 464
SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_rows(data: bytes) -> bytes:
    """The filtered rows of an 8-bit RGBA, non-interlaced PNG, after checking its header and decompressing it.

    stb picks each row's filter from the row and the row above it only, so two files with equal filtered rows
    show the same pixels and different filtered rows mean different pixels.
    """
    if data[:8] != SIGNATURE:
        raise AssertionError("不是 PNG")
    idat = bytearray()
    pos, header = 8, None
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
        pos += 12 + length
    else:
        raise AssertionError("PNG 没有收尾的 IEND")
    width, height, depth, colour, _, _, interlace = header
    assert (width, height, depth, colour, interlace) == (WIDTH, HEIGHT, 8, 6, 0), header
    raw = zlib.decompress(bytes(idat))            # 校验和不对话这里会抛
    assert len(raw) == (WIDTH * 4 + 1) * HEIGHT, len(raw)
    return raw


class DumpBeatsTests(unittest.IsolatedAsyncioTestCase):
    async def run_renderer(self, cfg: mock.Config, dump: Path, *extra: str, cap: float = 30.0):
        """Start a mock, run the renderer once. Returns (return code, stdout+stderr, metrics directory as a dict of
        files). The metrics directory is deleted afterwards, so read what you need before returning."""
        if not RENDERER.exists():
            if os.environ.get("PENELOPEIA_REQUIRE_BINARY"):
                self.fail(f"{RENDERER} 不存在：渲染器没有构建")
            self.skipTest("渲染器没有构建：先按 AGENTS.md 里的命令构建它")
        server = mock.MockServer(cfg)
        port = await server.start(port=0)
        with tempfile.TemporaryDirectory() as tmp:
            proc = await asyncio.create_subprocess_exec(
                str(RENDERER), "--port", str(port), "--poses", "--script-look", "20", "--script-look-delay", "2",
                "--headless", "--no-hud", "--window", "832x464", "--buffer-ms", "750", "--metrics-dir", tmp,
                "--dump-beats", f"{FIRST}:{LAST}:{dump}", *extra,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                out, err = await asyncio.wait_for(proc.communicate(), cap + 20)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                self.fail(f"渲染器 {cap} 秒还没有退出")
            finally:
                await server.stop()
            frames = {}
            for name in ("client_frames.csv", "client_session.csv"):    # a refused run writes none
                if (Path(tmp) / name).exists():
                    with open(Path(tmp) / name, newline="") as f:
                        frames[name] = list(csv.DictReader(f))
        return proc.returncode, (out + err).decode(), frames

    def check_files(self, dump: Path) -> list[dict[str, str]]:
        names = sorted(p.name for p in dump.iterdir())
        self.assertEqual(len(names), LAST - FIRST + 2, "没有多出来的文件：每拍一张，外加 beats.csv")
        expected = [f"beat_{beat:06d}.png" for beat in range(FIRST, LAST + 1)]
        self.assertEqual([n for n in names if n.endswith(".png")], expected)
        self.assertEqual(names[-1], "beats.csv")
        raw = {}
        for name in expected:
            data = (dump / name).read_bytes()
            self.assertGreater(len(data), 10_000, f"{name} 太小，不像一张测试卡")
            raw[name] = png_rows(data)
        with open(dump / "beats.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["beat"]) for r in rows], list(range(FIRST, LAST + 1)))
        self.assertEqual([r["file"] for r in rows], expected)
        return rows

    async def test_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "beats"
            code, out, files = await self.run_renderer(mock.Config(), dump, "--duration-s", "8")
            self.assertEqual(code, 0, out)
            self.assertIn("离屏：832 x 464", out)                    # --dump-beats 隐含 --headless
            self.assertIn(f"留图：第 {FIRST} 到 {LAST} 拍，写了 {LAST - FIRST + 1} 张", out)
            self.assertIn("攒着没写的到了上限 0 次", out)             # 没有因为写不过来而拖住主循环
            rows = self.check_files(dump)
            raw = {int(r["beat"]): png_rows((dump / r["file"]).read_bytes()) for r in rows}

        # Beat numbers count from the beat that showed the first neural frame: that beat is 0
        frames = [r for r in files["client_frames.csv"] if r["t_submit_ns"]]
        # (t_dequeue_ns stays on the rows that repeat a frame, so it does not mark the beat that uploaded it)
        first = next(i for i, r in enumerate(frames) if r["frame_id"])
        self.assertEqual(int(frames[first + FIRST]["t_submit_ns"]), int(rows[0]["t_submit_ns"]))

        # The index joins the per-beat metrics on t_submit_ns: same neural frame on screen, same reprojection
        by_time = {r["t_submit_ns"]: r for r in frames}
        row_of = {r["t_submit_ns"]: i for i, r in enumerate(frames)}
        self.assertEqual(len(by_time), len(frames), "client_frames.csv 里每一拍的时刻都不一样")
        times = [int(r["t_submit_ns"]) for r in rows]
        self.assertEqual(times, sorted(times))
        for r in rows:
            self.assertIn(r["t_submit_ns"], by_time, f"第 {r['beat']} 拍在 client_frames.csv 里找不到")
            m = by_time[r["t_submit_ns"]]
            self.assertEqual((r["chunk"], r["idx"]), (m["chunk"], m["idx"]), f"第 {r['beat']} 拍画面上的神经帧")
            i = row_of[r["t_submit_ns"]]
            uploaded = i == first or frames[i - 1]["frame_id"] != m["frame_id"]
            self.assertEqual(r["upload"], "1" if uploaded else "0", f"第 {r['beat']} 拍换没换神经帧")
            self.assertAlmostEqual(float(r["warp_applied_deg"]), float(m["warp_applied_deg"]), places=3)
            self.assertEqual(float(r["warp_applied_deg"]) > 0.0, m["warped"] == "1")
            if m["pose_delta_deg"]:
                self.assertAlmostEqual(float(r["pose_delta_deg"]), float(m["pose_delta_deg"]), places=3)
            else:
                self.assertEqual(r["pose_delta_deg"], "")     # pose unknown: empty in both files

        # The pictures are the pictures. The test card animates; the turn starts about 2 s after the first neural
        # frame, which is inside the dumped range. Before it, a beat that shows the same neural frame as the one
        # before is the same picture; one that shows a new neural frame is a different picture
        same = changed = 0
        for a, b in zip(rows, rows[1:]):
            if float(b["warp_applied_deg"]) > 0.0:
                break                                 # the turn has started
            if b["upload"] == "1":
                self.assertNotEqual(raw[int(a["beat"])], raw[int(b["beat"])], f"第 {b['beat']} 拍换了神经帧，画面要变")
                changed += 1
            else:
                self.assertEqual(raw[int(a["beat"])], raw[int(b["beat"])], f"第 {b['beat']} 拍和前一拍是同一张画面")
                same += 1
        self.assertGreaterEqual(same, 5)
        self.assertGreaterEqual(changed, 2)
        # Mid-turn: the last beat is reprojected, so it differs from the first
        self.assertGreater(float(rows[-1]["warp_applied_deg"]), 0.0)
        self.assertNotEqual(raw[LAST], raw[FIRST])

    async def test_existing_dump_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "beats"
            dump.mkdir()
            (dump / "beat_000000.png").write_bytes(b"old")
            code, out, _ = await self.run_renderer(mock.Config(), dump, "--duration-s", "2", cap=15)
            self.assertNotEqual(code, 0)
            self.assertIn("已经有上一次的留图", out)
            self.assertEqual((dump / "beat_000000.png").read_bytes(), b"old")     # the old file is untouched

    async def test_stops_after_the_last_beat(self):
        """No --duration-s: the run ends once beat LAST has been shown, a little after it, not at the 2 s default."""
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "beats"
            code, out, files = await self.run_renderer(mock.Config(), dump, cap=20)
        self.assertEqual(code, 0, out)
        session = files["client_session.csv"][0]
        frames = files["client_frames.csv"]
        first = next(i for i, r in enumerate(frames) if r["frame_id"])
        last_beat = len(frames) - 1 - first
        self.assertGreaterEqual(last_beat, LAST)            # the last dumped beat was shown
        self.assertLess(last_beat, LAST + 4)                # and it stopped right there
        # The loop ran for the whole range: LAST + 1 beats cannot take less than LAST / 60 s at the 60 Hz pace,
        # whenever the first neural frame arrived. (It does not: the mock sends a chunk's frames in four groups
        # over about a second and the pacer starts at 12 buffered frames, so how long the run lasted also depends
        # on how quickly the renderer finished setting up. 2026-12-14: taking down the startup by 130 ms pushed
        # session["duration_s"] under the 1.0 s this test used to ask for, with nothing wrong with the dump.)
        span_s = (int(frames[-1]["t_submit_ns"]) - int(frames[first]["t_submit_ns"])) / 1e9
        self.assertGreaterEqual(span_s, LAST / 60.0 - 0.02)
        self.assertIn(f"留图：第 {FIRST} 到 {LAST} 拍，写了 {LAST - FIRST + 1} 张", out)


if __name__ == "__main__":
    unittest.main()
