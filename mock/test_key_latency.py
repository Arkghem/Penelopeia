"""Key to pixel (B5) end to end: the renderer logs every CONTROL it sends and every ACK it receives
(client_controls.csv, client_acks.csv) and back-traces two latencies from them.

  files    the two CSVs have the columns of data/metrics/SCHEMA.md; every ACK that echoes a t_client names a
           CONTROL the renderer sent
  events   the events recomputed from the CSVs with the schema's rule (input goes from none to some after
           at least 0.25 s without input): as many as the script makes after the warm-up, a W tap and an 8 degree
           turn every 2.5 s, half a beat apart
  latency  key_to_neural_ms_p50/p95 and key_to_warp_ms_p50/p95 recomputed from the CSVs equal the session's
           four columns; key to warp is under one display frame when the render loop keeps up; key to neural
           is between half the buffer target and that plus two chunks (the mock samples once a second)
  seq      the chunk that first took a W tap reports that tap's CONTROL: the onset_seq of its ACK is the seq
           of the CONTROL the renderer was sending when it read the key
  args     --script-look-every with a value that is not a number is refused

A GPU is needed, as for the other renderer tests; without the binary the tests are skipped. Standard
library only. The two renderer runs are fourteen seconds and two.

    python3 -m unittest mock/test_key_latency.py -v
"""
from __future__ import annotations

import asyncio
import csv
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent / "protocol", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mock_bridge as mock  # noqa: E402

RENDERER = _HERE.parent / "renderer" / "build" / "penelopeia_renderer"
SMALL = (416, 232)                     # the mock's frames: small, so the render loop keeps up on a busy machine
KEEPING_UP = 55.0                     # fps_mean below this: the machine is busy and the render loop is late
KEY_W = 1 << 0

QUIET_NS = 250_000_000                # the schema's rule: no input for this long before an edge counts
CONTROL_COLUMNS = ("seq", "t_client_ns", "keys", "dx", "dy", "buffer_depth", "buffer_target", "flags", "n_poses",
                   "applied_start_ns", "window_turn_deg", "window_move_u", "held_keys", "mouse_dx", "mouse_dy",
                   "stick_roll", "stick_pitch", "stick_yaw", "stick_throttle")
ACK_COLUMNS = ("chunk", "rollout", "onset_seq", "onset_slot", "onset_idx", "flags", "t_sample_srv_ns", "slot_ms",
               "forward", "strafe", "vertical", "pitch", "yaw", "roll", "time_scale", "applied_t_client_ns",
               "t_recv_ns")


def percentile(values: list[float], p: float) -> float:
    """Nearest rank, as Metrics.cpp's percentileCopy."""
    ordered = sorted(values)
    rank = math.ceil(p / 100.0 * len(ordered))
    return ordered[min(rank, len(ordered)) - 1]


def back_trace(controls: list[dict[str, str]], acks: list[dict[str, str]], frames: list[dict[str, str]],
               measured_start_ns: int) -> list[dict]:
    """The schema's rule (SCHEMA.md section 6), as Metrics::keyLatency does it. Returns one dict an event:
    the CONTROL's index, seq, t_client, keys, whether its window turns, the ACK's index, the frame's index,
    and the two latencies in milliseconds (None when not found)."""
    out = []
    last_input = None
    for i, c in enumerate(controls):
        t = int(c["t_client_ns"])
        if not (int(c["held_keys"]) != 0 or float(c["mouse_dx"]) != 0.0 or float(c["mouse_dy"]) != 0.0):
            continue
        quiet = last_input is None or t - last_input >= QUIET_NS
        last_input = t
        if not quiet or t < measured_start_ns:
            continue
        event = dict(control=i, seq=int(c["seq"]), t_ns=t, keys=int(c["keys"]),
                     turns=float(c["mouse_dx"]) != 0.0 or float(c["mouse_dy"]) != 0.0,
                     ack=None, frame=None, neural_ms=None, warp_beat=None, warp_ms=None)
        for j, a in enumerate(acks):
            applied = a["applied_t_client_ns"]
            after = int(applied) >= t if applied else (a["onset_seq"] != "" and int(a["onset_seq"]) >= event["seq"])
            if after:
                event["ack"] = j
                break
        if event["ack"] is not None:
            a = acks[event["ack"]]
            chunk, onset = int(a["chunk"]), int(a["onset_idx"]) if a["onset_idx"] else 0
            gen_after = int(a["t_sample_srv_ns"]) - QUIET_NS
            for k, f in enumerate(frames):
                t_submit = int(f["t_submit_ns"])
                if t_submit < t or int(f["t_gen_start_srv_ns"] or 0) <= gen_after:
                    continue        # beats before the key, frames made before the sample
                if t_submit - t > 10_000_000_000:
                    break
                if int(f["chunk"]) < chunk:
                    break           # a new rollout started: that chunk's frames never came up
                if int(f["chunk"]) == chunk and int(f["idx"]) < onset:
                    continue
                event["frame"] = k
                event["neural_ms"] = (t_submit - t) / 1e6
                break
        if event["turns"]:
            for k, f in enumerate(frames):
                t_submit = int(f["t_submit_ns"])
                if t_submit < t:
                    continue
                if t_submit - t > QUIET_NS:
                    break
                if f["warped"] == "1":
                    event["warp_beat"] = k
                    event["warp_ms"] = (t_submit - t) / 1e6
                    break
        out.append(event)
    return out


class KeyLatencyTests(unittest.IsolatedAsyncioTestCase):
    async def run_renderer(self, config: mock.Config, *args, cap: float = 60.0):
        if not RENDERER.exists():
            if os.environ.get("PENELOPEIA_REQUIRE_BINARY"):
                self.fail(f"{RENDERER} 不存在：渲染器没有构建")
            self.skipTest("渲染器没有构建：先按 AGENTS.md 里的命令构建它")
        server = mock.MockServer(config)
        port = await server.start(port=0)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                proc = await asyncio.create_subprocess_exec(
                    str(RENDERER), "--port", str(port), "--headless", "--window", f"{config.width}x{config.height}",
                    "--buffer-ms", "750", "--metrics-dir", tmp, *args,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                try:
                    out, err = await asyncio.wait_for(proc.communicate(), cap)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.communicate()
                    self.fail(f"渲染器 {cap} 秒还没有退出")
                files = {}
                for name in ("client_controls.csv", "client_acks.csv", "client_frames.csv", "client_session.csv"):
                    if (Path(tmp) / name).exists():      # refused arguments: nothing is written
                        with open(Path(tmp) / name, newline="") as f:
                            reader = csv.DictReader(f)
                            files[name] = (reader.fieldnames, list(reader))
        finally:
            await server.stop()
        return proc.returncode, (out + err).decode(), files

    async def _play(self):
        return await self.run_renderer(mock.Config(width=SMALL[0], height=SMALL[1]), "--poses", "--script-keys",
                                       "--script-look", "8", "--script-look-every", "2.5", "--script-look-delay", "1.3",
                                       "--duration-s", "14")

    async def test_back_trace_matches_the_session(self):
        code, out, files = await self._play()
        self.assertEqual(code, 0, out)
        for name, columns in (("client_controls.csv", CONTROL_COLUMNS), ("client_acks.csv", ACK_COLUMNS)):
            self.assertIn(name, files, out[-2000:])
            self.assertEqual(files[name][0], list(columns))
        controls, acks = files["client_controls.csv"][1], files["client_acks.csv"][1]
        frames, session = files["client_frames.csv"][1], files["client_session.csv"][1][0]
        self.assertGreater(len(controls), 200, "每个显示帧一条 CONTROL")
        self.assertGreater(len(acks), 5, "每个 chunk 一条 ACK")

        # 判据 5：带回显的 ACK 说的是渲染器发过的某一条 CONTROL
        sent = {c["t_client_ns"] for c in controls}
        echoed = [a["applied_t_client_ns"] for a in acks if a["applied_t_client_ns"]]
        self.assertGreater(len(echoed), 5, "开着 --poses，ACK 该带回显")
        self.assertTrue(set(echoed) <= sent, f"回显的 t_client 有 {len(set(echoed) - sent)} 个不是渲染器发过的")
        # 步行时 CONTROL 里的按键就是玩家按的，杆的四列留空；窗口里转过的 CONTROL 都是 --script-look 的那几拍
        for c in controls:
            self.assertEqual(c["keys"], c["held_keys"])
            self.assertEqual(c["stick_roll"], "")
        # 每条 CONTROL 的序号一条比一条多 1
        self.assertEqual([int(c["seq"]) for c in controls], list(range(1, len(controls) + 1)))

        # 预热的起点：渲染器从主循环起点 2 秒以后开始量（Metrics 的 warmupNs）。主循环的起点用第一条 CONTROL 的
        # t_client 估（一拍以内）；B3b 的起步晚于预热的时候（第一帧 3 秒上下才上屏），逐帧的 CSV 从第一帧才有行，
        # 会话的 presented_frames 比行数多，从末尾数回去的办法不成立了
        warmup_end_ns = int(controls[0]["t_client_ns"]) + 2_000_000_000
        later = [f for f in frames if int(f["t_submit_ns"]) >= warmup_end_ns]
        measured_start_ns = int(later[0]["t_submit_ns"]) if later else int(frames[0]["t_submit_ns"])
        events = back_trace(controls, acks, frames, measured_start_ns)

        taps = [e for e in events if e["keys"] & KEY_W]           # 按键：线上的 keys 里有 W
        turns = [e for e in events if e["turns"]]                   # 转向：这一拍鼠标动了
        # 脚本每 2.5 秒点一下 W、转 8 度，错开半拍；14 秒里预热以后各有四五次
        self.assertTrue(3 <= len(taps) <= 6, f"按 W 的事件 {len(taps)} 个")
        self.assertTrue(3 <= len(turns) <= 6, f"转向的事件 {len(turns)} 个")
        self.assertEqual(len(taps) + len(turns), len(events), "除了脚本的点按和转向没有别的事件")
        for e in taps:
            self.assertFalse(e["turns"], "按 W 的那一拍鼠标没有动")
            self.assertGreater(float(controls[e["control"]]["window_move_u"]), 1e-4, "按 W 的那一拍窗口里平移了")
        for e in turns:
            self.assertEqual(e["keys"], 0, "转向的那一拍没有按键")
            # 转向的那一拍窗口里转了，而且不超过一拍的量（0.75 度）：很短的拍（12 到 15 毫秒）被相机的转速上限
            # （45 度每秒乘这一拍的长短）限住，只转得了零点几度
            self.assertTrue(0.1 <= float(controls[e["control"]]["window_turn_deg"]) <= 0.751,
                            controls[e["control"]]["window_turn_deg"])
        # 点按之间隔着 2.5 秒
        gaps = [b["t_ns"] - a["t_ns"] for a, b in zip(taps, taps[1:])]
        for g in gaps:
            self.assertTrue(2.3 <= g / 1e9 <= 2.8, f"两次点按隔了 {g / 1e9:.2f} 秒")
        # 每次转向转够 8 度：转向那一拍起一秒里玩家相机的偏航一步一步加起来是 8 度（client_frames.csv 的 cam_yaw_deg；
        # 按步加，不卡固定的时刻，渲染循环偶尔卡一下也不碍事）
        for e in turns:
            ts = [int(f["t_submit_ns"]) for f in frames]
            yaw = [float(f["cam_yaw_deg"]) for f in frames]
            total = sum(yaw[k] - yaw[k - 1] for k in range(1, len(ts))
                        if e["t_ns"] <= ts[k] <= e["t_ns"] + 1_000_000_000 and abs(yaw[k] - yaw[k - 1]) < 1.0)
            self.assertTrue(7.9 <= total <= 8.1, f"一次转向转了 {total:.3f} 度")

        # 判据 1：重算的两个延迟和会话里的四列一样
        neural = [e["neural_ms"] for e in events if e["neural_ms"] is not None]
        warp = [e["warp_ms"] for e in events if e["warp_ms"] is not None]
        # 每个事件都等到了它的帧，末了的一两个除外：运行结束以前它的帧还没做出来、上屏
        self.assertTrue(all(e in events[-2:] for e in events if e["neural_ms"] is None),
                        [e["t_ns"] for e in events if e["neural_ms"] is None])
        self.assertGreaterEqual(len(neural), len(events) - 2)
        self.assertEqual(len(warp), len(turns), "每个转向的事件后面都有重投影的拍")
        self.assertGreaterEqual(len(warp), 3)
        self.assertEqual([session[k] for k in ("key_to_neural_ms_p50", "key_to_neural_ms_p95")],
                         [f"{percentile(neural, p):.3f}" for p in (50.0, 95.0)])
        self.assertEqual([session[k] for k in ("key_to_warp_ms_p50", "key_to_warp_ms_p95")],
                         [f"{percentile(warp, p):.3f}" for p in (50.0, 95.0)])
        # 量级：到重投影帧是渲染器这一拍自己的工夫；到神经帧是等采样、出第一帧加缓冲
        keeping_up = float(session["fps_mean"]) >= KEEPING_UP
        self.assertLess(percentile(warp, 95.0), 16.7 if keeping_up else 60.0, warp)
        self.assertGreater(percentile(warp, 50.0), 0.0)
        self.assertTrue(350.0 <= percentile(neural, 50.0) <= 2800.0, neural)
        # 转向的那一拍自己就是第一个重投影的拍：读到按键、相机转过去、画面重投影都在这一拍里（机器空着时）
        if keeping_up:
            for e in turns:
                k = e["warp_beat"]
                self.assertLess(int(frames[k]["t_submit_ns"]) - e["t_ns"], 20_000_000, "第一个重投影的拍不在转向的那一拍")

        # 判据 2：采到这次点按的 chunk 的 ACK 里，onset_seq 就是点按那条 CONTROL 的序号
        same = sum(1 for e in taps if acks[e["ack"]]["onset_seq"] == str(e["seq"]))
        self.assertGreaterEqual(same / len(taps), 0.9, [(e["seq"], acks[e["ack"]]["onset_seq"]) for e in taps])
        # 上屏的那一帧：那个 chunk 里 onset_idx 以后的头一帧，中间没有被越过时正好是它
        for e in events:
            if e["frame"] is None:
                continue
            a, f = acks[e["ack"]], frames[e["frame"]]
            self.assertGreaterEqual((int(f["chunk"]), int(f["idx"])), (int(a["chunk"]), int(a["onset_idx"] or 0)))
            self.assertGreater(int(f["t_gen_start_srv_ns"]), int(a["t_sample_srv_ns"]) - QUIET_NS)

    async def test_no_input_no_events(self):
        """No scripted input: the camera never moves, there are no events and the four columns are blank."""
        code, out, files = await self.run_renderer(mock.Config(width=SMALL[0], height=SMALL[1]), "--poses",
                                                   "--duration-s", "5")
        self.assertEqual(code, 0, out)
        session = files["client_session.csv"][1][0]
        for k in ("key_to_neural_ms_p50", "key_to_neural_ms_p95", "key_to_warp_ms_p50", "key_to_warp_ms_p95"):
            self.assertEqual(session[k], "", f"{k} 该留空")
        controls = files["client_controls.csv"][1]
        self.assertTrue(all(float(c["window_turn_deg"]) == 0.0 and float(c["window_move_u"]) == 0.0
                            for c in controls), "相机没动，窗口都是单位矩阵")
        self.assertTrue(all(c["held_keys"] == "0" and c["mouse_dx"] == "0" and c["mouse_dy"] == "0"
                            for c in controls), "没有输入")
        self.assertEqual({c["n_poses"] for c in controls}, {"4"})

    async def test_turns_stay_eight_degrees_across_a_rollout_restart(self):
        """The engine ends a rollout every 48 frames (3 s) and the renderer resets its camera's heading to 0.
        The periodic scripted look must go on turning 8 degrees each time, not take the reset for a turn backwards
        (on the real model it then turned 80 and 160 degrees: the camera was back at 0, the script read that as
        minus 80 and turned it back)."""
        code, out, files = await self.run_renderer(
            # rollout_start_ms 0：这里测的是转向跨重开，不是每轮首块的迟到（48 帧一轮太密，0.5 秒的迟到会把流拖垮）
            mock.Config(width=SMALL[0], height=SMALL[1], rollout_frames=48, rollout_start_ms=0),
            "--poses", "--script-look", "8",
            "--script-look-every", "2.5", "--script-look-delay", "0.4", "--duration-s", "12")
        self.assertEqual(code, 0, out)
        frames = files["client_frames.csv"][1]
        yaw = [(int(f["t_submit_ns"]), float(f["cam_yaw_deg"])) for f in frames]
        turns = []          # 每一段转了多少度：相邻两拍的变化不到 1 度的加起来，更大的跳变是重置；
        last = None        # 离上一次转动超过半秒就是新的一段
        total = 0.0
        for k in range(1, len(yaw)):
            t1, y1 = yaw[k]
            step = y1 - yaw[k - 1][1]
            if abs(step) >= 1.0:
                continue
            if step != 0.0 and last is not None and t1 - last > 500_000_000:
                turns.append(total)
                total = 0.0
            total += step
            if step != 0.0:
                last = t1
        if total != 0.0:
            turns.append(total)
        self.assertGreaterEqual(len(turns), 3, f"12 秒里该转三四次，转了 {len(turns)} 段: {turns}")
        # 最后一段可能被运行的结束截断（转了一半运行就退出了），只要不超过 8 度
        for degrees in turns[:-1]:
            self.assertTrue(7.9 <= degrees <= 8.1, f"一次转向转了 {degrees:.3f} 度（重开一轮以后多转了）: {turns}")
        self.assertTrue(0.0 < turns[-1] <= 8.1, f"最后一段转了 {turns[-1]:.3f} 度: {turns}")

    async def test_script_look_every_args(self):
        for bad in ("abc", "-1"):
            with self.subTest(bad=bad):
                code, out, files = await self.run_renderer(
                    mock.Config(), "--poses", "--script-look", "8", "--script-look-every", bad, "--duration-s", "2")
                self.assertNotEqual(code, 0)
                self.assertIn("script-look-every", out)


if __name__ == "__main__":
    unittest.main()
