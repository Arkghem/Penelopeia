#!/usr/bin/env python3
"""B5（按键到像素）的数。读 run_b5.sh 留下的几遍（runs/a、runs/b，名字是单层的目录也行）：每遍的 client/ 里是渲染器的
client_controls.csv（发出去的每一条 CONTROL）、client_acks.csv（收到的每一条 ACK）、client_frames.csv、
client_session.csv 和 renderer.log，bridge/ 里是桥接的 bridge.log、bridge_chunks.jsonl、summary.json。

规则同 Metrics::keyLatency（data/metrics/SCHEMA.md 第 6 节，mock/test_key_latency.py 的 back_trace 是同一份）：
事件是输入从无到有的那条 CONTROL（按着键或者鼠标动了，前面 0.25 秒没有输入）；第一个反映它的 chunk 是第一条带回显
（applied_t_client 不早于它）的 ACK
指向的 chunk；那一帧是 client_frames.csv 里按时间第一条跟得上它的行。每个事件一行写 events.csv（含七段），
summary.md 里是两个延迟的分位数、七段各自的中位数和判据 1 到 5 的核对。只用标准库。

    python3 data/metrics/2026-12-16_B5_keys/analyze.py [数据目录]
"""
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
QUIET_NS = 250_000_000
EVENT_COLUMNS = ("run", "seq", "t_client_ns", "t_client_s", "keys", "mouse_dx", "mouse_dy",
                 "window_turn_deg", "window_move_u",
                 "ack_chunk", "ack_onset_seq", "onset_is_event", "onset_slot", "onset_idx", "t_sample_srv_ns",
                 "frame_id", "frame_chunk", "frame_idx", "frames_after_onset", "neural_ms",
                 "wait_sample_ms", "sample_to_gen_ms", "gen_ms", "encode_ms", "net_ms", "buffer_ms", "display_ms",
                 "sum_ms", "diff_ms", "warp_ms")


def rows(*parts):
    path = os.path.join(*parts)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def percentile(values, p):
    """最近秩法，同 Metrics.cpp 的 percentileCopy。"""
    ordered = sorted(values)
    rank = math.ceil(p / 100.0 * len(ordered))
    return ordered[min(rank, len(ordered)) - 1]


def load(run_dir):
    """一遍的几份 CSV。start_ns 是预热的起点：会话里的 presented_frames 是预热以后的拍数，从逐帧的末尾数回去。"""
    client = os.path.join(run_dir, "client")
    out = dict(name=os.path.basename(os.path.normpath(run_dir)), controls=rows(client, "client_controls.csv"),
               acks=rows(client, "client_acks.csv"), frames=rows(client, "client_frames.csv"),
               session=(rows(client, "client_session.csv") or [{}])[0])
    n = len(out["frames"])
    start = n - int(out["session"].get("presented_frames") or n)
    out["start_ns"] = int(out["frames"][start]["t_submit_ns"]) if 0 < start <= n else None
    return out


def back_trace(run):
    """每个事件一行（EVENT_COLUMNS 的字段，没有的量是空串）。"""
    controls, acks, frames, start_ns = run["controls"], run["acks"], run["frames"], run["start_ns"]
    out = []
    last_input = None
    t_first = int(frames[0]["t_submit_ns"]) if frames else 0     # 第一个上屏的拍
    for c in controls:
        t = int(c["t_client_ns"])
        if not (int(c["held_keys"]) != 0 or float(c["mouse_dx"]) != 0.0 or float(c["mouse_dy"]) != 0.0):
            continue
        quiet = last_input is None or t - last_input >= QUIET_NS
        last_input = t
        if not quiet or start_ns is None or t < start_ns:
            continue
        e = dict.fromkeys(EVENT_COLUMNS, "")
        e.update(run=run["name"], seq=c["seq"], t_client_ns=c["t_client_ns"], t_client_s=f"{(t - t_first) / 1e9:.3f}",
                 keys=c["keys"], mouse_dx=c["mouse_dx"],
                 mouse_dy=c["mouse_dy"], window_turn_deg=c["window_turn_deg"], window_move_u=c["window_move_u"])
        seq = int(c["seq"])
        ack = next((a for a in acks if (int(a["applied_t_client_ns"]) >= t if a["applied_t_client_ns"]
                                        else (a["onset_seq"] != "" and int(a["onset_seq"]) >= seq))), None)
        if ack is not None:
            chunk, onset = int(ack["chunk"]), int(ack["onset_idx"]) if ack["onset_idx"] else 0
            gen_after = int(ack["t_sample_srv_ns"]) - QUIET_NS
            frame = None
            for f in frames:
                t_submit = int(f["t_submit_ns"])
                if t_submit < t or int(f["t_gen_start_srv_ns"] or 0) <= gen_after:
                    continue
                if t_submit - t > 10_000_000_000 or int(f["chunk"]) < chunk:
                    break
                if int(f["chunk"]) == chunk and int(f["idx"]) < onset:
                    continue
                frame = f
                break
            e.update(ack_chunk=ack["chunk"], ack_onset_seq=ack["onset_seq"],
                     onset_is_event=str(int(ack["onset_seq"] == c["seq"])), onset_slot=ack["onset_slot"],
                     onset_idx=ack["onset_idx"], t_sample_srv_ns=ack["t_sample_srv_ns"])
            if frame is not None:
                # 七段：等采样、采样到生成的起点、生成、编码、网络、缓冲、显示。前两段要把云端的钟换到 Mac 的钟
                offset = int(frame["clock_offset_ns"] or 0)
                t_sample = int(ack["t_sample_srv_ns"])
                t_gen, t_ready = int(frame["t_gen_start_srv_ns"]), int(frame["t_ready_srv_ns"])
                t_send, t_recv = int(frame["t_send_srv_ns"]), int(frame["t_recv_ns"])
                t_dequeue, t_submit = int(frame["t_dequeue_ns"]), int(frame["t_submit_ns"])
                parts = ((t_sample - offset) - t, t_gen - t_sample, t_ready - t_gen, t_send - t_ready,
                         t_recv - (t_send - offset), t_dequeue - t_recv, t_submit - t_dequeue)
                e.update(frame_id=frame["frame_id"], frame_chunk=frame["chunk"], frame_idx=frame["idx"],
                         frames_after_onset=str(int(frame["frame_id"]) - (chunk * 16 + onset)),
                         neural_ms=f"{(t_submit - t) / 1e6:.3f}",
                         **{k: f"{v / 1e6:.3f}" for k, v in zip(("wait_sample_ms", "sample_to_gen_ms", "gen_ms",
                                                                "encode_ms", "net_ms", "buffer_ms", "display_ms"), parts)},
                         sum_ms=f"{sum(parts) / 1e6:.3f}", diff_ms=f"{(sum(parts) - (t_submit - t)) / 1e6:.6f}")
        if float(c["mouse_dx"]) != 0.0 or float(c["mouse_dy"]) != 0.0:
            for f in frames:
                t_submit = int(f["t_submit_ns"])
                if t_submit < t:
                    continue
                if t_submit - t > QUIET_NS:
                    break
                if f["warped"] == "1":
                    e["warp_ms"] = f"{(t_submit - t) / 1e6:.3f}"
                    break
        out.append(e)
    return out


def stats(values):
    if not values:
        return "没有"
    return f"p50 {percentile(values, 50):.1f}、p95 {percentile(values, 95):.1f}、最小 {min(values):.1f}、最大 {max(values):.1f}"


def section(run, events):
    s = run["session"]
    out = [f"## {run['name']}", ""]
    if s:
        out.append(f"- 渲染器的会话：{s.get('duration_s')} 秒、{s.get('fps_mean')} 帧/秒，欠载 {s.get('underruns')}，"
                   f"客户端跳过 {s.get('dropped_frames_client')} 帧；会话里的四列：到神经帧 p50 {s.get('key_to_neural_ms_p50')}"
                   f"、p95 {s.get('key_to_neural_ms_p95')}，到重投影帧 p50 {s.get('key_to_warp_ms_p50')}、p95 {s.get('key_to_warp_ms_p95')}。")
    taps = [e for e in events if int(e["keys"]) != 0]
    turns = [e for e in events if float(e["mouse_dx"]) != 0.0 or float(e["mouse_dy"]) != 0.0]
    out.append(f"- 事件 {len(events)} 个：按键（线上的 keys 不是 0）{len(taps)} 个，鼠标动了的 {len(turns)} 个。")
    neural = [float(e["neural_ms"]) for e in events if e["neural_ms"]]
    warp = [float(e["warp_ms"]) for e in events if e["warp_ms"]]
    out.append(f"- 按键到神经帧上屏（{len(neural)} 个量到）：{stats(neural)} 毫秒。")
    out.append(f"- 按键到重投影帧上屏（{len(warp)} 个量到）：{stats(warp)} 毫秒。")
    # 七段
    for key, title in (("wait_sample_ms", "等采样"), ("sample_to_gen_ms", "采样到生成的起点"), ("gen_ms", "生成"),
                       ("encode_ms", "编码"), ("net_ms", "网络"), ("buffer_ms", "缓冲"), ("display_ms", "显示")):
        values = [float(e[key]) for e in events if e[key]]
        if values:
            out.append(f"- {title}：{stats(values)} 毫秒。")
    after = [int(e["frames_after_onset"]) for e in events if e["frames_after_onset"] != ""]
    if after:
        out.append(f"- 上屏的那一帧离 chunk 的第 0 帧：{min(after)} 到 {max(after)} 帧（onset_idx 加上中间被越过的）。")
    fps = float(s.get("fps_mean") or 0)
    keeping_up = fps >= 55.0
    # 判据
    if neural and s.get("key_to_neural_ms_p50"):
        d1 = max(abs(percentile(neural, p) - float(s[f"key_to_neural_ms_{q}"])) for p, q in ((50, "p50"), (95, "p95")))
        d2 = max(abs(percentile(warp, p) - float(s[f"key_to_warp_ms_{q}"])) for p, q in ((50, "p50"), (95, "p95"))) if warp else 0.0
        out.append(f"- 判据 1（对拍）：重算的和会话里的差，到神经帧 {d1:.4f} 毫秒，到重投影帧 {d2:.4f} 毫秒（不到 0.01 毫秒是过）。")
    if taps:
        same = sum(1 for e in taps if e["onset_is_event"] == "1")
        other = [(e["seq"], e["ack_onset_seq"]) for e in taps if e["onset_is_event"] != "1"]
        out.append(f"- 判据 2（序号）：{same} / {len(taps)} = {100.0 * same / len(taps):.0f}% 的按键事件，采到它的 chunk 的 ACK "
                   f"里 onset_seq 就是它那条 CONTROL 的序号（不低于 90% 是过）"
                   + (f"；对不上的（事件的 seq、ACK 的 onset_seq）：{other[:8]}" if other else "") + "。")
    diffs = [abs(float(e["diff_ms"])) for e in events if e["diff_ms"]]
    if diffs:
        out.append(f"- 判据 3（拆账）：七段加起来和按键到神经帧差的最大绝对值 {max(diffs):.6f} 毫秒（是 0 是过）。")
    if warp:
        p95 = percentile(warp, 95)
        out.append(f"- 判据 4（到重投影帧）：p95 {p95:.2f} 毫秒，"
                   + ("过（不超过 33 毫秒）。" if keeping_up and p95 <= 33.0 else
                      "不过（超过 33 毫秒）。" if keeping_up else "机器不空（fps_mean 不到 55），不判定，等空了重量。"))
    echoed = [a for a in run["acks"] if a["applied_t_client_ns"]]
    if echoed:
        sent = {c["t_client_ns"] for c in run["controls"]}
        ok = sum(1 for a in echoed if a["applied_t_client_ns"] in sent)
        out.append(f"- 判据 5（回显）：{ok} / {len(echoed)} 条带回显的 ACK 说的都是渲染器发过的 CONTROL（都是是过）。")
    out.append("")
    return out


def find_runs(root):
    """root/runs/<名字>/client 各是一遍。"""
    base = os.path.join(root, "runs")
    if not os.path.isdir(base):
        return []
    return sorted(n for n in os.listdir(base) if os.path.isdir(os.path.join(base, n, "client")))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    runs = find_runs(root)
    lines = ["# B5（按键到像素）的数，由 analyze.py 生成", ""]
    every = []
    for name in runs:
        run = load(os.path.join(root, "runs", name))
        events = back_trace(run)
        every += events
        lines += section(run, events)
    if len(runs) > 1:
        neural = [float(e["neural_ms"]) for e in every if e["neural_ms"]]
        warp = [float(e["warp_ms"]) for e in every if e["warp_ms"]]
        lines += [f"## {len(runs)} 遍合起来", "", f"- 按键到神经帧上屏（{len(neural)} 个）：{stats(neural)} 毫秒。",
                  f"- 按键到重投影帧上屏（{len(warp)} 个）：{stats(warp)} 毫秒。", ""]
    with open(os.path.join(root, "events.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS)
        w.writeheader()
        for e in every:
            w.writerow(e)
    with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
