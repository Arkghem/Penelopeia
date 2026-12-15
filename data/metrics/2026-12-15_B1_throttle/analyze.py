#!/usr/bin/env python3
"""B1（桥接 v1 的暂停和按缓冲深度节流）的数。读 run_b1.sh 留下的四组（a_pause、b_pause_v0、c_fast、d_fast_v0）：
每组 client/ 里是渲染器的 client_frames.csv（每一拍一行，带着画面上那一帧的号）和 client_session.csv、
renderer.log；bridge/ 里是桥接的 bridge_chunks.jsonl（每个 chunk 一行）、summary.json、throttle.jsonl（每一段等待
一行）、bridge.log。写 summary.md。只用标准库。

暂停的两组看：画面停了多久（同一帧停留最长的一段），停以前和停以后上屏的帧是不是挨着的，之后一路是不是逐帧连续
（到引擎重开一轮为止）；暂停里到的 chunk 有几个（按 Mac 的钟看 FRAME 到达的时刻；再按时钟偏移换算，看桥接在这段
时间里起了几个 chunk）；会话里的欠载、丢帧。引擎比实时快的两组看：缓冲最深多少、上屏的帧号有没有一步跳过十帧以上
（过载的规则），桥接等了多少回、每个 chunk 多久。"""
import csv
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = (("a_pause", "节流开着、补丁关着（引擎实时，一轮 361 帧）；第 20 到 40 秒暂停"),
          ("b_pause_v0", "对照：--no-throttle、补丁关着；同上"),
          ("c_fast", "节流开着、补丁开着（每 chunk 约 0.6 秒，一轮 4093 帧）；60 秒，不暂停"),
          ("d_fast_v0", "对照：--no-throttle、补丁开着；同上"))
PAUSE = (20.0, 40.0)
SKIP = 3               # 一步越过的帧数超过它算跳帧（渲染循环晚拍自己会越一两帧）
JUMP = 10              # 一步跳过这么多帧以上是过载的规则在跳，不是晚拍


def read(root, *parts):
    with open(os.path.join(root, *parts), encoding="utf-8", errors="replace") as f:
        return f.read()


def rows(root, *parts):
    path = os.path.join(root, *parts)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def session(root):
    r = rows(root, "client", "client_session.csv")
    return r[0] if r else {}


def beats(root):
    """每一拍的行，数都换成 int。"""
    out = []
    for r in rows(root, "client", "client_frames.csv"):
        if not r["t_submit_ns"] or not r["frame_id"]:
            continue
        r = dict(r)
        for k in ("frame_id", "t_submit_ns", "t_recv_ns", "t_gen_start_srv_ns", "t_send_srv_ns", "clock_offset_ns"):
            r[k] = int(r[k]) if r[k] else 0
        r["chunk"], r["idx"] = int(r["chunk"]), int(r["idx"])
        r["depth"] = int(r["buffer_depth_dequeue"]) if r["buffer_depth_dequeue"] else 0
        out.append(r)
    return out


def presented(bs):
    """画面换到新一帧的那些拍。"""
    return [r for i, r in enumerate(bs) if i == 0 or r["frame_id"] != bs[i - 1]["frame_id"]]


def successor(r):
    return (r["chunk"], r["idx"] + 1) if r["idx"] < 15 else (r["chunk"] + 1, 0)


def fmt(t_ns, t0):
    return (t_ns - t0) / 1e9


def pause_section(root):
    bs = beats(root)
    sh = presented(bs)
    if len(sh) < 10:
        return ["- 上屏的帧太少，量不了。"]
    t0 = bs[0]["t_submit_ns"]
    holds = [(b["t_submit_ns"] - a["t_submit_ns"], i) for i, (a, b) in enumerate(zip(sh, sh[1:]))]
    sec, i = max(holds)
    before, after = sh[i], sh[i + 1]
    out = [f"- 画面在同一帧上停了 {sec / 1e9:.2f} 秒（暂停是 {PAUSE[1] - PAUSE[0]:.0f} 秒），停在 {fmt(before['t_submit_ns'], t0):.2f} 秒上屏的 "
           f"{before['chunk']}:{before['idx']} 上；停以前上屏 {len(sh[:i + 1])} 帧。"]
    # 解除以后一路连续到重开一轮（帧号倒退）为止
    checked, broken = 0, 0
    for a, b in zip(sh[i:], sh[i + 1:]):
        if b["frame_id"] < a["frame_id"]:
            break
        checked += 1
        if (b["chunk"], b["idx"]) != successor(a):
            broken += 1
    first_ok = (after["chunk"], after["idx"]) == successor(before)
    holes = [(b["frame_id"] - a["frame_id"]) for a, b in zip(sh[i:], sh[i + 1:]) if b["frame_id"] > a["frame_id"]
             and (b["chunk"], b["idx"]) != successor(a)]
    out.append(f"- 解除以后上屏的第一帧是 {after['chunk']}:{after['idx']}，{'正是' if first_ok else '不是'}停以前那一帧的下一张；"
               f"之后到重开一轮为止看了 {checked} 次换帧，其中不挨着的 {broken} 次"
               + ("（" + "；".join(x for x in (
                   f"帧号差 {max(holes)} 的是解除时跳过的" if max(holes) > 16 else "",
                   "差 4 的是重开一轮的地方：每轮的第一块是 13 帧（1+4+4+4），帧号按每块 16 留着 3 个空号" if min(holes) <= 16 else "")
                   if x) + "）" if broken else "") + "。")
    # 暂停里到的 chunk：FRAME 到达（Mac 的钟）落在停留的那一段里的
    start, end = before["t_submit_ns"], after["t_submit_ns"]
    arrived = sorted({r["chunk"] for r in bs if start + 250_000_000 < r["t_recv_ns"] < end})
    out.append(f"- 暂停里（停下的四分之一秒以后到解除）到客户端的 chunk：{len(arrived)} 个{'（' + '、'.join(map(str, arrived[:6])) + ('…' if len(arrived) > 6 else '') + '）' if arrived else ''}。")
    # 桥接在这段时间里起的 chunk（桥接的钟换到 Mac 的钟：t_srv - offset）
    chunks = [json.loads(l) for l in read(root, "bridge", "bridge_chunks.jsonl").splitlines() if l.strip()] if \
        os.path.exists(os.path.join(root, "bridge", "bridge_chunks.jsonl")) else []
    offset = next((r["clock_offset_ns"] for r in bs if r["clock_offset_ns"]), 0)
    started = [c for c in chunks if offset and start <= c["t_gen_start_ns"] - offset <= end]
    out.append(f"- 同一段时间里桥接起的 chunk（bridge_chunks.jsonl 的 t_gen_start，按时钟偏移换算）：{len(started)} 个。")
    events = [json.loads(l) for l in read(root, "bridge", "throttle.jsonl").splitlines() if l.strip()] if \
        os.path.exists(os.path.join(root, "bridge", "throttle.jsonl")) else []
    pauses = [e for e in events if e["reason"] == "pause"]
    if pauses:
        out.append("- 桥接的暂停等待：throttle.jsonl 里有 " + "、".join(f"{e['seconds']:.2f} 秒" for e in pauses) +
                   f"；深度等待 {sum(1 for e in events if e['reason'] == 'depth')} 回。")
    else:
        out.append("- 桥接没有等待的记录（throttle.jsonl 不存在或者没有暂停那一段）。")
    return out


def fast_section(root):
    bs = beats(root)
    sh = presented(bs)
    if len(sh) < 10:
        return ["- 上屏的帧太少，量不了。"]
    t0 = bs[0]["t_submit_ns"]
    later_rows = [r for r in bs if fmt(r["t_submit_ns"], t0) >= 3.0 and r["depth"]]
    later = [(a, b) for a, b in zip(sh, sh[1:]) if fmt(a["t_submit_ns"], t0) >= 3.0 and b["frame_id"] > a["frame_id"]]
    steps = [b["frame_id"] - a["frame_id"] for a, b in later]
    jumps = [s - 1 for s in steps if s >= JUMP]
    late = sum(1 for s in steps if 1 < s <= SKIP)
    out = [f"- 上屏 {len(sh)} 帧；第 3 秒以后每拍取帧时缓冲的深度：最深 {max(r['depth'] for r in later_rows)} 帧，平均 "
           f"{statistics.mean(r['depth'] for r in later_rows):.1f} 帧。"]
    out.append(f"- 第 3 秒以后上屏的帧号：一步跳过 {JUMP} 帧以上的（过载的规则）{len(jumps)} 次，一共越过 {sum(jumps)} 帧；"
               f"一步越过 1 到 {SKIP} 帧的（渲染循环晚拍）{late} 次。")
    events = [json.loads(l) for l in read(root, "bridge", "throttle.jsonl").splitlines() if l.strip()] if \
        os.path.exists(os.path.join(root, "bridge", "throttle.jsonl")) else []
    depth = [e for e in events if e["reason"] == "depth"]
    if events:
        out.append(f"- 桥接的深度等待 {len(depth)} 回，一共 {sum(e['seconds'] for e in depth):.2f} 秒"
                   f"（每回 {min(e['seconds'] for e in depth):.2f} 到 {max(e['seconds'] for e in depth):.2f} 秒）；暂停等待 0 回。")
    else:
        out.append("- 桥接没有等待的记录（--no-throttle）。")
    return out


def generation(root):
    """timing.tsv：每个 chunk 从生成的起点到解码完（不含等待和编码）的中位数，和其中 DiT 的。第一个 chunk 不算。"""
    path = os.path.join(root, "bridge", "timing.tsv")
    if not os.path.exists(path):
        return None, None, 0
    with open(path, newline="") as f:
        r = [x for x in csv.DictReader(f, delimiter="\t") if x["chunk"] != "0"]
    total = [(float(x["decode_end"]) - float(x["gen_start"])) for x in r]
    dit = [(float(x["dit_end"]) - float(x["gen_start"])) for x in r]
    return statistics.median(total), statistics.median(dit), len(r)


def startup_repeats(root):
    """起步那一段欠载重复的拍（重开以前的）有几个、在几秒。"""
    bs = beats(root)
    if len(bs) < 2:
        return 0, (0.0, 0.0)
    t0 = bs[0]["t_submit_ns"]
    rep = [(r["t_submit_ns"] - t0) / 1e9 for r in bs if r["repeated"] == "1"]
    return len(rep), (min(rep), max(rep)) if rep else (0.0, 0.0)


def common(root):
    s = session(root)
    log = read(root, "renderer.log") if os.path.exists(os.path.join(root, "renderer.log")) else ""
    m = re.search(r"渲染：(\d+) 拍，([\d.]+) 秒，平均 ([\d.]+) 帧/秒", log)
    p = re.search(r"播放：上屏 (\d+) 神经帧（([\d.]+) fps），收到 (\d+)，解出 (\d+)，失败 (\d+)；欠载 (\d+)，欠载重复 (\d+)，跳过 (\d+)，缓冲溢出 (\d+)，重开 (\d+)", log)
    out = []
    if m:
        out.append(f"- 渲染循环 {m.group(1)} 拍、{m.group(2)} 秒，平均 {m.group(3)} 帧/秒"
                   + ("（机器不空，渲染循环跟不上，节拍器自己会越帧）" if float(m.group(3)) < 55 else "") + "。")
    if p:
        out.append(f"- 上屏 {p.group(1)} 个神经帧（{p.group(2)} 帧/秒），收到 {p.group(3)}；欠载 {p.group(6)}，欠载重复 {p.group(7)}，"
                   f"跳过 {p.group(8)}，缓冲溢出 {p.group(9)}，重开 {p.group(10)}。")
    events = [json.loads(l) for l in read(root, "bridge", "throttle.jsonl").splitlines() if l.strip()] if \
        os.path.exists(os.path.join(root, "bridge", "throttle.jsonl")) else []
    summ = os.path.join(root, "bridge", "summary.json")
    if os.path.exists(summ):
        j = json.loads(read(summ))
        t = j.get("throttle")
        out.append(f"- 桥接：{j['chunks']} 个 chunk、{j['frames']} 帧，相邻两个 chunk 开始相隔的中位数 {j['s_per_chunk_median']:.3f} 秒，"
                   f"桥接的发送队列丢 {j['dropped_bridge_chunks']} 个 chunk、引擎丢 {j['dropped_engine']} 个；"
                   + ("节流关着（--no-throttle）。" if t is None else
                      f"等待 {t['waits']} 回（暂停 {t['pause_waits']}、深度 {t['depth_waits']}），一共 {t['wait_s']:.2f} 秒"
                      f"（暂停 {t['pause_s']:.2f}、深度 {t['depth_s']:.2f}），客户端报的最深缓冲 {t['max_depth']} 帧；"
                      f"深度等待每回 {min(e['seconds'] for e in events if e['reason'] == 'depth'):.2f} 到 "
                      f"{max(e['seconds'] for e in events if e['reason'] == 'depth'):.2f} 秒。"))
    gen, dit, n = generation(root)
    if gen is not None:
        out.append(f"- 引擎每个 chunk 从生成的起点到解码完（timing.tsv，不含等待和编码）：中位数 {gen:.3f} 秒，其中 DiT {dit:.3f} 秒；"
                   f"{n} 个 chunk（第一个不算）。")
    nrep, (a, b) = startup_repeats(root)
    if nrep:
        out.append(f"- 起步那一段欠载重复的拍 {nrep} 个，在 {a:.2f} 到 {b:.2f} 秒。")
    chunks_path = os.path.join(root, "bridge", "bridge_chunks.jsonl")
    if os.path.exists(chunks_path):
        ts = [json.loads(l)["t_gen_start_ns"] for l in read(chunks_path).splitlines() if l.strip()]
        gaps = [(b - a) / 1e9 for a, b in zip(ts, ts[1:]) if b > a]
        if gaps:
            out.append(f"- 相邻两个 chunk 开始生成相隔 {min(gaps):.3f} 到 {max(gaps):.3f} 秒，中位数 {statistics.median(gaps):.3f} 秒"
                       f"（生成加等待）。")
    return out


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    lines = ["# B1（桥接 v1：暂停和按缓冲深度节流）的数，由 analyze.py 生成", ""]
    for name, title in GROUPS:
        if not os.path.isdir(os.path.join(root, name)):
            continue
        lines += [f"## {name}：{title}", ""]
        s = session(os.path.join(root, name))
        if s:
            lines.append(f"- 渲染器的会话：目标深度 {s.get('buffer_depth_target')} 帧，平均 {s.get('buffer_depth_mean')} 帧；"
                         f"欠载 {s.get('underruns')}，客户端跳过 {s.get('dropped_frames_client')} 帧。")
        lines += common(os.path.join(root, name))
        lines += pause_section(os.path.join(root, name)) if "pause" in name else fast_section(os.path.join(root, name))
        lines.append("")
    with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
