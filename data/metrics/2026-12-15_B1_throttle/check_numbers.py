#!/usr/bin/env python3
"""核对 2026-12-15_B1_throttle/RESULTS.md 里的数：对着四组（a_pause、b_pause_v0、c_fast、d_fast_v0）的 client_session.csv、
client_frames.csv、renderer.log、bridge/summary.json、bridge/throttle.jsonl、bridge/timing.tsv、bridge/bridge_chunks.jsonl
和 machine_state.txt，数都由同目录的 analyze.py 的函数从原始记录里算出来。最后一行应是 MISSING: 0。

带 --selftest 是自检：把正文里的数改坏、把原始记录里的数改坏，每一样都该报得出来。只用标准库。"""
import csv
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze  # noqa: E402

GROUPS = ("a_pause", "b_pause_v0", "c_fast", "d_fast_v0")
LINE = 12 + 4 + 16          # 目标 12 加余量 4 加一个 chunk 16


def facts(root, name):
    """一组的全部数，从原始记录里算。"""
    d = os.path.join(root, name)
    out = {}
    s = analyze.session(d)
    out["session"] = s
    log = analyze.read(d, "renderer.log") if os.path.exists(os.path.join(d, "renderer.log")) else ""
    for key, pattern in (("loop", r"渲染：(\d+) 拍，([\d.]+) 秒，平均 ([\d.]+) 帧/秒；间隔 p50 ([\d.]+) 毫秒，p95 ([\d.]+)，p99 ([\d.]+)"),
                         ("play", r"播放：上屏 (\d+) 神经帧（([\d.]+) fps），收到 (\d+)，解出 (\d+)，失败 (\d+)；欠载 (\d+)，欠载重复 (\d+)，跳过 (\d+)，缓冲溢出 (\d+)，重开 (\d+)")):
        m = analyze.re.search(pattern, log)
        out[key] = m.groups() if m else None
    summ = os.path.join(d, "bridge", "summary.json")
    out["summary"] = json.loads(analyze.read(summ)) if os.path.exists(summ) else {}
    path = os.path.join(d, "bridge", "throttle.jsonl")
    out["events"] = [json.loads(l) for l in analyze.read(path).splitlines() if l.strip()] if os.path.exists(path) else []
    out["gen"], out["dit"], out["nchunks"] = analyze.generation(d)
    out["repeats"], out["repeat_span"] = analyze.startup_repeats(d)
    bs = analyze.beats(d)
    sh = analyze.presented(bs)
    t0 = bs[0]["t_submit_ns"]
    holds = [(b["t_submit_ns"] - a["t_submit_ns"], i) for i, (a, b) in enumerate(zip(sh, sh[1:]))]
    sec, i = max(holds)
    before, after = sh[i], sh[i + 1]
    out["hold"] = dict(seconds=sec / 1e9, before=before, after=after, t_before=(before["t_submit_ns"] - t0) / 1e9,
                       n_before=len(sh[:i + 1]))
    start, end = before["t_submit_ns"], after["t_submit_ns"]
    out["arrived"] = sorted({r["chunk"] for r in bs if start + 250_000_000 < r["t_recv_ns"] < end})
    offset = next((r["clock_offset_ns"] for r in bs if r["clock_offset_ns"]), 0)
    chunks = [json.loads(l) for l in analyze.read(d, "bridge", "bridge_chunks.jsonl").splitlines() if l.strip()]
    out["started"] = [c for c in chunks if offset and start <= c["t_gen_start_ns"] - offset <= end]
    checked, broken = 0, 0
    for a, b in zip(sh[i:], sh[i + 1:]):
        if b["frame_id"] < a["frame_id"]:
            break
        checked += 1
        broken += (b["chunk"], b["idx"]) != analyze.successor(a)
    out["after_checked"], out["after_broken"] = checked, broken
    later_rows = [r for r in bs if (r["t_submit_ns"] - t0) / 1e9 >= 3.0 and r["depth"]]
    later = [(a, b) for a, b in zip(sh, sh[1:]) if (a["t_submit_ns"] - t0) / 1e9 >= 3.0 and b["frame_id"] > a["frame_id"]]
    out["deepest3"], out["mean3"] = max(r["depth"] for r in later_rows), analyze.statistics.mean(r["depth"] for r in later_rows)
    out["jumps"] = sum(1 for a, b in later if b["frame_id"] - a["frame_id"] >= analyze.JUMP)
    out["late"] = sum(1 for a, b in later if 1 < b["frame_id"] - a["frame_id"] <= analyze.SKIP)
    ts = [c["t_gen_start_ns"] for c in chunks]
    gaps = [(b - a) / 1e9 for a, b in zip(ts, ts[1:]) if b > a]
    out["gaps"] = (min(gaps), max(gaps), analyze.statistics.median(gaps)) if gaps else None
    st = analyze.read(d, "machine_state.txt") if os.path.exists(os.path.join(d, "machine_state.txt")) else ""
    m = analyze.re.search(r"load averages: ([\d.]+ [\d.]+ [\d.]+)", st)
    out["load"] = m.group(1) if m else ""
    return out


def check(root, text):
    missing = []

    def need(what, ok):
        if not ok:
            missing.append(what)

    f = {name: facts(root, name) for name in GROUPS}
    a, b, c, d = (f[name] for name in GROUPS)
    need("build.txt 的提交号在正文", analyze.read(root, "build.txt").split("构建：")[1].split()[0] in text)
    # 四组的会话：表格里的一行逐格对得上
    for name, fct in f.items():
        s = fct["session"]
        cells = [s["duration_s"], s["presented_frames"], s["fps_mean"], s["frame_ms_p50"], s["frame_ms_p95"],
                 s["frame_ms_p99"], s["underruns"], s["repeats"], s["dropped_frames_client"], s["buffer_depth_mean"]]
        need(f"{name} 表格的一行逐格在正文", f"| `{name}` | " + " | ".join(cells) + " |" in text)
        need(f"{name} 目标深度 12", s["buffer_depth_target"] == "12")
        need(f"{name} 渲染循环 60.0 帧/秒", fct["loop"] is not None and float(fct["loop"][2]) >= 59.95)
        need(f"{name} 负载在正文", fct["load"] in text)
    # 暂停的两组
    for name, fct in (("a_pause", a), ("b_pause_v0", b)):
        h = fct["hold"]
        need(f"{name} 停的秒数在正文", f"{h['seconds']:.2f} 秒" in text)
        need(f"{name} 停在哪一帧在正文", f"{h['t_before']:.2f} 秒上屏的 {h['before']['chunk']}:{h['before']['idx']}" in text)
        need(f"{name} 解除后的第一帧在正文", f"{h['after']['chunk']}:{h['after']['idx']}" in text)
        need(f"{name} 停以前上屏的帧数在正文", f"停以前上屏 {h['n_before']} 帧" in text)
        need(f"{name} 暂停里到的 chunk 数在正文", len(fct["arrived"]) == len(a["arrived"]) + (1 if name == "b_pause_v0" else 0)
             and (f"到客户端的 chunk：{len(fct['arrived'])} 个" in text))
    need("a 桥接在暂停里起的 chunk 是 0", len(a["started"]) == 0 and "桥接在暂停里起的 chunk：0 个" in text)
    need("b 桥接在暂停里起的 chunk 是 21", len(b["started"]) == 21 and "桥接在暂停里起了 21 个 chunk" in text)
    need("a 解除后是下一张", (a["hold"]["after"]["chunk"], a["hold"]["after"]["idx"]) == analyze.successor(a["hold"]["before"]))
    need("b 解除时跳过 337 帧", b["hold"]["after"]["frame_id"] - b["hold"]["before"]["frame_id"] == 337 and "跳过 337 帧" in text)
    for name, fct in (("a_pause", a), ("b_pause_v0", b)):
        need(f"{name} 解除后的换帧数在正文", f"看了 {fct['after_checked']} 次换帧，其中不挨着的 {fct['after_broken']} 次" in text)
    need("a 的不挨着只是重开一轮的空号", a["after_broken"] == 2 and b["after_broken"] == 3)
    pa = [e for e in a["events"] if e["reason"] == "pause"]
    da = [e for e in a["events"] if e["reason"] == "depth"]
    dc = [e for e in c["events"] if e["reason"] == "depth"]
    need("a 一段暂停等待 20.26 秒在正文", len(pa) == 1 and f"{pa[0]['seconds']:.2f} 秒" in text)
    need("a 深度等待 20 回共 1.59 秒", len(da) == 20 and f"{sum(e['seconds'] for e in da):.2f} 秒" in text)
    need("c 深度等待 34 回共 1.66 秒", len(dc) == 34 and f"{sum(e['seconds'] for e in dc):.2f} 秒" in text)
    for name, ev in (("a", da), ("c", dc)):
        lo, hi = min(e["seconds"] for e in ev), max(e["seconds"] for e in ev)
        need(f"{name} 每回等待的秒数在正文", f"每回 {lo:.2f} 到 {hi:.2f} 秒" in text)
    need("b、d 没有等待", b["events"] == [] and d["events"] == [])
    t = a["summary"]["throttle"]
    tc_all = c["summary"]["throttle"]
    need("a 的等待对得上 summary.json", (t["waits"], t["pause_waits"], t["depth_waits"]) == (21, 1, 20) and abs(t["pause_s"] - 20.265) < 0.01)
    need("a 最深缓冲 26 在正文", t["max_depth"] == 26 and "最深 26" in text)
    need("a 等待的总秒数在正文", f"{t['wait_s']:.2f}" in text and f"一共 {t['waits']} 回 {t['wait_s']:.2f} 秒" in text)
    need("c 等待的总秒数在正文", f"{tc_all['wait_s']:.2f}" in text)
    tc = c["summary"]["throttle"]
    need("c 最深缓冲 20", tc["max_depth"] == 20 and "客户端报的最深 20" in text)
    # 节流的两组
    for name, fct in (("c_fast", c), ("d_fast_v0", d)):
        need(f"{name} 第 3 秒以后的深度在正文", f"最深 {fct['deepest3']}，平均 {fct['mean3']:.1f}" in text)
        need(f"{name} 没有过载的跳帧", fct["jumps"] == 0 and fct["late"] == 0)
    need("c 的最深不超过线", c["deepest3"] <= LINE and tc["max_depth"] <= LINE)
    need("c 欠载 0、跳过 0", c["session"]["underruns"] == "0" and c["session"]["dropped_frames_client"] == "0")
    # 引擎的时间
    for label, fct in (("a", a), ("b", b), ("c", c), ("d", d)):
        need(f"{label} 生成时间在正文", f"{fct['gen']:.3f}" in text and f"{fct['dit']:.3f}" in text)
    for name, fct in f.items():
        j = fct["summary"]
        need(f"{name} 桥接的 chunk 数和中位数在正文", f"{j['chunks']} 个 chunk" in text and f"{j['s_per_chunk_median']:.3f}" in text)
        g = fct["gaps"]
        need(f"{name} chunk 间隔在正文", g is not None and f"{g[0]:.3f}" in text and f"{g[1]:.3f}" in text and f"{g[2]:.3f}" in text)
        need(f"{name} 没有丢 chunk", j["dropped_bridge_chunks"] == 0 and j["dropped_engine"] == 0)
    for name, fct in (("b", b), ("d", d)):
        need(f"{name} 起步的重复在正文", f"重复 {fct['repeats']} 拍" in text and f"{fct['repeat_span'][0]:.2f} 到 {fct['repeat_span'][1]:.2f} 秒" in text)
    need("a、c 起步没有重复", a["repeats"] == 0 and c["repeats"] == 0)
    # 播放的行
    for name, fct in f.items():
        p = fct["play"]
        need(f"{name} 播放的数在正文", p is not None and p[0] in text and p[1] in text and f"收到 {p[2]}" in text)
        need(f"{name} 会话和日志对得上", p is not None and int(p[5]) >= int(fct["session"]["underruns"]))
    need("b 跳过 333、溢出 290", b["play"][7] == "333" and b["play"][8] == "290" and "跳过 333" in text and "溢出 290" in text)
    need("b 丢的帧 623 = 333 + 290", b["session"]["dropped_frames_client"] == "623")
    need("判据 5 的后一半写着不过", "不到 chunk 数的 5%" in text and "按原文不过" in text)
    need("判据 6 的对照写着前提不成立", "前提不成立" in text)
    return missing


def selftest():
    """正文改坏 8 处、原始记录改坏 5 处，每一处都该报出来。"""
    root = HERE
    text = open(os.path.join(root, "RESULTS.md"), encoding="utf-8").read()
    assert check(root, text) == [], check(root, text)
    mutations = [("20.07 秒", "20.09 秒"), ("35:6", "35:7"), ("跳过 337 帧", "跳过 336 帧"), ("最深 26", "最深 25"),
                 ("21.86", "21.88"), ("0.959", "0.957"), ("重复 14 拍", "重复 15 拍"), ("13.1", "13.2")]
    for old, new in mutations:
        assert old in text, old
        found = check(root, text.replace(old, new))
        assert found, f"正文里把 {old} 改成 {new} 没有报出来"
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(os.path.join(root, "build.txt"), tmp)
        for name in GROUPS:
            shutil.copytree(os.path.join(root, name), os.path.join(tmp, name))
        for name, mutate, what in (("a_pause", mutate_session, "会话的缓冲深度"), ("a_pause", mutate_events, "暂停等待的秒数"),
                                   ("c_fast", mutate_summary, "桥接的 chunk 数"), ("d_fast_v0", mutate_frames, "逐拍的缓冲深度"),
                                   ("b_pause_v0", mutate_timing, "生成的时间")):
            dst = os.path.join(tmp, name)
            before = set(check(tmp, text))
            mutate(dst)
            found = [m for m in check(tmp, text) if m not in before]
            assert found, f"原始记录里改坏了{name} 的{what}，没有报出来"
    print("自检通过：正文改坏 8 处、原始记录改坏 5 处，每一处都报得出来")


def mutate_session(d):
    p = os.path.join(d, "client", "client_session.csv")
    s = open(p, encoding="utf-8").read().replace("16.66", "16.67")
    open(p, "w", encoding="utf-8").write(s)


def mutate_events(d):
    p = os.path.join(d, "bridge", "throttle.jsonl")
    lines = open(p, encoding="utf-8").read().splitlines()
    for i, l in enumerate(lines):
        e = json.loads(l)
        if e["reason"] == "pause":
            e["seconds"] = 19.0
            lines[i] = json.dumps(e)
    open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def mutate_frames(d):
    p = os.path.join(d, "client", "client_frames.csv")
    rows = list(csv.DictReader(open(p, newline="")))
    cols = list(rows[0].keys())
    k = len(rows) - int(len(rows) * 0.4)
    rows[k]["buffer_depth_dequeue"] = "40"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def mutate_summary(d):
    p = os.path.join(d, "bridge", "summary.json")
    j = json.load(open(p))
    j["chunks"] = 99
    json.dump(j, open(p, "w"))


def mutate_timing(d):
    p = os.path.join(d, "bridge", "timing.tsv")
    rows = list(csv.DictReader(open(p, newline=""), delimiter="\t"))
    cols = list(rows[0].keys())
    for r in rows:          # 每一块的解码都晚 50 毫秒：中位数跟着变
        r["decode_end"] = str(float(r["decode_end"]) + 0.05)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def main():
    text = open(os.path.join(HERE, "RESULTS.md"), encoding="utf-8").read()
    if "--selftest" in sys.argv:
        selftest()
        return
    missing = check(HERE, text)
    for m in missing:
        print("MISSING:", m)
    print(f"MISSING: {len(missing)}")


if __name__ == "__main__":
    main()
