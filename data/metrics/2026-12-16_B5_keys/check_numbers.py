#!/usr/bin/env python3
"""核对 2026-12-16_B5_keys/RESULTS.md 里的数：对着两遍（runs/a、runs/b）的 client_controls.csv、client_acks.csv、
client_frames.csv、client_session.csv、renderer.log、bridge/summary.json 和 machine_state.txt。事件由
同目录 analyze.py 的 back_trace 从原始的 CSV 里重算（不走 events.csv），再核 events.csv 和重算的一样。最后一行应是
MISSING: 0。带 --selftest 是自检：正文改坏 8 处、原始记录改坏 4 处，每一处都该报得出来。只用标准库。"""
import csv
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze  # noqa: E402

RUNS = ("a", "b")
percentile = analyze.percentile


def facts(root, name):
    d = os.path.join(root, "runs", name)
    run = analyze.load(d)
    events = analyze.back_trace(run)
    out = dict(run=run, events=events)
    out["neural"] = [float(e["neural_ms"]) for e in events if e["neural_ms"]]
    out["warp"] = [float(e["warp_ms"]) for e in events if e["warp_ms"]]
    out["taps"] = [e for e in events if int(e["keys"]) != 0]
    out["turns"] = [e for e in events if float(e["mouse_dx"]) != 0.0 or float(e["mouse_dy"]) != 0.0]
    log = analyze.os.path.exists(os.path.join(d, "renderer.log")) and open(os.path.join(d, "renderer.log"), errors="replace").read()
    out["log"] = log or ""
    path = os.path.join(d, "bridge", "summary.json")
    out["summary"] = json.loads(open(path).read()) if os.path.exists(path) else {}
    st = open(os.path.join(d, "machine_state.txt"), errors="replace").read()
    import re
    m = re.search(r"load averages: ([\d.]+ [\d.]+ [\d.]+)", st)
    out["load"] = m.group(1) if m else ""
    return out


def stat(values):
    return f"p50 {percentile(values, 50):.1f}、p95 {percentile(values, 95):.1f}、最小 {min(values):.1f}、最大 {max(values):.1f}"


def check(root, text):
    missing = []

    def need(what, ok):
        if not ok:
            missing.append(what)

    f = {name: facts(root, name) for name in RUNS}
    a, b = f["a"], f["b"]
    need("build.txt 的提交号在正文", open(os.path.join(root, "build.txt")).read().split("构建：")[1].split()[0] in text)
    both = a["neural"] + b["neural"]
    warp = a["warp"] + b["warp"]
    need("合起来的事件数在正文", f"（{len(both)} 个量到）" in text and f"（{len(warp)} 个量到）" in text)
    need("合起来的到神经帧在正文", stat(both) in text)
    need("合起来的到重投影帧在正文", f"p50 {percentile(warp, 50):.3f}、p95 {percentile(warp, 95):.3f}、最大 {max(warp):.3f} 毫秒" in text)
    for name, fc in f.items():
        s = fc["run"]["session"]
        cells = [s["duration_s"], s["presented_frames"], s["fps_mean"], s["frame_ms_p50"], s["frame_ms_p95"], s["frame_ms_p99"],
                 s["underruns"], s["dropped_frames_client"], s["buffer_depth_mean"], s["rtt_ms_p50"], s["rtt_ms_min"],
                 s["key_to_neural_ms_p50"], s["key_to_neural_ms_p95"], s["key_to_warp_ms_p50"], s["key_to_warp_ms_p95"]]
        need(f"{name} 会话的一行逐格在正文", f"| `{name}` | " + " | ".join(cells) + " |" in text)
        need(f"{name} 负载在正文", fc["load"] in text)
        need(f"{name} 60 帧/秒、不欠载", float(s["fps_mean"]) >= 59.95 and s["underruns"] == "0")
        ev = fc["events"]
        need(f"{name} 事件的个数在正文", f"{len(ev)} 个（点按 {len(fc['taps'])}、转向 {len(fc['turns'])}）" in text)
        need(f"{name} 点按的 onset_idx 在正文", "、".join(str(sum(1 for e in fc["taps"] if e["onset_idx"] == k)) for k in ("", "0", "4", "8", "12")) in text)
        need(f"{name} 到神经帧在正文", stat(fc["neural"]) in text and f"（{len(fc['neural'])} 个）" in text)
        need(f"{name} 到重投影帧在正文", f"p50 {percentile(fc['warp'], 50):.3f}、p95 {percentile(fc['warp'], 95):.3f}、最大 {max(fc['warp']):.3f} 毫秒（{len(fc['warp'])} 个）" in text)
        # 判据 1：重算的四列和会话里的一样
        for key, values in (("key_to_neural_ms_p50", percentile(fc["neural"], 50)), ("key_to_neural_ms_p95", percentile(fc["neural"], 95)),
                            ("key_to_warp_ms_p50", percentile(fc["warp"], 50)), ("key_to_warp_ms_p95", percentile(fc["warp"], 95))):
            need(f"{name} {key} 重算和会话一样", f"{values:.3f}" == s[key])
        # 判据 3：拆账
        diffs = [abs(float(e["diff_ms"])) for e in ev if e["diff_ms"]]
        need(f"{name} 拆账的差都是 0", diffs and max(diffs) < 1e-6 and f"{max(diffs):.6f}" in text)
        # 判据 5：回显
        echoed = [x for x in fc["run"]["acks"] if x["applied_t_client_ns"]]
        sent = {c["t_client_ns"] for c in fc["run"]["controls"]}
        ok = sum(1 for x in echoed if x["applied_t_client_ns"] in sent)
        need(f"{name} 回显的条数在正文", ok == len(echoed) and f"{ok} / {len(echoed)}" in text)
        # 七段
        for key in ("wait_sample_ms", "gen_ms", "encode_ms", "net_ms", "buffer_ms", "display_ms"):
            v = [float(e[key]) for e in ev if e[key]]
            need(f"{name} {key} 的中位数在正文", f"{percentile(v, 50):.1f}" in text and f"{percentile(v, 95):.1f}" in text)
        # 采样到生成的起点是小的负数
        v = [float(e["sample_to_gen_ms"]) for e in ev if e["sample_to_gen_ms"]]
        need(f"{name} 采样在生成的起点以后不到半毫秒", max(v) <= 0.0 and min(v) >= -0.5)
        # 桥接
        j = fc["summary"]
        need(f"{name} 桥接的 chunk 数在正文", f"{j['chunks']} 块" in text or f"{j['chunks']} 个 chunk" in text)
        depth = j["throttle"]
        need(f"{name} 深度等待在正文", f"深度等待 {depth['depth_waits']} 回" in text and f"{depth['wait_s']:.2f} 秒" in text
             and f"最深 {depth['max_depth']}" in text and depth["pause_waits"] == 0)
        need(f"{name} 渲染日志里的数在正文", f"欠载 {s['underruns']}" in text)
    # 判据 2：序号
    for name, fc in f.items():
        same = sum(1 for e in fc["taps"] if e["onset_is_event"] == "1")
        need(f"{name} 序号对得上的比例在正文", f"{same} / {len(fc['taps'])}" in text)
    need("两遍的序号全对", all(e["onset_is_event"] == "1" for e in a["taps"] + b["taps"]))
    # events.csv 和重算的一样
    path = os.path.join(root, "events.csv")
    if os.path.exists(path):
        with open(path, newline="") as fh:
            saved = list(csv.DictReader(fh))
        recomputed = a["events"] + b["events"]
        need("events.csv 和重算的一样", len(saved) == len(recomputed) and all(all(x[k] == y[k] for k in x) for x, y in zip(saved, recomputed)))
    else:
        need("events.csv 在", False)
    need("五条判据都写着过", text.count("过。") >= 5 and "不过" not in text.replace("按原文不过", ""))
    return missing


def selftest():
    root = HERE
    text = open(os.path.join(root, "RESULTS.md"), encoding="utf-8").read()
    assert check(root, text) == [], check(root, text)
    plain = text.replace("按原文不过", "")
    first = stat(facts(root, "a")["neural"]).split("、")
    mutations = [(first[0], first[0].replace("205", "206")), ("2598.6", "2599.6"), ("1102.3", "1103.3"), ("0.634", "0.635"),
                 ("479.3", "479.4"), ("629.4", "630.4"), ("19 / 19", "18 / 19"), ("13.56", "13.57")]
    for old, new in mutations:
        assert old in text, old
        found = [m for m in check(root, text.replace(old, new))]
        assert found, f"正文里把 {old} 改成 {new} 没有报出来"
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(os.path.join(root, "build.txt"), tmp)
        shutil.copytree(os.path.join(root, "runs"), os.path.join(tmp, "runs"))
        for name, mutate, what in (("a", mutate_session, "会话的四列"), ("a", mutate_controls, "一条 CONTROL 的鼠标位移"),
                                   ("b", mutate_acks, "一条 ACK 的回显"), ("b", mutate_frames, "一拍的 t_submit")):
            before = set(check(tmp, text))
            mutate(os.path.join(tmp, "runs", name))
            found = [m for m in check(tmp, text) if m not in before]
            assert found, f"原始记录里改坏了{name} 的{what}，没有报出来"
    print("自检通过：正文改坏 8 处、原始记录改坏 4 处，每一处都报得出来")


def mutate_session(d):
    p = os.path.join(d, "client", "client_session.csv")
    s = open(p).read()
    open(p, "w").write(s.replace("2051.856", "2049.535"))


def mutate_controls(d):
    p = os.path.join(d, "client", "client_controls.csv")
    rows = list(csv.DictReader(open(p, newline="")))
    cols = list(rows[0].keys())
    # 最后一次转向整段（0.3 秒）的鼠标位移抹掉：那个事件就没有了
    last = max(i for i, r in enumerate(rows) if float(r["mouse_dx"]) != 0.0)
    t_last = int(rows[last]["t_client_ns"])
    for r in rows:
        if t_last - 300_000_000 <= int(r["t_client_ns"]) <= int(rows[last]["t_client_ns"]) + 16_700_000:
            r["mouse_dx"] = r["mouse_dy"] = "0"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def mutate_acks(d):
    p = os.path.join(d, "client", "client_acks.csv")
    rows = [l.split(",") for l in open(p).read().splitlines()]
    head, body = rows[0], rows[1:]
    k = head.index("applied_t_client_ns")
    body[-1][k] = str(int(body[-1][k]) + 1)
    open(p, "w").write("\n".join(",".join(r) for r in [head] + body) + "\n")


def mutate_frames(d):
    p = os.path.join(d, "client", "client_frames.csv")
    rows = list(csv.DictReader(open(p, newline="")))
    cols = list(rows[0].keys())
    for r in rows[len(rows) // 2:]:     # 后一半的拍都晚提交 50 毫秒：那些事件的上屏就晚了
        r["t_submit_ns"] = str(int(r["t_submit_ns"]) + 50_000_000)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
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
