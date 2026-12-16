#!/usr/bin/env python3
"""核对 2026-12-16_B3b_start/RESULTS.md 里的数：对着九遍（a–f 新规则，g–i 对照）的 client_acks.csv、
client_controls.csv、client_session.csv、client_frames.csv、renderer.log 和 bridge/summary.json，
数由同目录 analyze.py 的 one() 从原始记录里算出来（summary.md 是它的产物，核对走 one() 不走 summary.md）。
最后一行应是 MISSING: 0。带 --selftest 是自检：正文改坏 6 处、原始记录改坏 3 处，每一处都该报得出来。
只用标准库。"""
import csv
import json
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze  # noqa: E402

RUNS = ("a", "b", "c", "d", "e", "f", "g", "h", "i")
NEW = ("a", "b", "c", "d", "e", "f")
OLD = ("g", "h", "i")
STALE = {"a": 16, "b": 16, "c": 16, "d": 20, "e": 20, "f": 16, "g": 0, "h": 0, "i": 0}
CONN = {"a": "2.184", "b": "2.173", "c": "2.439", "d": "2.981", "e": "2.955", "f": "2.271",
        "g": "0.671", "h": "0.672", "i": "0.574"}
BOUND = {"a": "1.512", "b": "1.625", "c": "1.678", "d": "2.063", "e": "1.567", "f": "1.498",
         "g": "1.617", "h": "2.185", "i": "3.061"}
REP = {"a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 0, "g": 0, "h": 48, "i": 107}


def facts(root, name):
    d = os.path.join(root, "runs", name)
    out = analyze.one(name, root)
    log = analyze.read(d, "renderer.log") if os.path.exists(os.path.join(d, "renderer.log")) else ""
    m = re.search(r"渲染：(\d+) 拍，([\d.]+) 秒，平均 ([\d.]+) 帧/秒", log)
    out["loop"] = m.groups() if m else None
    out["underruns"] = out["play"][4] if out["play"] else None
    out["repeats"] = out["play"][5] if out["play"] else None
    out["skips"] = out["play"][6] if out["play"] else None
    out["stale"] = out["play"][9] if out["play"] else None
    summ = os.path.join(d, "bridge", "summary.json")
    out["bridge_summary"] = json.loads(analyze.read(summ)) if os.path.exists(summ) else {}
    st = analyze.read(d, "machine_state.txt") if os.path.exists(os.path.join(d, "machine_state.txt")) else ""
    m = re.search(r"load averages: ([\d.]+ [\d.]+ [\d.]+)", st)
    out["load"] = m.group(1) if m else ""
    return out


def row(name, f):
    conn = f"{f['connect_shown_s']:.3f}" if f.get("connect_shown_s") is not None else "—"
    p = f["play"] or ("?",) * 10
    return (f"| {name} | {f['first_shown'][0]}:{f['first_shown'][1]}"
            f"{'（对）' if f['first_ack_matches'] else '（不对！FIRST 是 ' + str(f['first_ack_chunk']) + '）'}"
            f" | {f['first_ack_chunk']} | {f['first_shown_s']:.3f} | {conn} | {p[4]} | {p[5]} | {p[6]} | {p[9]} |"
            f" {f['loop'][0] if f['loop'] else '?'} | {f['loop'][2] if f['loop'] else '?'} |")


def check(root, text):
    missing = []

    def need(what, ok):
        if not ok:
            missing.append(what)

    f = {name: facts(root, name) for name in RUNS}
    build = analyze.read(root, "build.txt")
    tree = next(l for l in build.splitlines() if l.startswith("构建：")).split("构建：")[1]
    need("build.txt 的构建号在正文", tree in text and "client_build" in text)
    # 每遍的表行和 per-run 的句
    for name in RUNS:
        r = row(name, f[name])
        need(f"{name} 的表行逐字在正文", r in text)
        need(f"{name} 的会话行在正文",
             f"**{name}**：会话（预热以后）{f[name]['session']['duration_s']} 秒、{f[name]['session']['fps_mean']} 帧/秒、"
             f"欠载 {f[name]['session']['underruns']}、平均缓冲 {f[name]['session']['buffer_depth_mean']} 帧；"
             f"stale_frames_dropped {f[name]['session']['stale_frames_dropped']}；" in text)
        gap = f"{f[name]['boundary_gap_s']:.3f}" if f[name]['boundary_gap_s'] is not None else "—"
        med = f"{f[name]['gap_median_s']:.3f}" if f[name]['gap_median_s'] is not None else "—"
        need(f"{name} 的边界间隔和稳态中位数在正文",
             f"重开边界的生成起点相隔 {gap} 秒（稳态采样间隔中位数 {med}）" in text)
        need(f"{name} 的剩帧在正文", f"stale_frames_dropped {f[name]['session']['stale_frames_dropped']}" in text)
        s = f[name]["session"]
        need(f"{name} 渲染循环 60 帧/秒", f[name]["loop"] is not None and float(f[name]["loop"][2]) >= 59.9)
        need(f"{name} 的桥接没有丢块丢帧", f[name]["bridge_summary"].get("dropped_engine") == 0
             and f[name]["bridge_summary"].get("dropped_bridge_chunks") == 0
             and f[name]["bridge_summary"].get("dropped_bridge_frames") == 0)
        need(f"{name} 帧率在正文", s["fps_mean"] in text)
        # 播放的行是整遍（含预热），会话的列是预热以后：整遍的欠载、重复、跳过不小于会话的
        need(f"{name} 的播放行和会话一致",
             int(f[name]["underruns"]) >= int(s["underruns"]) and int(f[name]["repeats"]) >= int(s["repeats"])
             and int(f[name]["skips"]) >= int(s["dropped_frames_client"])
             and int(f[name]["stale"]) == int(s["stale_frames_dropped"]))
        if name in NEW:
            need(f"{name} 的跳过是 0", f[name]["skips"] == "0")
    # 新规则的六遍
    need("六遍新规则的欠载和重复都是 0", all(f[n]["underruns"] == "0" and f[n]["repeats"] == "0" for n in NEW))
    need("六遍新规则的第一帧都是 FIRST 那一块的第一帧", all(f[n]["first_ack_matches"] for n in NEW))
    need("新规则的连上到上屏在正文", "2.17 到 2.98 秒" in text)
    need("新规则的边界间隔在正文", "1.498 到 2.063 秒" in text)
    need("新规则的稳态中位数在正文", "0.943 到 0.975" in text)
    need("新规则的会话缓冲在正文", "12.23 到 13.93" in text)
    need("新规则的六遍跳过 0", all(f[n]["skips"] == "0" for n in NEW))
    need("新规则的帧率在正文", "59.96 到 60.00" in text)
    need("剩帧 16/20 的说明在正文", "16 或 20" in text)
    need("对照的连上到上屏在正文", "0.574 到 0.672 秒" in text)
    need("对照的边界间隔在正文", "1.617 到 3.061 秒" in text)
    need("对照的会话缓冲在正文", "11.26 到 12.45" in text)
    # 对照的复现
    need("h 的欠载和重复在正文", "h 欠载 1、重复 48 拍" in text and REP["h"] == int(f["h"]["repeats"]))
    need("i 的欠载和重复在正文", "i 欠载 1、重复 107 拍" in text and REP["i"] == int(f["i"]["repeats"]))
    need("g 没有复现在正文", "g 没有欠载" in text)
    need("对照的第一帧在正文", "10:8、11:8、11:0" in text)
    need("判据 3 的结论在正文", "六遍新规则整遍 `欠载 0、欠载重复 0`" in text)
    need("判据 3 的句子和数据一致", "欠载 0、欠载重复 0、跳过 0" in text
         and all(f[n]["underruns"] == "0" and f[n]["repeats"] == "0" and f[n]["skips"] == "0" for n in NEW))
    need("判据 4 的代价在正文", "新规则 2.17 到 2.98 秒，对照 0.57 到 0.67 秒" in text)
    need("连上到上屏的区间出现两次（判据 4 和正文）", text.count("2.17 到 2.98 秒") == 2)
    need("新规则会话缓冲的区间出现两次", text.count("12.23 到 13.93") == 2)
    need("判据 5 在正文", "ctest 21 个全过" in text)
    # 机器状态（每遍一份，在 runs/<名字>/ 里）和 pod
    loads = {}
    for name in RUNS:
        st = analyze.read(root, "runs", name, "machine_state.txt")
        m = re.search(r"load averages: ([\d.]+ [\d.]+ [\d.]+)", st)
        loads[name] = " ".join(m.group(1).split()) if m else ""
        need(f"{name} 的负载照抄进正文", f"{name} `{loads[name]}`" in text)
    need("九份机器状态在正文点名", "machine_state.txt" in text)
    need("pod_state 在正文点名", "pod_state.txt" in text and os.path.exists(os.path.join(root, "pod_state.txt")))
    return missing


def selftest():
    root = HERE
    text = open(os.path.join(root, "RESULTS.md"), encoding="utf-8").read()
    clean = check(root, text)
    if clean:
        print("自检：正文没有改坏时就报了：", *clean, sep="\n  ")
        return 1
    failed = 0
    mutations = [
        ("欠载 0、欠载重复 0、跳过 0", "欠载 0、欠载重复 0、跳过 1"),
        ("2.17 到 2.98 秒", "2.18 到 2.98 秒"),
        ("1.498 到 2.063 秒", "1.498 到 2.064 秒"),
        ("h 欠载 1、重复 48 拍", "h 欠载 1、重复 49 拍"),
        ("i 欠载 1、重复 107 拍", "i 欠载 1、重复 106 拍"),
        ("12.23 到 13.93", "12.24 到 13.93"),
    ]
    for old, new in mutations:
        assert old in text, old
        got = check(root, text.replace(old, new, 1))
        print(f"正文「{old[:22]}」改坏 → 报 {len(got)} 条" + (f"，头一条：{got[0][:50]}" if got else ""))
        failed += not got
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(os.path.join(root, "build.txt"), tmp)
        for name in RUNS:
            shutil.copytree(os.path.join(root, "runs", name), os.path.join(tmp, "runs", name))

        def set_play(name, key, value):
            path = os.path.join(tmp, "runs", name, "renderer.log")
            data = open(path, encoding="utf-8", errors="replace").read()
            field = {"underruns": 0, "repeats": 1, "stale": 5}[key]
            fields = ["欠载", "欠载重复", "跳过", "缓冲溢出", "重开", "剩帧"]
            lines = data.splitlines()
            for i, l in enumerate(lines):
                if l.startswith("播放："):
                    parts = l.split("；")[1].split("，")
                    parts[field] = parts[field].split(" ")[0] + f" {value}"
                    lines[i] = l.split("；")[0] + "；" + "，".join(parts)
                    break
            open(path, "w", encoding="utf-8", errors="replace").write("\n".join(lines) + "\n")

        import unittest.mock  # noqa: F401  占位，避免 lint
        records = [
            ("h", "repeats", "47", "48"),
            ("i", "repeats", "106", "107"),
            ("a", "stale", "15", "16"),
        ]
        for name, key, bad, good in records:
            set_play(name, key, bad)
            got = check(tmp, text)
            hit = any(("重复" if key == "repeats" else "一致") in item for item in got)
            print(f"记录 {name} 的 {key} 改成 {bad} → " + ("报出来了" if hit else "没有报出来"))
            failed += not hit
            set_play(name, key, good)
    print("自检：" + ("都报出来了" if not failed else f"{failed} 处没有报出来"))
    return 1 if failed else 0


def main():
    text = open(os.path.join(HERE, "RESULTS.md"), encoding="utf-8").read()
    if "--selftest" in sys.argv[1:]:
        return selftest()
    missing = check(HERE, text)
    for item in missing:
        print("MISSING:", item)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
