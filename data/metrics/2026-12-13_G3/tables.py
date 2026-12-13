#!/usr/bin/env python3
"""把 G3 的原始记录汇成表和要点句，给 RESULTS.md 用，也给 check_numbers.py 现算一遍对着核。

  python3 tables.py            打印全部
  python3 tables.py <名字>     只打印那一段：turns sessions bridge jpeg groups facts5min

每一段以 “## <名字>” 开头。RESULTS.md 里的表和带数的句子从这里来，check_numbers.py 现算一遍，要求逐字都在
RESULTS.md 里。大的原始记录（5 分钟的逐拍记录、桥接每块的记录、显存的记录）用 gzip 压着，读的时候认 .gz。
"""
from __future__ import annotations

import collections
import csv
import json
import os
import re
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TURNS = [("a", "turn_a", "yaw"), ("b", "turn_b", "yaw"), ("c", "turn_c", "yaw"), ("p", "turn_p", "pitch"),
         ("r60", "turn_r60", "yaw"), ("l40", "turn_l40", "yaw")]
LABEL = {"a": "a（右 20 度）", "b": "b（右 20 度）", "c": "c（右 20 度）", "p": "p（下 15 度）",
         "r60": "r60（右 60 度）", "l40": "l40（左 40 度）", "q20": "5 分钟那一遍里的（第 290 秒，右 20 度）"}


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def open_text(name):
    """按文本打开目录里的一个文件；压缩过的（.gz）也认。"""
    import gzip
    path = os.path.join(HERE, name)
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    return gzip.open(path, "rt", encoding="utf-8", newline="") if path.endswith(".gz") else open(path, encoding="utf-8", newline="")


def load_json(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return json.load(f)


def session(name):
    with open(os.path.join(HERE, name, "client_session.csv"), newline="") as f:
        return list(csv.DictReader(f))[0]


def runs():
    out = []
    for short, name, axis in TURNS:
        if os.path.exists(os.path.join(HERE, name, "pose_gain_" + axis + ".json")):
            out.append((short, name, axis))
    if os.path.exists(os.path.join(HERE, "headless5min_q20", "pose_gain_yaw.json")):
        out.append(("q20", "headless5min_q20", "yaw"))
    return out


def sec_turns():
    g_of = {short: load_json(os.path.join(name, f"pose_gain_{axis}.json")) for short, name, axis in runs()}
    t_of = {short: load_json(os.path.join(name, "turn_summary.json")) for short, name, axis in runs()}
    lines = ["## turns", "",
             "表 1：转向的几遍。拍号从上屏第一个神经帧的那一拍数起。转角带符号：右转、向下看为正。“直接”是对着转向以前的参照量，"
             "“链式”是每张对着上一张上屏的帧量再累加。", "",
             "| 遍 | 开始 / 峰值 / 接上（拍） | 落后（秒） | PSNR：接上那一拍、基线、低了几分贝、判定 | 接上那一拍对前一拍量出的转角（模型没理位姿的话） | 从转向前到接上：声明、直接、链式（度） | 底噪：张数、平均、最远（度） | 转过以后（链式）：中位数、最小到最大（度），张数 | 自洽：对数、最远 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for short, name, axis in runs():
        t, g, p = t_of[short], g_of[short], t_of[short]["psnr"]
        turn = t["turn"]
        lines.append(
            "| %s | %d / %d / %d | %.2f | %.2f、%.2f（%d 对）、%.2f、%s | %+.2f 度（%.2f 度） | %.2f、%+.2f、%+.2f | %d 张、%+.2f 度、%.2f 度 | %+.2f、%+.2f 到 %+.2f，%d 张 | %d 对、%.2f 度 |"
            % (LABEL[short], turn["rise"], turn["peak"], turn["catchup"], (turn["catchup"] - turn["rise"]) / 60.0,
               p["catchup_db"], p["baseline_db"], p["baseline_pairs"], p["drop_db"], p["verdict"],
               g["continuity_deg"], g["delta_before_deg"], g["total_declared_deg"], g["total_deg"], g["total_chained_deg"],
               g["floor_n"], g["floor_mean_deg"], g["floor_max_abs_deg"],
               g["turned_chained_median_deg"], g["turned_chained_min_deg"], g["turned_chained_max_deg"], g["turned_n"],
               g["selfcheck_n"], g["selfcheck_max_abs_deg"]))
    four = [g_of[k] for k in "abcp"]
    small = [k for k in "abc"]
    rng = lambda xs: "%.2f 到 %.2f" % (min(xs), max(xs))
    lines += ["", "要点（转向）：", ""]
    lines.append("- 三遍右转 20 度，接上那一拍对前一拍量出的转角是 %s 度；模型没理位姿的话是 %s 度。"
                 % (rng([-g_of[k]["continuity_deg"] for k in small]), rng([g_of[k]["delta_before_deg"] for k in small])))
    lines.append("- 四遍接上那一拍对前一拍量出的转角是 %s 度，模型没理位姿的话是 %s 度。"
                 % (rng([-g["continuity_deg"] for g in four]), rng([g["delta_before_deg"] for g in four])))
    lines.append("- 两种量法在转 20 度、15 度的四遍上对得上：接上那一拍直接量 %s 度、链式量 %s 度。"
                 % (rng([g_of[k]["total_deg"] for k in "abcp"]), rng([g_of[k]["total_chained_deg"] for k in "abcp"])))
    lines.append("- 四遍转过以后的中位数，直接量 %s 度、链式量 %s 度，两种差 %s 度。"
                 % (rng([g["turned_measured_median_deg"] for g in four]), rng([g["turned_chained_median_deg"] for g in four]),
                    rng([abs(g["turned_measured_median_deg"] - g["turned_chained_median_deg"]) for g in four])))
    lines.append("- 直接量法在转 60 度上不可靠：转过以后的互相关最低 %.3f；链式在那一遍量出接上那一拍 %+.2f 度、转过以后中位数 %+.2f 度。"
                 % (g_of["r60"]["turned_ncc_min"], g_of["r60"]["total_chained_deg"], g_of["r60"]["turned_chained_median_deg"]))
    gains = sorted((abs(g_of[k]["turned_chained_median_deg"] / g_of[k]["turned_declared_median_deg"]), k) for k in g_of)
    lines.append("- 转过以后的稳态（链式）是声明的 %s 到 %s 倍（%s 最小，%s 最大）。每一遍："
                 % ("%.2f" % gains[0][0], "%.2f" % gains[-1][0], gains[0][1], gains[-1][1])
                 + "；".join("%s 声明 %+.0f 度，量出 %+.2f 度" % (k, g_of[k]["turned_declared_median_deg"], g_of[k]["turned_chained_median_deg"])
                            for k in g_of) + "。")
    lines.append("- 四遍（a、b、c、p）相机不动的那一段，声明朝向不变的 %s 张，量出来平均 %s 度，离 0 最远 %s 度。"
                 % ("、".join(str(g["floor_n"]) for g in four),
                    "%+.2f 到 %+.2f" % (min(g["floor_mean_deg"] for g in four), max(g["floor_mean_deg"] for g in four)),
                    rng([g["floor_max_abs_deg"] for g in four])))
    lines.append("- 四遍按事先定的 PSNR 判据：%s；接上那一拍 %s 分贝，基线 %s 分贝。"
                 % ("、".join("%s 判%s" % (k, t_of[k]["psnr"]["verdict"]) for k in "abcp"),
                    rng([t_of[k]["psnr"]["catchup_db"] for k in "abcp"]), rng([t_of[k]["psnr"]["baseline_db"] for k in "abcp"])))
    lines.append("- 四遍接上前一拍的画面里，重投影出画的像素占 %d%% 到 %d%%。"
                 % (round(100.0 * min(g["streak_share_before"] for g in four)),
                    round(100.0 * max(g["streak_share_before"] for g in four))))
    lines.append("- 四遍的自洽检查（同一张神经帧、重投影角度不同的相邻两拍，各自转回去）：一共 %d 对，离 0 最远 %.2f 度。"
                 % (sum(g["selfcheck_n"] for g in four), max(g["selfcheck_max_abs_deg"] for g in four)))
    lines.append("- 落后（转向开始到接上）：四遍 %s 秒，右转 60 度 %.2f 秒，左转 40 度 %.2f 秒，5 分钟那一遍里 %s 秒。"
                 % (rng([(t_of[k]["turn"]["catchup"] - t_of[k]["turn"]["rise"]) / 60.0 for k in "abcp"]),
                    (t_of["r60"]["turn"]["catchup"] - t_of["r60"]["turn"]["rise"]) / 60.0,
                    (t_of["l40"]["turn"]["catchup"] - t_of["l40"]["turn"]["rise"]) / 60.0,
                    "%.2f" % ((t_of["q20"]["turn"]["catchup"] - t_of["q20"]["turn"]["rise"]) / 60.0)))
    return "\n".join(lines) + "\n"


def sec_sessions():
    names = [(short, name) for short, name, axis in runs()] + [("5 分钟，质量 75", "headless5min")]
    lines = ["## sessions", "", "表 2：每一遍渲染器这一边（Mac，构建 802e592，离屏）。", "",
             "| 遍 | 秒 | 帧率 | 间隔 p50 / p95 / p99（毫秒） | 上屏帧每秒 | 欠载、重复的拍、跳过的帧、桥接丢的块 | RTT p50 / 最小（毫秒） | 生成、网络、缓冲（毫秒，p50） |",
             "|---|---|---|---|---|---|---|---|"]
    for short, name in names:
        s = session(name)
        lines.append("| %s | %s | %s | %s / %s / %s | %s | %s、%s、%s、%s | %s / %s | %s、%s、%s |"
                     % (LABEL.get(short, short), s["duration_s"][:5], s["fps_mean"], s["frame_ms_p50"], s["frame_ms_p95"],
                        s["frame_ms_p99"], s["playback_fps_p50"], s["underruns"], s["repeats"], s["dropped_frames_client"],
                        s["dropped_chunks_srv"], s["rtt_ms_p50"][:6], s["rtt_ms_min"][:6], s["gen_ms_p50"][:5],
                        s["net_ms_p50"][:6], s["buffer_ms_p50"][:6]))
    return "\n".join(lines) + "\n"


def clock(t):
    """pod 的时钟 HH:MM:SS 换成秒。"""
    return int(t[0:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:8])


def sec_bridge():
    with open_text(os.path.join("bridge_run", "bridge_chunks.jsonl")) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["rollout"]].append(r)
    summary = load_json(os.path.join(HERE, "bridge_run", "summary_q75.json"))
    lines = ["## bridge", "", "表 3：第一个桥接（JPEG 质量 75）每块的记录，按轮。`s_per_chunk` 是相邻两块开始生成的间隔。", "",
             "| 轮 | 块数 | s_per_chunk 中位数、最小、最大（秒） | 显存（MB） | 引擎丢的块 | 桥接丢的块 | 送出的帧 | 结局 |",
             "|---|---|---|---|---|---|---|---|"]
    full = []
    log = read(os.path.join(HERE, "bridge_run", "bridge_1.log"))
    resets = {int(m[2]): m[1] for m in re.finditer(r"^(\d\d:\d\d:\d\d) INFO rollout (\d+) reset by the player", log, re.M)}
    for k in sorted(by):
        rs = by[k]
        sp = [r["s_per_chunk"] for r in rs if r["s_per_chunk"] == r["s_per_chunk"] and r["s_per_chunk"] < 50]
        vr = sorted({r["vram_used_mb"] for r in rs if r["vram_used_mb"]})
        drop = max(r["dropped_bridge"] for r in rs) - min(r["dropped_bridge"] for r in rs)
        if len(rs) == 256:
            end = "跑满 256 块（4093 帧）"
            full.append((k, st.median(sp), min(sp), max(sp)))
        elif k in resets:
            end = "第 %d 块上客户端连上，重开" % rs[-1]["chunk"]
        else:
            end = "停桥接"
        lines.append("| %d | %d | %.3f、%.3f、%.3f | %s | %d | %d | %d | %s |"
                     % (k, len(rs), st.median(sp), min(sp), max(sp), "、".join(map(str, vr)),
                        max(r["dropped_engine"] for r in rs), drop, sum(r["frames"] for r in rs), end))
    lines += ["", "要点（桥接）：", ""]
    c = summary["config"]
    lines.append("- 跑满的轮：%s，一共 %d 轮。" % ("、".join(str(f[0]) for f in full), len(full)))
    lines.append("- 跑满的轮每块的间隔中位数 %.3f 到 %.3f 秒；全部 %d 块的记录里显存只有 %s MB 两个取值；引擎自己丢的块最多 %d。"
                 % (min(f[1] for f in full), max(f[1] for f in full), len(rows),
                    " 和 ".join(str(v) for v in sorted({r["vram_used_mb"] for r in rows})),
                    max(r["dropped_engine"] for r in rows)))
    lines.append("- 桥接自己的汇总（`bridge_run/bridge_1.log` 末尾的 BRIDGE 一行）：块 %d，送出 %d 帧、%.1f MB，"
                 "每张帧的中位数 %.2f KB，编码 %.2f 毫秒，每块间隔的中位数 %.3f 秒，引擎丢 %d，桥接丢 %d 块，"
                 "一共 %d 轮，客户端 %d 个，一共服务了 %.1f 秒。"
                 % (summary["chunks"], summary["frames"], summary["bytes"] / 1e6, summary["kb_p50"], summary["encode_ms_p50"],
                    summary["s_per_chunk_median"], summary["dropped_engine"], summary["dropped_bridge_chunks"],
                    summary["rollouts"], summary["clients"], summary["served_s"]))
    lines.append("- 桥接的配置：场景 %s，预设 %s，一轮 %d 帧，JPEG 质量 %d、%s，发送队列 %.0f 毫秒，补丁开着（日志第一行 LINGBOT_ROLLOUT_STREAM=1）。"
                 % (c["scene"], c["preset"], c["frame_num"], c["jpeg_quality"], c["jpeg_subsampling"], c["queue_ms"]))
    done = [(int(m[2]), clock(m[1])) for m in re.finditer(r"^(\d\d:\d\d:\d\d) INFO rollout (\d+) done; looping", log, re.M)]
    full_set = {f[0] for f in full}
    gaps = [t1 - t0 for (n0, t0), (n1, t1) in zip(done, done[1:]) if n0 in full_set and n1 in full_set]
    lines.append("- 没人连着、前后两轮都跑满的，一轮从上一轮重开到这一轮重开 %s 秒（%d 轮）。"
                 % ("%d 到 %d" % (min(gaps), max(gaps)) if gaps else "—", len(gaps)))
    return "\n".join(lines) + "\n"


def sec_jpeg():
    return "## jpeg\n\n" + "\n".join("    " + l for l in read("jpeg_sizes.txt").splitlines()) + "\n"


def sec_groups():
    def run(names):
        return subprocess.run([sys.executable, os.path.join(HERE, "group_transition.py")] + [os.path.join(HERE, n) for n in names],
                              capture_output=True, text=True, check=True).stdout

    names = [n for s, n, a in runs() if s != "q20"]
    text, four = run(names), run([n for s, n, a in runs() if s in "abcp"])
    picked = re.findall(r"第 (\d) 张中位数 (-?\d+)%（上屏 (\d+) 张", four)
    still = re.search(r"转过以后位姿不再变的隐帧 (\d+) 个，上屏的几张里最大最小差最大 ([\d.]+) 度（中位数 ([\d.]+) 度）", text)
    over = []
    for line in text.splitlines():          # 声明的相对转角不小于 5 度的行里，走过的那几张
        m = re.match(r"\| \S+ \| \d+\.\d+ \| ([+-][\d.]+) 度 \| (.*) \|", line)
        if m and abs(float(m[1])) >= 5.0:
            over += [int(x) for x in re.findall(r"\s(\d+)% \|", " " + m[2] + " |")]
    count = re.search(r"上屏不止一张的隐帧 (\d+) 个", text)
    lines = ["", "要点（组内过渡）：", ""]
    lines.append("- 20 度的“甩一下”（a、b、c、p 的 %s 个隐帧）：%s。"
                 % (re.search(r"上屏不止一张的隐帧 (\d+) 个", four)[1],
                    "、".join("第 %s 张中位数 %s%%" % (j, m) for j, m, n in picked)))
    lines.append("- 六遍一共 %s 个这样的隐帧。声明的相对转角不小于 5 度的隐帧里，走过头的（超过 100%%）是 %d%% 到 %d%%；"
                 "位姿不再变的隐帧 %s 个，上屏的几张里最大最小差的中位数 %s 度、最大 %s 度。"
                 % (count[1], min(x for x in over if x > 100), max(over), still[1], still[3], still[2]))
    return ("## groups\n\n表 4：每个隐帧的 4 张视频帧走到了声明转角的几分之几（六遍；量出来的转角用链式的）。"
            "`group_transition.py` 生成。\n\n" + text + "\n".join(lines) + "\n")


def sec_facts5min():
    a, b = session("headless5min"), session("headless5min_q20")
    lines = ["## facts5min", "", "要点（5 分钟的两遍）：", ""]
    lines.append("- 质量 75、链路吃不下：上屏 %s 帧每秒，欠载 %s 次、重复 %s 拍、跳过 %s 帧，RTT 的中位数 %s 毫秒。"
                 % (a["playback_fps_p50"], a["underruns"], a["repeats"], a["dropped_frames_client"], a["rtt_ms_p50"][:6]))
    lines.append("- 质量 20：上屏 %s 帧每秒，欠载 %s 次、重复 %s 拍、跳过 %s 帧、桥接丢的块 %s，RTT 的中位数 %s 毫秒，帧率 %s。"
                 % (b["playback_fps_p50"], b["underruns"], b["repeats"], b["dropped_frames_client"], b["dropped_chunks_srv"],
                    b["rtt_ms_p50"][:6], b["fps_mean"]))
    return "\n".join(lines) + "\n"


def sec_restart():
    with open_text(os.path.join("headless5min_q20", "client_frames.csv")) as f:
        rows = list(csv.DictReader(f))
    z = [(i, float(r["cam_z"])) for i, r in enumerate(rows) if r["frame_id"]]
    drop = next(b[0] for a, b in zip(z, z[1:]) if a[1] > 50.0 and b[1] < 1.0)
    before = max(v for i, v in z if i < drop)
    new = next(i for i in range(drop + 1, len(rows))
               if rows[i]["frame_id"] and rows[i]["idx"] == "0" and float(rows[i]["frame_z"]) == 0.0
               and rows[i]["chunk"] != rows[drop]["chunk"])
    held = sum(1 for r in rows[drop:new] if r["repeated"] == "1")
    shown = sum(1 for a, b in zip(rows, rows[1:]) if b["frame_id"] and b["frame_id"] != a["frame_id"])
    posed = sum(1 for a, b in zip(rows, rows[1:]) if b["frame_id"] and b["frame_id"] != a["frame_id"] and b["pose_delta_deg"])
    log = read(os.path.join("bridge_run", "bridge_2.log"))
    reset = re.search(r"^(\d\d:\d\d:\d\d) INFO rollout 0 reset by the player", log, re.M)
    done = re.search(r"^(\d\d:\d\d:\d\d) INFO rollout 2 done; looping", log, re.M)
    after = clock(done[1]) - clock(reset[1])
    lines = ["## restart", "", "要点（重开和 5 分钟那一遍的细节）：", ""]
    lines.append("- 质量 20 的那一遍里引擎自己重开了一轮：客户端的相机在第 %d 拍（%.2f 秒）归零（之前 z 是 %.2f），新一轮的首帧在第 %d 拍（%.2f 秒）上屏（块 %s、idx %s），"
                 "中间旧一轮的最后一帧停了 %d 拍。" % (drop, drop / 60.0, before, new, new / 60.0, rows[new]["chunk"], rows[new]["idx"], held))
    lines.append("- 桥接的日志里，客户端连上后重开是 %s UTC，一轮到头是 %s UTC，隔了 %d 秒。" % (reset[1], done[1], after))
    lines.append("- 这一遍上屏的神经帧 %d 张，其中带位姿的 %d 张。" % (shown, posed))
    return "\n".join(lines) + "\n"


def sec_bridge2():
    with open_text(os.path.join("bridge_run", "bridge_chunks_q20.jsonl")) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["rollout"]].append(r)
    full, medians = [], []
    for k in sorted(by):
        sp = [r["s_per_chunk"] for r in by[k] if r["s_per_chunk"] == r["s_per_chunk"] and r["s_per_chunk"] < 50]
        if len(by[k]) == 256:
            full.append(k)
            medians.append(st.median(sp))
    kb = st.median([r["kb"] for r in rows if r["kb"]])
    summary = load_json(os.path.join("bridge_run", "summary_q20.json"))
    first = st.median([r["s_per_chunk"] for r in by[1] if r["s_per_chunk"] == r["s_per_chunk"] and r["s_per_chunk"] < 50])
    log = read(os.path.join("bridge_run", "bridge_2.log"))
    stopped = re.search(r"^\S+.*BRIDGE", log, re.M)
    lines = ["## bridge2", "",
             "要点（第二个桥接，JPEG 质量 20；到 16:12:42 UTC 跑满 `--seconds 3000` 自己停了，记录是完整的，`bridge_run/bridge_2.log`、`bridge_chunks_q20.jsonl.gz`、`summary_q20.json`）：", ""]
    lines.append("- 一共 %d 块，跑满 256 块的轮：%s（%d 轮）；每块间隔的中位数 %.3f 到 %.3f 秒；显存只有 %s MB；引擎和桥接丢的块最多 %d。"
                 % (len(rows), "、".join(map(str, full)), len(full), min(medians), max(medians),
                    " 和 ".join(str(v) for v in sorted({r["vram_used_mb"] for r in rows})),
                    max(max(r["dropped_engine"], r["dropped_bridge"]) for r in rows)))
    lines.append("- 每张帧的中位数 %.2f KB，16 帧每秒是 %.2f MB/s（`jpeg_sizes.txt` 里量出来的估是 0.56）。"
                 % (kb, kb * 1024 * 16 / 1e6))
    lines.append("- 有人连着的那一轮（第 1 轮，5 分钟那一遍）每块的间隔中位数是 %.3f 秒。" % first)
    lines.append("- 桥接自己的汇总：送出 %d 帧、%.1f MB，编码 %.2f 毫秒，引擎丢 %d，桥接丢 %d 块，一共 %d 轮，客户端 %d 个，一共服务了 %.1f 秒。"
                 % (summary["frames"], summary["bytes"] / 1e6, summary["encode_ms_p50"], summary["dropped_engine"],
                    summary["dropped_bridge_chunks"], summary["rollouts"], summary["clients"], summary["served_s"]))
    lines.append("- 两个桥接加起来跑满 %d 轮 4093 帧。" % (len(full) + 10))
    return "\n".join(lines) + "\n"


def link_speeds():
    """link_tests.txt 里当天实测的那几行（以日期开头的）的 MB/s。"""
    return [float(x) for x in re.findall(r"^2026-12-13 [\d:]+\s+\d+ 字节\s+[\d.]+ 秒\s+([\d.]+) MB/s", read("link_tests.txt"), re.M)]


def sec_links():
    with open_text(os.path.join("bridge_run", "bridge_chunks.jsonl")) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    kb = st.median([r["kb"] for r in rows if r["kb"]])
    speeds = link_speeds()
    return ("## links\n\n要点（链路和码率）：\n\n"
            "- 第一个桥接送出去的块里，每张帧的中位数是 %.2f KB，16 帧每秒是 %.2f MB/s（`bridge_run/bridge_chunks.jsonl`）。\n"
            "- 12 月 13 日 22:57 到 23:23 量了 %d 次链路，%.2f 到 %.2f MB/s（`link_tests.txt`）。\n"
            % (kb, kb * 1024 * 16 / 1e6, len(speeds), min(speeds), max(speeds)))


def sec_conclusion():
    """结论那一段里带数的短语，逐个从原始记录算出来。"""
    g = {short: load_json(os.path.join(name, f"pose_gain_{axis}.json")) for short, name, axis in runs()}
    four = [g[k] for k in "abcp"]
    gains = sorted(abs(g[k]["turned_chained_median_deg"] / g[k]["turned_declared_median_deg"]) for k in g)
    with open_text(os.path.join("bridge_run", "bridge_chunks.jsonl")) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["rollout"]].append(r)
    full = [k for k in by if len(by[k]) == 256]
    med = [st.median([r["s_per_chunk"] for r in by[k] if r["s_per_chunk"] == r["s_per_chunk"] and r["s_per_chunk"] < 50]) for k in full]
    summary = load_json(os.path.join("bridge_run", "summary_q75.json"))
    with open_text(os.path.join("bridge_run", "bridge_chunks_q20.jsonl")) as f:
        q = [json.loads(l) for l in f if l.strip()]
    full2 = sum(1 for k, n in collections.Counter(r["rollout"] for r in q).items() if n == 256)
    kb = st.median([r["kb"] for r in rows if r["kb"]])
    speeds = link_speeds()
    kb2 = st.median([r["kb"] for r in q if r["kb"]])
    a, b = session("headless5min"), session("headless5min_q20")
    phrases = [
        "离 0 最远 %.2f 度" % max(x["floor_max_abs_deg"] for x in four),
        "接上那一拍对前一拍只差 %.2f 到 %.2f 度，模型没理位姿的话会差 %.2f 到 %.2f 度"
        % (min(-x["continuity_deg"] for x in four), max(-x["continuity_deg"] for x in four),
           min(x["delta_before_deg"] for x in four), max(x["delta_before_deg"] for x in four)),
        "稳在声明的 %.2f 到 %.2f 倍" % (gains[0], gains[-1]),
        "右转 20 度三遍是 %.1f、%.1f、%.1f 度，左转 40 度是 %.1f 度，右转 60 度是 %.1f 度，向下看 15 度是 %.1f 度"
        % (abs(g["a"]["turned_chained_median_deg"]), abs(g["b"]["turned_chained_median_deg"]), abs(g["c"]["turned_chained_median_deg"]),
           abs(g["l40"]["turned_chained_median_deg"]), abs(g["r60"]["turned_chained_median_deg"]), abs(g["p"]["turned_chained_median_deg"])),
        "%.1f 分钟跑了 %d 轮，其中 %d 轮跑满 256 块（4093 帧），每块的间隔中位数 %.3f 到 %.3f 秒，显存从头到尾 %d MB"
        % (summary["served_s"] / 60.0, summary["rollouts"], len(full), min(med), max(med),
           st.median([r["vram_used_mb"] for r in rows if r["vram_used_mb"]])),
        "第二个桥接（质量 20）又跑满 %d 轮" % full2,
        "每张 %d KB、%.2f MB/s，今晚 pod 到 Mac 的链路只有 %.2f 到 %.2f MB/s，桥接丢了 %d 块"
        % (round(kb), kb * 1024 * 16 / 1e6, min(speeds), max(speeds), summary["dropped_bridge_chunks"]),
        "质量 20（%.2f MB/s）重跑：帧率 %.1f，上屏 %.1f 帧每秒，5 分钟欠载 %s 次"
        % (kb2 * 1024 * 16 / 1e6, float(b["fps_mean"]), float(b["playback_fps_p50"]), b["underruns"]),
    ]
    for line in sec_restart().splitlines():
        if "新一轮的首帧" in line:
            m = re.search(r"在第 (\d+) 拍（[\d.]+ 秒）归零.*新一轮的首帧在第 (\d+) 拍", line)
            phrases.append("在第 %.2f 秒自己重开一轮" % (int(m[1]) / 60.0))
            phrases.append("%.1f 秒后新一轮的首帧上屏" % ((int(m[2]) - int(m[1])) / 60.0))
    return "## conclusion\n\n" + "\n".join(phrases) + "\n"


SECTIONS = {"turns": sec_turns, "sessions": sec_sessions, "bridge": sec_bridge, "jpeg": sec_jpeg, "groups": sec_groups,
            "facts5min": sec_facts5min, "restart": sec_restart, "bridge2": sec_bridge2, "links": sec_links,
            "conclusion": sec_conclusion}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(SECTIONS)
    print("\n".join(SECTIONS[w]() for w in wanted), end="")
