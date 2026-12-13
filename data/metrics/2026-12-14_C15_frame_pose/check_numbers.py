#!/usr/bin/env python3
"""把 RESULTS.md 里的数对着同目录的原始记录逐个核对。最后一行应是 MISSING: 0。

用法：python3 check_numbers.py
核这些：frame_error.py 的每一段（表和结论句）现算一遍，要求逐字都在 RESULTS.md 里；每一遍的构建号、帧率、
欠载、服务端丢块；推上去的四个文件的 sha1；事先定的判据（docs/sessions/C15-C16-插值位姿与钳制.md）现算；
开和关的目录里“渲染器实际记的”和离线算的逐帧对得上；模型自己转了多少、r60_on、帧率、码率和链路那几句；
两个量具的自检；图在；机器状态。纯文字的改动不归它管。
"""
import glob
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
G3 = os.path.join(ROOT, "data", "metrics", "2026-12-13_G3")
BUILDS = ("33283e6", "37782d3")
PUSHED_BUILD = "37782d3"        # 推到 pod 上的四个文件在这个提交上（12 月 14 日以后 bridge.py 改了，带内参）
missing = []


def need(what, ok):
    if not ok:
        missing.append(what)


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def g3_runs():
    return sorted(glob.glob(os.path.join(G3, "turn_*")))


def c15_runs():
    return sorted(d for d in glob.glob(os.path.join(HERE, "turn_*")) if os.path.isdir(d))


def section(name):
    out = subprocess.run([sys.executable, os.path.join(HERE, "frame_error.py"), *g3_runs(), *c15_runs(), "--section", name],
                         capture_output=True, text=True, check=True).stdout
    return out.splitlines()


def compute_facts(sessions):
    """结论里的每个数都从这里来。返回 f（带名字的数）、checks（要成立的性质）、sentences（RESULTS.md 里
    要有的句子，从 f 拼出来）。RESULTS.md 本身也是拿 f 拼的，所以数只有一份。"""
    import re
    import frame_error as fe
    g3, c15 = g3_runs(), c15_runs()
    runs = [fe.load_run(d) for d in g3 + c15]
    by = [fe.evaluate(r) for r in runs]
    f, checks, sentences = {}, [], []
    rms = lambda values: fe.stats(values)[1]
    n = len(runs)

    # 会话
    f["session_rows"] = [
        f"| {name[5:]} | `{s['client_build']}` | {float(s['fps_mean']):.2f} | {s['playback_fps_p50']} | {s['underruns']} | {s['dropped_frames_client']} | {s['dropped_chunks_srv']} |"
        for name, s in sorted(sessions.items())]
    f["builds"] = sorted({s["client_build"] for s in sessions.values()})
    good = [name for name, s in sessions.items() if 59.9 <= float(s["fps_mean"]) <= 60.02 and int(s["underruns"]) == 0
            and int(s["dropped_chunks_srv"]) == 0]
    f["n_sessions"], f["n_good"] = len(sessions), len(good)
    f["fps_min"] = min(float(s["fps_mean"]) for s in sessions.values())
    checks.append((f"构建号只有 {f['builds']}", set(f["builds"]) <= set(BUILDS)))
    sentences.append(f"真模型上的对照 {f['n_sessions']} 遍，帧率 60.0、不欠载、不丢块的 {f['n_good']} 遍")

    # 形状和拟合（frame_error 的 fit 一段）
    fit = subprocess.run([sys.executable, os.path.join(HERE, "frame_error.py"), *g3, *c15, "--section", "fit"],
                         capture_output=True, text=True, check=True).stdout
    med = [re.search(r"\| %d \| \d+ \| ([\d.]+) \| " % j, fit).group(1) for j in range(4)]
    ls = re.search(r"最小二乘的那个（([\d.]+)，([\d.]+)，([\d.]+)，1）", fit)
    pool = re.search(r"换一组的跳变 (\d+) 个，残差的均方根：flat ([\d.]+) 度，uniform ([\d.]+) 度", fit)
    checks.append(("fit 一段能解析出来", bool(ls and pool and all(med))))
    f["fit_med"] = "、".join("%.0f%%" % (100.0 * float(m)) for m in med)
    f["fit_ls"] = "、".join(ls.groups())
    f["n_jumps"], f["jump_flat"], f["jump_uni"] = int(pool.group(1)), pool.group(2), pool.group(3)
    sentences += [f"第 0 到 3 张各自走到 Δ 的 {f['fit_med']}（中位数）", f"最小二乘是 {f['fit_ls']}、1",
                  f"{f['n_jumps']} 个跳变、{n} 遍遍遍都小"]

    # 判据 1：同一批画面上比两种记法
    jump_ratio = [rms(o["jumps"]["uniform"]) / rms(o["jumps"]["flat"]) for o in by]
    jump_worse = [r["name"] for r, o in zip(runs, by) if rms(o["jumps"]["uniform"]) >= rms(o["jumps"]["flat"])]
    error_ratio = [rms(o["uniform"]) / rms(o["flat"]) for o in by]
    error_worse = [r["name"][5:] for r, o in zip(runs, by) if rms(o["uniform"]) >= rms(o["flat"])]
    f.update(n_runs=n, jump_low=min(jump_ratio), jump_high=max(jump_ratio), jump_worse=jump_worse,
             mean_ratio=sum(error_ratio) / n, n_better=n - len(error_worse), worse=error_worse)
    checks.append((f"跳变：{n} 遍里 uniform 不比 flat 小的只有 {jump_worse}", not jump_worse))
    sentences.append(f"误差均方根平均是 flat 的 {f['mean_ratio']:.2f} 倍，{f['n_better']} 遍变小、{len(f['worse'])} 遍略大")

    # 判据 2：渲染器实际记的和离线算的逐帧相同
    worst = {"on": 0.0, "off": 0.0}
    for r in runs:
        if r["mode"] in worst:
            profile = fe.UNIFORM if r["mode"] == "on" else fe.FLAT
            for frame in r["frames"]:
                if fe.moving(frame):
                    recorded = fe.error_of(frame, None) + ((frame["cam"] - frame["assigned"]) - frame["warp"]
                                                           if frame["clamped"] else 0.0)
                    worst[r["mode"]] = max(worst[r["mode"]], abs(recorded - fe.error_of(frame, profile)))
    f["worst_on"], f["worst_off"] = worst["on"], worst["off"]
    # client_frames.csv 里的角度只写 6 位有效数字（几十度的数就是 5e-5 度），离线的那一边又拿两三个这样的数
    # 加减，所以比到 2e-4 度；关着的一边两个数是同一个 double 写出来的，逐位相同
    checks += [(f"开着的目录里实际记的和离线的 uniform 差不到 2e-4 度（最大 {f['worst_on']:.1e}）", f["worst_on"] < 2e-4),
               (f"关着的目录里实际记的就是隐帧自己的位姿（最大 {f['worst_off']:.1e}）", f["worst_off"] < 1e-9)]

    # 判据 3：接上那一拍的连续性
    cont = {}
    for d in c15:
        name = os.path.basename(d)[5:]
        path = os.path.join(d, "pose_gain_pitch.json" if os.path.exists(os.path.join(d, "pose_gain_pitch.json")) else "pose_gain_yaw.json")
        with open(path, encoding="utf-8") as fp:
            cont[name] = json.load(fp)["continuity_deg"]
    show = lambda mode: "、".join(f"{k} {v:+.2f}" for k, v in sorted(cont.items()) if re.search(r"_%s\d*$" % mode, k))
    f["cont_on"], f["cont_off"] = show("on"), show("off")
    f["within"] = [k for k, v in cont.items() if re.search(r"_on\d*$", k) and -1.0 <= v <= 1.0]
    f["n_on"] = sum(bool(re.search(r"_on\d*$", k)) for k in cont)
    checks.append((f"开着的 {f['n_on']} 遍", f["n_on"] == 6))
    sentences += [f"开着的 {f['n_on']} 遍是 {f['cont_on']} 度", f"关着的 {len(cont) - f['n_on']} 遍是 {f['cont_off']} 度",
                  f"事先定的“开着的都在 −1 到 +1 度以内”只有 {len(f['within'])} 遍过"]

    # 真模型上开和关（ab 一段）
    ab = subprocess.run([sys.executable, os.path.join(HERE, "frame_error.py"), *c15, "--section", "ab"],
                        capture_output=True, text=True, check=True).stdout
    cells = re.findall(r"\| ([^|]+?) \| n \d+，([\d.]+)，[\d.]+，[\d.]+，[\d.]+ \| n \d+，([\d.]+)，", ab)
    got = {label.strip(): (float(a), float(b)) for label, a, b in cells}
    f["jr_off"], f["jr_on"] = got["跳变 渲染器实际记的"]
    f["er_off"], f["er_on"] = got["误差 渲染器实际记的（带钳制）"]
    f["eu_off"], f["eu_on"] = got["误差 同一批画面上按 uniform 记（离线，不算钳制）"]
    f["fu_off"], f["fu_on"] = got["误差 同一批画面上按 flat 记（离线，不算钳制）"]
    clamp = re.search(r"\| 钳过的拍 \| (\d+) \| (\d+) \|", ab)
    f["cl_off"], f["cl_on"] = int(clamp.group(1)), int(clamp.group(2))
    checks.append(("ab 一段能解析出来", len(got) == 6 and bool(clamp)))
    sentences += [f"开着的 6 遍里渲染器实际记的（带钳制）的跳变均方根是 {f['jr_on']:.2f} 度，关着的 6 遍是 {f['jr_off']:.2f} 度",
                  f"在动的帧里钳过的拍：开 {f['cl_on']}、关 {f['cl_off']}"]
    return f, checks, sentences


def extra_facts(sessions):
    """RESULTS.md 里另外几处数，各是一句原样的话：模型自己转了多少（结论 6）、r60_on、俯仰、原先猜的比例、帧率、
    码率和链路。都从原始记录现算。"""
    import csv
    import re
    out = {}
    gain = {}
    for d in c15_runs():
        axis = "pitch" if os.path.exists(os.path.join(d, "pose_gain_pitch.json")) else "yaw"
        with open(os.path.join(d, f"pose_gain_{axis}.json"), encoding="utf-8") as fp:
            g = json.load(fp)
        gain[os.path.basename(d)[5:]] = (g["turned_chained_median_deg"], g["turned_declared_median_deg"])
    # 稳态转过的角度：12 月 13 日 G3 的量法（链式，中位数 / 声明）
    ratios = sorted(m / n for m, n in gain.values())
    out["增益的范围"] = "是声明的 %.2f 到 %.2f 倍" % (ratios[0], ratios[-1])
    ratio = lambda k: "%.2f" % (gain[k][0] / gain[k][1])
    three = lambda kind: "、".join(ratio("%s_%s" % (k, kind)) for k in ("a", "b", "c"))
    out["增益的逐遍"] = "右转 20 度三遍开 %s、关 %s；左转 40 度开 %s、关 %s；右转 60 度开 %s、关 %s；俯仰 15 度开 %s、关 %s" % (
        three("on"), three("off"), ratio("l40_on"), ratio("l40_off"), ratio("r60_on"), ratio("r60_off"), ratio("p_on"), ratio("p_off"))
    with open(os.path.join(G3, "turn_p", "pose_gain_pitch.json"), encoding="utf-8") as fp:
        g3_pitch = json.load(fp)["turned_chained_median_deg"]
    out["俯仰"] = "俯仰 15 度两遍只转到 %.1f 度、%.1f 度（稳态，链式），12 月 13 日那一遍是 %.1f 度" % (
        gain["p_on"][0], gain["p_off"][0], g3_pitch)

    # r60_on：形状那一行和它的时间序列
    shape = section("shape")
    row = [l for l in shape if l.startswith("| turn_r60_on |")]
    cells = re.findall(r"-?\d+%", row[0]) if row else []
    # 表里印的是半角的负号，RESULTS.md 的句子里是全角的
    out["r60_on 的形状"] = "第 0 到 3 张中位数走到 " + "、".join(c.replace("-", "−") for c in cells) if len(cells) == 4 else False
    with open(os.path.join(HERE, "turn_r60_on", "pose_gain_yaw.csv"), newline="") as fp:
        rows = list(csv.DictReader(fp))
    chained = [(int(r["beat"]), float(r["chained_deg"])) for r in rows]
    beat, peak = max(chained, key=lambda t: t[1])
    half = [c for b, c in chained if b <= beat + 30][-1]                # 60 赫兹，半秒
    pairs = [float(r["pair_ncc"]) for r in rows if int(r["beat"]) >= beat - 60]
    out["r60_on 的退回"] = "画面到 %.1f 度（第 %d 拍），半秒后 %.1f 度，之后停在 %.1f 度" % (peak, beat, half, chained[-1][1])
    out["r60_on 的互相关"] = "从转向前起相邻两张的互相关最低 %.2f" % min(pairs)

    # 帧率
    at60 = sum(float(s["fps_mean"]) >= 59.9 for s in sessions.values())
    low = [float(s["fps_mean"]) for s in sessions.values() if float(s["fps_mean"]) < 59.9]
    und = [(name[5:], int(s["underruns"])) for name, s in sorted(sessions.items()) if int(s["underruns"])]
    out["帧率"] = "%d 遍里帧率到 60.0 的 %d 遍，其余 %d 遍在 %.1f 到 %.1f 之间；欠载 %s" % (
        len(sessions), at60, len(low), min(low), max(low), "、".join("%s %d 次" % u for u in und))
    out["帧率（我的错）"] = "另有 %d 遍在 %.1f 到 %.1f 之间" % (len(low), min(low), max(low))
    with open(os.path.join(HERE, "invalid", "turn_l40_off_slow43", "client_session.csv"), newline="") as fp:
        bad = list(csv.DictReader(fp))[0]
    out["作废的那一遍"] = "`l40_off` 第一遍只有 %.1f 帧每秒" % float(bad["fps_mean"])

    # 原先猜的比例
    fit = "\n".join(section("fit"))
    guess = re.search(r"最先猜的（0，0.25，0.6，1）([\d.]+) 度", fit)
    uni = re.search(r"uniform ([\d.]+) 度，最小二乘", fit)
    out["原先猜的比例"] = bool(guess and uni) and "跳变残差的均方根 %s 度对 uniform 的 %s 度" % (guess.group(1), uni.group(1))

    # 码率（pod 上桥接的日志）和链路
    log = read("bridge_q40.log")
    hits = re.findall(r"disconnected; (\d+) frames and ([\d.]+) MB sent so far", log)
    frames, mb = int(hits[-1][0]), float(hits[-1][1])
    out["码率"] = "%d 次断开一共 %d 帧、%.1f MB，平均一帧 %.1f KB，16 帧每秒是 %.2f MB/s" % (
        len(hits), frames, mb, mb * 1e3 / frames, mb / frames * 16)
    rates = re.findall(r"^3000000 字节 [\d.]+ 秒 ([\d.]+) MB/s$", read("link_rate.txt"), re.M)
    out["链路"] = "、".join(rates)

    # 接上那一拍：关着的符号（事先写的是“关着的都是负的”）；开和关的绝对值平均。两列是不同的画面，只能粗看
    cont = {}
    for d in c15_runs():
        name = os.path.basename(d)[5:]
        axis = "pitch" if os.path.exists(os.path.join(d, "pose_gain_pitch.json")) else "yaw"
        with open(os.path.join(d, f"pose_gain_{axis}.json"), encoding="utf-8") as fp:
            cont[name] = json.load(fp)["continuity_deg"]
    off = sorted((k, v) for k, v in cont.items() if re.search(r"_off\d*$", k))
    on = sorted((k, v) for k, v in cont.items() if re.search(r"_on\d*$", k))
    positive = [(k, v) for k, v in off if v > 0]
    out["关着的符号"] = "关着的 %d 遍里 %d 遍是负的%s" % (
        len(off), len(off) - len(positive), "，" + "、".join("`%s` 是 %+.2f 度" % kv for kv in positive) if positive else "")
    out["连续性的平均"] = "开着的绝对值平均 %.2f 度、关着的 %.2f 度，%d 对里开着更接近 0 的 %d 对" % (
        sum(abs(v) for _, v in on) / len(on), sum(abs(v) for _, v in off) / len(off), len(on),
        sum(abs(vn) < abs(vo) for (_, vo), (_, vn) in zip(off, on)))
    return out


def main():
    results = read("RESULTS.md")

    # 1. frame_error.py 的每一段：每一行都要在 RESULTS.md 里
    for name in ("shape", "turns", "jumps", "ab", "fit"):
        lines = [l for l in section(name) if l.strip()]
        need(f"{name}：这一段有内容", len(lines) >= 2)
        for line in lines:
            need(f"{name} 的「{line[:40]}…」", line in results)

    # 2. 每一遍的会话记录：构建号、帧率、欠载、丢块；结论里的数现算（compute_facts）
    import csv
    sessions = {}
    for path in sorted(glob.glob(os.path.join(HERE, "turn_*", "client_session.csv"))):
        name = os.path.basename(os.path.dirname(path))
        with open(path, newline="") as f:
            sessions[name] = list(csv.DictReader(f))[0]
    need("真模型上的对照至少 12 遍", len(sessions) >= 12)
    need("RESULTS.md 里写了构建号", all(f"`{b}`" in results for b in sorted({s["client_build"] for s in sessions.values()})))
    facts, checks, sentences = compute_facts(sessions)
    for what, ok in checks:
        need(what, ok)
    for line in sentences:
        need(f"RESULTS.md 里有「{line[:60]}」", line in results)
    for row in facts["session_rows"]:
        need(f"RESULTS.md 的会话表里有「{row[:50]}」", row in results)

    # 2b. 另外几处数（extra_facts），每句原样在
    for what, text in extra_facts(sessions).items():
        need(f"RESULTS.md 里有「{text}」（{what}）", bool(text) and text in results)
    state = read("machine_state.txt")
    need("machine_state.txt 里记了电量和电源状态", "46%; discharging" in state and "load averages" in state)

    # 3. 推上去的四个文件：在测量的提交上取，sha1 的前 12 位要和 RESULTS.md 里写的一样
    import hashlib
    for rel in ("bridge/bridge.py", "protocol/wire.py", "bridge/apply_engine_patch.sh", "bridge/record_chunks.py"):
        blob = subprocess.run(["git", "-C", ROOT, "show", f"{PUSHED_BUILD}:{rel}"], capture_output=True, check=True).stdout
        sha = hashlib.sha1(blob).hexdigest()[:12]
        need(f"{rel} 在 {PUSHED_BUILD} 上的 sha1 {sha} 写在 RESULTS.md 里", f"`{sha}`" in results)

    # 5. 两个量具的自检
    for tool in (os.path.join(HERE, "frame_error.py"), os.path.join(G3, "pose_gain.py")):
        proc = subprocess.run([sys.executable, tool, "--selftest"], capture_output=True, text=True)
        need(f"{os.path.basename(tool)} 的自检", proc.returncode == 0 and "[FAIL]" not in proc.stdout)
    proc = subprocess.run(["bash", "-n", os.path.join(HERE, "run_turns.sh")], capture_output=True, text=True)
    need("run_turns.sh 语法没错", proc.returncode == 0)

    # 6. 图都在
    for name in ("four_frames_on_vs_off.jpg", "four_frames_crop.jpg"):
        path = os.path.join(HERE, "images", name)
        need(f"images/{name} 在，是 JPEG", os.path.exists(path) and open(path, "rb").read(3) == b"\xff\xd8\xff")
        need(f"RESULTS.md 里提到了 {name}", name in results)
    for d in c15_runs():
        need(f"{os.path.basename(d)} 里有接上的拼图", len(glob.glob(os.path.join(d, "catchup_*.jpg"))) == 1)

    for what in missing:
        print("MISSING:", what)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
