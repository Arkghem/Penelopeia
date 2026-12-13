#!/usr/bin/env python3
"""把 RESULTS.md 里的数对着同目录的原始记录逐个核对。最后一行应是 MISSING: 0。

用法：python3 check_numbers.py
核这些：tables.py 的每一段（表和要点句）现算一遍，要求逐字都在 RESULTS.md 里；组内过渡的表（group_transition.py
现算）；链路测试和 JPEG 的表；七遍的构建号、退出码、帧率；推上去的四个文件的 sha1；条纹占多少（拿 pose_gain.py
的 rotate 算）；钳制的拍数；显存的记录；回显的 frame_z 和客户端的 cam_z；两个量具的自检。纯文字的改动不归它管。
"""
import collections
import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
BUILD = "802e592"
missing = []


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


def need(what, ok):
    if not ok:
        missing.append(what)


def table(name):
    out = subprocess.run([sys.executable, os.path.join(HERE, "tables.py"), name], capture_output=True, text=True, check=True).stdout
    return out.split("\n", 2)[2].splitlines()


def main():
    results = read("RESULTS.md")

    # 1. tables.py 的每一段：每一行都要在 RESULTS.md 里
    for name in ("turns", "sessions", "bridge", "groups", "facts5min", "restart", "bridge2", "links", "conclusion"):
        lines = [l for l in table(name) if l.strip()]
        need(f"{name}：这一段有内容", len(lines) >= 2)
        for line in lines:
            need(f"{name} 的「{line[:40]}…」", line in results)
    for line in read("link_tests.txt").splitlines():
        if line.strip():
            need(f"链路测试的「{line[:40]}」", line in results)
    for line in read("jpeg_sizes.txt").splitlines():
        if line.strip():
            need(f"JPEG 的「{line[:30]}」", line in results)

    # 2. 七遍加 5 分钟的第一遍：构建号、退出码、帧率
    sessions = {}
    for path in sorted(glob.glob(os.path.join(HERE, "*", "client_session.csv"))):
        name = os.path.basename(os.path.dirname(path))
        with open(path, newline="") as f:
            sessions[name] = list(csv.DictReader(f))[0]
    need(f"一共 8 个会话的记录（六遍转向、5 分钟的两遍）", len(sessions) == 8)
    need(f"八遍的构建号都是 {BUILD}", all(s["client_build"] == BUILD for s in sessions.values()))
    need("八遍的帧率都是 60.00 到 60.02", all(60.0 <= float(s["fps_mean"]) <= 60.02 for s in sessions.values()))
    need(f"RESULTS.md 里写了构建号 `{BUILD}`", f"构建 `{BUILD}`" in results)
    for log in glob.glob(os.path.join(HERE, "jobs", "*.log")):
        text = read(os.path.relpath(log, HERE))
        if "renderer exit" in text:
            need(f"{os.path.basename(log)}：退出码 0", "renderer exit 0" in text)
        elif "渲染：" in text:                  # run_turns.sh 里 set -e，渲染器不退出码 0 就走不到分析；看它的汇总行在不在
            need(f"{os.path.basename(log)}：有渲染器的汇总行", "渲染：" in text and "播放：" in text)

    # 3. 推上去的四个文件：对着 G3 收尾时的提交（2e676c2）核。12 月 14 日 bridge.py 和 wire.py 为了 HELLO 带内参
    #    又改了，不能拿工作区里的比
    for rel, short in (("bridge/bridge.py", "8079d3c64d04"), ("protocol/wire.py", "108bfb8e2a4a"),
                       ("bridge/apply_engine_patch.sh", "3e0e7847edca"), ("bridge/record_chunks.py", "988fc5ce0794")):
        blob = subprocess.run(["git", "-C", ROOT, "show", f"2e676c2:{rel}"], capture_output=True, check=True).stdout
        digest = hashlib.sha1(blob).hexdigest()[:12]
        need(f"{rel} 的 sha1 还是 {short}（文档里写的就是推上去的那一份）", digest == short)
        need(f"RESULTS.md 里有 {rel} 的 sha1", f"`{rel}` `{short}`" in results)

    # 4. 条纹占多少：拿 pose_gain.py 的 rotate 算
    sys.path.insert(0, HERE)
    import numpy as np
    import pose_gain as pg
    ones = np.ones((464, 832), np.float32)
    keep = pg.rotate(ones, yaw=20.0)[1]
    right = 832 - 1 - int(np.flatnonzero(keep[232])[-1])          # 中线上最后一个有效像素右边的
    need("右转 20 度：右边一整条 27%", f"右边一整条占 {round(100.0 * right / 832)}%" in results and round(100.0 * right / 832) == 27)
    need("右转 20 度：连细边 32%", f"取自画面外的像素占 {round(100.0 * (1.0 - keep.mean()))}%）" in results)
    keep = pg.rotate(ones, pitch=15.0)[1]
    bottom = 464 - 1 - int(np.flatnonzero(keep[:, 416])[-1])
    need("向下看 15 度：下面 28%、连细边 31%",
         f"下面 {round(100.0 * bottom / 464)}%（连细边 {round(100.0 * (1.0 - keep.mean()))}%）" in results)
    band = pg.rotate(ones, yaw=20.0)[1]
    need("转向中途的那张图的说明和算出来的一样",
         round(100.0 * (1.0 - float(band.mean()))) == 32)

    # 5. 钳制、显存、回显的平移
    for run, beats in (("r60", 122), ("l40", 94)):
        with open(os.path.join(HERE, f"turn_{run}", "turn_summary.json"), encoding="utf-8") as f:
            need(f"{run} 钳了 {beats} 拍", json.load(f)["warp"]["clamped_beats"] == beats)
        need(f"RESULTS.md 里写了 {run} 钳了 {beats} 拍", f"{run} 有 {beats} 拍" in results)
    with open_text(os.path.join("bridge_run", "vram_200ms.csv")) as f:
        vr = list(csv.reader(f))
    used = [int(r[1]) for r in vr if len(r) > 1 and r[1].strip().isdigit()]
    need("显存加载时最高 23634 MB", max(used) == 23634 and "加载权重时最高 23634 MB" in results)
    late = collections.Counter(int(r[1]) for r in vr if r[0] >= "2026/12/13 15:24:30" and r[1].strip().isdigit()).most_common(1)[0][0]
    mid = collections.Counter(int(r[1]) for r in vr if "2026/12/13 14:33:00" <= r[0] <= "2026/12/13 15:21:00"
                              and r[1].strip().isdigit()).most_common(1)[0][0]
    need(f"生成时的显存：质量 75 是 {mid} MB、质量 20 是 {late} MB",
         f"第一个桥接是 {mid} MB、第二个是 {late} MB 上下" in results)
    with open_text(os.path.join("headless5min_q20", "client_frames.csv")) as f:
        rows = list(csv.DictReader(f))
    fz = max(float(r["frame_z"]) for r in rows if r["frame_z"])
    cz = max(float(r["cam_z"]) for r in rows[:14997])
    need(f"回显的 frame_z {fz:.2f} 对 cam_z {cz:.2f}，差 {round(100.0 * (fz / cz - 1.0))}%",
         f"回显的 `frame_z` 走了 250 秒是 {fz:.2f}，客户端自己的 `cam_z` 是 {cz:.2f}，差 {round(100.0 * (fz / cz - 1.0))}%" in results)

    # 6. 两个量具的自检
    for tool in ("pose_gain.py", "analyze_turn.py"):
        proc = subprocess.run([sys.executable, os.path.join(HERE, tool), "--selftest"], capture_output=True, text=True)
        need(f"{tool} 的自检", proc.returncode == 0 and "[FAIL]" not in proc.stdout)
    proc = subprocess.run(["bash", "-n", os.path.join(HERE, "run_turns.sh")], capture_output=True, text=True)
    proc2 = subprocess.run(["bash", "-n", os.path.join(HERE, "run_5min.sh")], capture_output=True, text=True)
    need("两个跑测的脚本语法没错", proc.returncode == 0 and proc2.returncode == 0)

    # 7. 图都在
    for name in ("streaks_mid_turn.jpg", "a_four_beats.jpg", "p_pitch_warp_242_244_246_250.jpg", "walk_5min_end.jpg"):
        path = os.path.join(HERE, "images", name)
        need(f"images/{name} 在，是 JPEG", os.path.exists(path) and open(path, "rb").read(3) == b"\xff\xd8\xff")
        need(f"RESULTS.md 里提到了 {name}", name in results)
    for run in ("a", "b", "c", "p", "r60", "l40"):
        need(f"turn_{run} 里有接上的拼图", len(glob.glob(os.path.join(HERE, f"turn_{run}", "catchup_*.jpg"))) == 1)
    need("5 分钟质量 20 那一遍里有接上的拼图", len(glob.glob(os.path.join(HERE, "headless5min_q20", "catchup_*.jpg"))) == 1)

    # 8. 阴性对照的数是从逐拍留图那份结果里抄的
    other = read(os.path.join("..", "2026-12-13_dump_beats", "RESULTS.md"))
    need("湖的回放 33.87 对 16.50 分贝在逐拍留图的结果里和这里写得一样",
         "33.87 分贝" in other and "16.50 分贝" in other and "33.87 对 16.50 分贝" in results)

    for what in missing:
        print("MISSING:", what)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
