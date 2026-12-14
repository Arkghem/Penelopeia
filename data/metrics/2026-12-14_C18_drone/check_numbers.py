#!/usr/bin/env python3
"""核对 2026-12-14_C18_drone/RESULTS.md 里的数：对着 drone_test.txt、old_path.txt、e2e_moltenvk.txt、
e2e_kosmickrisp.txt、background_diff.txt、shots/ 和 ab/ 里的 client_session.csv、machine_state.txt、images/。
最后一行应是 MISSING: 0。只用标准库；background_diff.txt 是 background_diff.py 事先写好的。"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = ("nodrone.jpg", "cube.jpg", "helmet.jpg", "helmet_big.jpg")     # PNG 只在算差的时候有，不进 git

missing = []


def need(what, ok):
    if not ok:
        missing.append(what)


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def session(*parts):
    with open(os.path.join(HERE, *parts, "client_session.csv"), newline="") as f:
        return list(csv.DictReader(f))[0]


def main():
    text = read("RESULTS.md")

    # 逐像素的测试
    test = read("drone_test.txt")
    mv, _, kk = test.partition("# KosmicKrisp")
    need("drone_test.txt 有两个运行时的两段", bool(mv.strip()) and bool(kk.strip()))
    need("MoltenVK 34 项", "[PASS] drone: 34 checks" in mv and "34 checks" in text)
    need("KosmicKrisp 32 项", "[PASS] drone: 32 checks" in kk and "32 checks" in text)
    need("两段的验证层都是 0 条", mv.count("验证层的消息：0 条") == 1 and kk.count("验证层的消息：0 条") == 1)
    need("只有 MoltenVK 量了时间戳", "GPU 时间戳：支持" in mv and "不支持" in kk and "第 9 项跳过" in kk)
    for token in ("画出来 4355 个像素，像素中心的射线碰得到长方体的 4355 个（碰得到却没画的 0 个），结论确定的像素 385782 个，其中不对的 0 个",
                  "中心 (255, 0, 0)", "漫反射：GPU (219, 143, 88)，CPU (218, 143, 88)", "金属：GPU (22, 18, 8)，CPU (22, 18, 8)",
                  "停着亮的像素 852，转起来 1837，多出来的 988", "差最多 0 个灰阶，超过 1 的像素 0 个",
                  "棋盘格：左上 (219, 219, 219)，右上 (18, 18, 17)，左下 (18, 18, 17)，右下 (219, 219, 219)",
                  "棋盘格（CPU）：左上 (219, 219, 219)，右上 (18, 18, 17)，左下 (18, 18, 17)，右下 (219, 219, 219)"):
        need(f"两个运行时的 drone_test 里都有「{token}」", mv.count(token) == 1 and kk.count(token) == 1)
    for token in ("画出来 4355 个像素，像素中心的射线碰得到长方体的 4355 个", "结论确定的 385782 个像素里不对的 0 个",
                  "中心 (255, 0, 0)", "(219, 219, 219)、(18, 18, 17)、(18, 18, 17)、(219, 219, 219)",
                  "GPU (219, 143, 88)，CPU (218, 143, 88)", "GPU 和 CPU 都是 (22, 18, 8)", "最大差 0 个灰阶",
                  "停着亮的像素 852，转起来 1837，多出来的 988"):
        need(f"正文提到「{token}」", token in text)

    old = read("old_path.txt")
    for token in ("[PASS] warp: 42 checks", "383 项检查，0 项失败", "[PASS] camera: 1237 checks", "不同的字节 0 / 6176768"):
        need(f"old_path.txt 里有「{token}」", token in old)
    for token in ("42 项全过", "不同的字节 0 / 6176768", "383 项检查、0 项失败", "1237 项"):
        need(f"正文提到「{token}」", token in text)

    # 端到端
    for name, n in (("e2e_moltenvk.txt", 6), ("e2e_kosmickrisp.txt", 3)):
        e2e = read(name)
        need(f"{name} 是 {n} 条全过", f"Ran {n} tests" in e2e and e2e.rstrip().endswith("OK") and "FAILED" not in e2e)
        need(f"正文提到 {name}", name in text)
    need("正文写了 6 条和 3 条", "6 条全过" in text and "3 条全过" in text)

    # 背景的差
    diff = read("background_diff.txt").splitlines()
    data = [line for line in diff if line.startswith(("cube", "helmet"))]
    need("background_diff.txt 有三行数", len(data) == 3)
    for line in data:
        need("background_diff.txt 的每一行逐字在正文", line in text)
    cells = {}
    for line in data:
        name = line.split("（")[0].strip()
        m = re.search(r"(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)–(\d+)，(\d+)–(\d+)\s+(\d+)\s*$", line)
        need(f"{name} 这一行读得出来", m is not None)
        if m:
            cells[name] = tuple(int(g) for g in m.groups())
    if len(cells) == 3:
        for name, c in cells.items():
            total, zero, one, more, x0, x1, y0, y1, outside = c
            need(f"{name} 的三档加起来是像素总数", zero + one + more == total == 1664 * 928)
            need(f"{name} 包围盒以外的最大差是 1", outside == 1)
        need("差 1 的像素占 9.1% 到 9.5%", all(9.1 <= round(cells[n][2] / cells[n][0] * 100, 1) <= 9.5 for n in cells)
             and round(cells["cube"][2] / cells["cube"][0] * 100, 2) == 9.53)
        need("正文写了 9.53%（147205 / 1544192）", "147205 / 1544192 = 9.53%" in text and "9.1% 到 9.5%" in text)
        need("立方体的包围盒是 121×140", cells["cube"][5] - cells["cube"][4] + 1 == 121 and cells["cube"][7] - cells["cube"][6] + 1 == 140)
        need("头盔的包围盒是 111×100", cells["helmet"][5] - cells["helmet"][4] + 1 == 111 and cells["helmet"][7] - cells["helmet"][6] + 1 == 100)
        need("头盔的数在正文", "111×100" in text and "776–886、636–735" in text and "121×140" in text and "122×140" in text)
        need("头盔占面积的 0.5%（7656 / 1544192）", round(cells["helmet"][3] / cells["helmet"][0] * 100, 1) == 0.5
             and "7656 / 1544192" in text)

    # 截图和每次的指标
    for name in IMAGES:
        path = os.path.join(HERE, "images", name)
        ok = os.path.exists(path) and open(path, "rb").read(3) == b"\xff\xd8\xff"
        need(f"images/{name} 存在且是 JPEG", ok)
        need(f"正文提及 {name}", name in text)
    need("images/ 里没有 PNG", not any(n.endswith(".png") for n in os.listdir(os.path.join(HERE, "images"))))
    shots = {n: session("shots", n) for n in ("nodrone", "cube", "helmet", "helmet_big") if os.path.exists(os.path.join(HERE, "shots", n, "client_session.csv"))}
    need("shots/ 里有四次的 client_session.csv", len(shots) == 4)
    if len(shots) == 4:
        need("四次的构建都是 451169b", all(s["client_build"] == "451169b" for s in shots.values()) and "451169b-dirty" in text)
        need("不画的那次 drone_model 是空的，其余三次不是", shots["nodrone"]["drone_model"] == ""
             and all(shots[n]["drone_model"] != "" for n in ("cube", "helmet", "helmet_big")))
        need("头盔两次都是 DamagedHelmet.glb", shots["helmet"]["drone_model"] == shots["helmet_big"]["drone_model"] == "DamagedHelmet.glb")
        need("四次都停在第 12 个神经帧上", all("神经帧 12，" in read(os.path.join("shots", n, "stdout.txt")) for n in shots))
    for name in ("cube", "helmet"):
        out = read(os.path.join("shots", name, "stdout.txt"))
        need(f"{name} 的 stdout 里有模型的那一行", "无人机：" in out)
    need("头盔是 15452 个三角形、1 个材质、5 张贴图", "15452 个三角形、1 个材质、5 张贴图" in read(os.path.join("shots", "helmet", "stdout.txt"))
         and "15452 个三角形、1 个材质、5 张贴图" in text)

    # 带不带无人机
    summary = read(os.path.join("ab", "summary.txt"))
    rows = [line for line in summary.splitlines() if line.startswith("| `")]
    need("ab/summary.txt 有六行", len(rows) == 6)
    for line in rows:
        need(f"A/B 的每一行逐字在正文：{line[:24]}", line in text)
    for i in (1, 2, 3):
        for name in (f"helmet_{i}", f"nodrone_{i}"):
            s = session("ab", name)
            need(f"{name} 的构建在正文", s["client_build"] in text and s["client_build"] == "451169b")
            need(f"{name} 帧率不低于 59.99、没有欠载", float(s["fps_mean"]) >= 59.99 and s["underruns"] == "0")
            need(f"{name} 是 12 秒 720 拍", s["presented_frames"] == "720" and abs(float(s["duration_s"]) - 12.0) < 0.01)
            cells = [f"{float(s['fps_mean']):.2f}", f"{s['frame_ms_p50']} / {s['frame_ms_p95']}", s["underruns"], s["gpu_upload_ms_p50"],
                     s["gpu_warp_ms_p50"], s["gpu_scene_ms_p50"], s["gpu_composite_ms_p50"], s["gpu_frame_ms_p50"]]
            joined = " | " + " | ".join(cells) + " |"
            need(f"{name} 的读数对得上 client_session.csv", joined in summary)
            if name.startswith("helmet"):
                need(f"{name} 的场景通道 0.21 到 0.22 毫秒、整拍 0.35 到 0.37", 0.21 <= round(float(s["gpu_scene_ms_p50"]), 2) <= 0.22
                     and 0.35 <= round(float(s["gpu_frame_ms_p50"]), 2) <= 0.37 and s["drone_model"] == "DamagedHelmet.glb")
            else:
                need(f"{name} 没有场景通道、整拍 0.10 到 0.13", s["gpu_scene_ms_p50"] == "" and s["drone_model"] == ""
                     and 0.11 <= round(float(s["gpu_frame_ms_p50"]), 2) <= 0.13)
            need(f"{name} 的间隔 p95 在 21.4 到 23.2", 21.4 <= float(s["frame_ms_p95"]) <= 23.2)
    for token in ("0.21 到 0.22 毫秒", "0.11 到 0.13 毫秒到 0.35 到 0.37 毫秒", "21.5 到 23.2 毫秒"):
        need(f"正文提到「{token}」", token in text)

    state = read(os.path.join("ab", "machine_state.txt"))
    m = re.search(r"load averages: ([\d.]+ [\d.]+ [\d.]+)", state)
    need("ab/machine_state.txt 里有负载", m is not None)
    if m:
        need("负载照抄进正文", m.group(1) in text)

    for item in missing:
        print("MISSING:", item)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
