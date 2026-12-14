#!/usr/bin/env python3
"""核对 2026-12-15_C18b_model/RESULTS.md 里的数：对着 build.txt、drone_test.txt、e2e_*.txt、drone_asset.txt、o5m_tests.txt、
negative_test.txt、silhouette.txt、shots/ 里的 stdout 和 client_session.csv、ab/ 里的 summary.txt、client_session.csv 和
machine_state.txt。最后一行应是 MISSING: 0。只用标准库；silhouette.txt 是 images.py 事先写好的（要用当时的 PNG，不进 git），
这里核对它的每一行都逐字在正文里，开头两行再对着渲染器的日志。"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = ("model_1", "model_2", "model_3", "nodrone_1", "nodrone_2", "nodrone_3", "nopost_1", "nopost_2", "nopost_3")
PIVOT = (r"桨的枢轴 (\S+)：在机体的 \(([+-][0-9.]+) ([+-][0-9.]+) ([+-][0-9.]+)\) 米，对到 (\d) 号电机（([^)]+)），"
         r"半径 ([0-9.]+) 米，桨盘在枢轴上方 ([0-9.-]+) 毫米，转轴离竖直 ([0-9.]+) 度")
PIVOT_SILHOUETTE = re.compile(r"(\S+) 在 \(([+-][0-9.]+), ([+-][0-9.]+), ([+-][0-9.]+)\) 米，(\d) 号电机（([^)]+)），"
                                  r"半径 ([0-9.]+) 米，桨盘在枢轴上方 ([0-9.-]+) 毫米，离竖直 ([0-9.]+) 度")     # silhouette.txt 里的写法
ITEM10 = ("停着（左杆）：像素 311.5 314.5 到 347.5 347.5；解析 310.906 314.231 到 348.433 347.552",
          "90 度（左杆）：像素 264.5 326.5 到 398.5 329.5；解析 264.37 326.288 到 399.354 330.211",
          "45 度：左杆右半比左半低 11.3103 个像素，右杆右半比左半低 -11.2535 个像素",
          "桨盘：灰像素 2833 个，解析的圆盘 3122.63 个像素（去掉桨叶盖住的部分以前）；中心 (331.38, 329.799)，毂的投影 (332.672, 328.226)",
          "桨盘：灰像素 2840 个，解析的圆盘 3122.63 个像素（去掉桨叶盖住的部分以前）；中心 (500.21, 329.765)，毂的投影 (498.884, 328.226)")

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

    # ---- 构建 ----
    m = re.fullmatch(r"构建：([0-9a-f]+)\s*", read("build.txt"))
    need("build.txt 里有构建的哈希", m is not None)
    build = m.group(1) if m else ""
    need(f"正文写了构建 {build}", f"构建 `{build}`" in text)
    test = read("drone_test.txt")
    need(f"drone_test.txt 是构建 {build}", f"# 构建：{build}；" in test)
    need(f"o5m_tests.txt 是构建 {build}", f"构建 {build}" in read("o5m_tests.txt"))
    for name in ("e2e_moltenvk.txt", "e2e_kosmickrisp.txt"):
        need(f"{name} 是构建 {build}", f"构建 {build}" in read(name))
    for parts in [("shots", n) for n in os.listdir(os.path.join(HERE, "shots")) if os.path.isdir(os.path.join(HERE, "shots", n))] + \
                 [("ab", n) for n in RUNS]:
        s = session(*parts)
        need(f"{parts[0]}/{parts[1]} 的 client_build 是 {build}", s["client_build"] == build)

    # ---- 逐像素的测试 ----
    mv, _, kk = test.partition("# KosmicKrisp")
    need("drone_test.txt 有两个运行时的两段", bool(mv.strip()) and bool(kk.strip()))
    need("MoltenVK 71 项", "[PASS] drone: 71 checks" in mv and "`[PASS] drone: 71 checks`" in text)
    need("KosmicKrisp 69 项", "[PASS] drone: 69 checks" in kk and "`[PASS] drone: 69 checks`" in text)
    need("两段的验证层都是 0 条", mv.count("验证层的消息：0 条") == 1 and kk.count("验证层的消息：0 条") == 1)
    need("正文写了验证层 0 条", "各 0 条消息" in text)
    for token in ITEM10 + ("轮廓：画出来 4355 个像素，像素中心的射线碰得到长方体的 4355 个（碰得到却没画的 0 个），结论确定的像素 385782 个，其中不对的 0 个",
                           "桨：停着亮的像素 852，转起来 1837，多出来的 988"):
        need(f"两个运行时的 drone_test 里都有「{token[:24]}…」", mv.count(token) == 1 and kk.count(token) == 1)
        need(f"正文提到「{token[:24]}…」", token in text)
    need("o-5M 的 7 个回归测试全过", "100% tests passed out of 7" in read("o5m_tests.txt") and "`100% tests passed out of 7`" in text)
    negative = read("negative_test.txt")
    need("阴性测试：桨盘画错时 2 项失败", "[FAIL] drone: 2 of 71 checks failed" in negative and negative.count("[FAIL] line 1109") == 2
         and "[FAIL] drone: 2 of 71 checks failed" not in test and "`[FAIL] drone: 2 of 71 checks failed`" in text)

    # ---- 端到端 ----
    for name in ("e2e_moltenvk.txt", "e2e_kosmickrisp.txt"):
        e2e = read(name)
        need(f"{name} 是 2 条全过", "Ran 2 tests" in e2e and e2e.rstrip().endswith("OK") and "FAILED" not in e2e)
    need("正文写了两次 Ran 2 tests", text.count("`Ran 2 tests`") == 2)
    asset = read("drone_asset.txt")
    need("drone_asset.txt 是 3 条全过", "Ran 3 tests" in asset and asset.rstrip().endswith("OK") and "FAILED" not in asset)
    need("正文写了 Ran 3 tests", "`Ran 3 tests`" in text)

    # ---- 真模型的日志 ----
    log = read(os.path.join("shots", "model_12", "stdout.txt"))
    need("日志里有导入的数", "56 个部件、72268 个三角形、12 个材质、38 张贴图" in log)
    need("正文写了导入的数", "56 个部件、72,268 个三角形、12 个材质、38 张贴图" in text)
    need("日志里有摆出来的大小", "摆到机体上前后 0.700 米、左右 0.612 米、高 0.283 米（比例 0.245）" in log)
    need("正文写了摆出来的大小", "前后 0.700 米、左右 0.612 米、高 0.283 米（比例 0.245）" in text)
    pivots = re.findall(PIVOT, log)
    need("日志里有四个枢轴", len(pivots) == 4)
    if len(pivots) == 4:
        need("四个枢轴对到 4 个不同的电机", len({p[4] for p in pivots}) == 4 and "四个枢轴对到 4 个不同的电机" in text)
        for p in pivots:
            row = f"| `{p[0]}` | ({p[1]}, {p[2]}, {p[3]}) | {p[4]} 号（{p[5]}） | {p[6]} 米 | {p[7]} 毫米 | {p[8]} 度 |"
            need(f"正文里有枢轴 {p[0]} 的那一行", row.replace("-", "−") in text)          # 正文里负号是 U+2212
    silhouette = read("silhouette.txt").splitlines()
    need("silhouette.txt 有 7 行", len(silhouette) == 7)
    if len(silhouette) == 7:
        need("silhouette.txt 第一行和日志对得上", silhouette[0] == "模型摆到机体上：前后 0.700 米、左右 0.612 米、高 0.283 米")
        pieces = silhouette[1].removeprefix("枢轴：").split("；")
        matched = [PIVOT_SILHOUETTE.fullmatch(piece) for piece in pieces]
        need("silhouette.txt 第二行里的枢轴和日志对得上", [m.groups() if m else None for m in matched] == pivots)
        for line in silhouette[2:]:
            need(f"silhouette.txt 的这一行逐字在正文：{line[:30]}…", line in text)
        env = re.search(r"每一侧落在包络外面的最多 ([0-9.]+) 个像素", silhouette[3])
        need("包络那一行读得出来，而且每一侧最多出 1 个像素", env is not None and float(env.group(1)) <= 1.0)
        width = re.search(r"量到的宽 (\d+)，是它的 ([0-9.]+) 倍", silhouette[2])
        need("宽度在判据里（对 250 的倍数在 0.8 到 1.2 之间）", width is not None and 0.8 <= float(width.group(2)) <= 1.2)

    # ---- 节拍 ----
    summary = read(os.path.join("ab", "summary.txt")).splitlines()
    need("summary.txt 有九行数", len(summary) == 11)
    rows = {}
    for line in summary[2:]:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows[cells[0]] = cells
        need(f"summary.txt 的 {cells[0]} 这一行逐字在正文", line in text)
    need("九个运行都在表里", sorted(rows) == sorted(RUNS))
    values = {}
    for name in RUNS:
        s = session("ab", name)
        cells = rows.get(name)
        need(f"{name} 在表里", cells is not None)
        values[name] = {k: float(s[k]) if s[k] else None for k in ("fps_mean", "frame_ms_p50", "frame_ms_p95", "underruns", "gpu_upload_ms_p50",
                                                                   "gpu_scene_ms_p50", "gpu_bloom_ms_p50", "gpu_composite_ms_p50",
                                                                   "gpu_frame_ms_p50")}
        if cells:
            want = [name, s["fps_mean"], f"{s['frame_ms_p50']} / {s['frame_ms_p95']}", s["underruns"]]
            for k in ("gpu_upload_ms_p50", "gpu_scene_ms_p50", "gpu_bloom_ms_p50", "gpu_composite_ms_p50", "gpu_frame_ms_p50"):
                want.append(s[k] if s[k] else "—")
            need(f"{name} 的表和 client_session.csv 一致", cells[:9] == want)
        need(f"{name} 的帧率在 59.98 以上、欠载 0", values[name]["fps_mean"] >= 59.98 and values[name]["underruns"] == 0)
        drone = name.startswith(("model", "nopost"))
        need(f"{name} 画没画无人机、开没开后处理和名字一致",
             bool(s["drone_model"]) == drone and s["post"] == ("1" if name.startswith("model") else "0")
             and (values[name]["gpu_scene_ms_p50"] is not None) == drone)
        need(f"{name} 画的是默认的模型", s["drone_model"] == ("inspire2.glb" if drone else ""))

    def span(names, key):
        v = [values[n][key] for n in names]
        return f"{min(v):.3f} 到 {max(v):.3f}"

    drawn = [n for n in RUNS if n.startswith(("model", "nopost"))]
    ranges = {"场景通道画 Inspire 2 是": span(drawn, "gpu_scene_ms_p50"),
              "整拍的 GPU 时间不画是": span([n for n in RUNS if n.startswith("nodrone")], "gpu_frame_ms_p50"),
              "画是": span(drawn, "gpu_frame_ms_p50")}
    for what, got in ranges.items():
        need(f"正文写的「{what} {got} 毫秒」", f"{what} {got} 毫秒" in text)
    need("正文写了九遍的帧率范围", f"{min(values[n]['fps_mean'] for n in RUNS):.2f} 到 {max(values[n]['fps_mean'] for n in RUNS):.2f}" in text)
    need("九遍的读数都是预热以后的 12 秒上下", all(11.9 <= float(session("ab", n)["duration_s"]) <= 12.1 for n in RUNS))

    # ---- 机器状态 ----
    for name in ("machine_state.txt", os.path.join("ab", "machine_state.txt")):
        state = read(name)
        m = re.search(r"模型的文件：\d+ 字节，sha256 [0-9a-f]{64}", state)
        need(f"{name} 里有模型的文件那一行", m is not None)
        if m:
            need(f"正文逐字写了 {name} 里模型的文件那一行", m.group(0) in text)
        need(f"{name} 里有最占 CPU 的进程", "WindowServer" in state)

    print(f"缺 {len(missing)} 处")
    for what in missing:
        print("MISSING:", what)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
