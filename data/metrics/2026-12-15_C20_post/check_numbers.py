#!/usr/bin/env python3
"""核对 2026-12-15_C20_post/RESULTS.md 里的数。

    python3 check_numbers.py

做的事：（1）拿 analyze.py 从原始的 CSV 把 summary.md 重算一遍，和留着的逐字比；（2）summary.md 的表、post_test.txt 里带
“[量]”的行、background_diff.txt 的三行、old_path.txt 和端到端的结论行，逐字在正文；（3）正文叙述里的数从原始的 CSV 重算
（帧率和 GPU 时间的范围、构建号、后处理开没开）；（4）判据的结论和重算的一致；（5）截图的 PNG 还在的话，拿 images.py
把背景的差重量一遍，对 background_diff.txt 逐字比（PNG 不进 git，没有就跳过这一步）。最后一行应是 MISSING: 0。
只用标准库（重量那一步另外要 numpy 和 Pillow）。"""
import csv
import os
import sys
from contextlib import redirect_stdout
import io

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True          # 不在数据目录里留 __pycache__
sys.path.insert(0, HERE)
import analyze  # noqa: E402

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


def num(value):
    return float(value) if value != "" else None


def main():
    text = read("RESULTS.md")

    # summary.md 是 analyze.py 从原始的 CSV 算出来的
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        analyze.main()
    regenerated = buffer.getvalue()
    stored = read("summary.md")
    need("summary.md 和 analyze.py 重算的一样", regenerated == stored)
    for line in stored.splitlines():
        if line.startswith("| `") or line.startswith("帧率不到"):
            need(f"summary.md 的这一行逐字在正文：{line[:28]}", line in text)

    # 逐像素的测试
    test = read("post_test.txt")
    mv, _, kk = test.partition("# KosmicKrisp")
    need("post_test.txt 有两个运行时的两段", bool(mv.strip()) and bool(kk.strip()))
    need("MoltenVK 53 项", "[PASS] post: 53 checks" in mv and "53 项" in text)
    need("KosmicKrisp 48 项", "[PASS] post: 48 checks" in kk and "48 项" in text)
    need("两段的验证层都是 0 条", mv.count("验证层的消息：0 条") == 1 and kk.count("验证层的消息：0 条") == 1)
    need("只有 MoltenVK 量了时间戳", "GPU 时间戳：支持" in mv and "不支持" in kk and "第 7 项跳过" in kk)
    measured = [line for line in mv.splitlines() if line.startswith("[量]")]
    need("MoltenVK 那一段有 8 行[量]", len(measured) == 8)
    for line in measured:
        need(f"MoltenVK 那一段的「{line[:30]}」逐字在正文", line in text)
    kkMeasured = [line for line in kk.splitlines() if line.startswith("[量]")]
    need("两个运行时的[量]行除了时间戳那行都相同", kkMeasured == measured[:7])
    # 测试过了不印每一项的名字，所以核的是正文对这些项的描述
    for token in ("色调映射的 CPU 版", "软阈值", "各级的尺寸", "对输入和 CPU", "7 张小图对 CPU 的同一套采样", "每一级对期望",
                  "泛光是 0 时和不开后处理逐字节相同", "不做色调映射时 1 + 0.9 夹到 255", "时间戳"):
        need(f"正文提到逐像素测试里的「{token}」", token in text)
    source = open(os.path.join(HERE, "..", "..", "..", "renderer", "test", "post_test.cpp"), encoding="utf-8").read()
    for token in ("色调映射：灰 1.0 是 0.88", "0.76 以下原样", "软阈值：1.0 过去是 0.225", "有 kBloomEnd"):
        need(f"post_test.cpp 的测试里有「{token}」", token in source)

    # 老路和端到端
    old = read("old_path.txt")
    for token in ("[PASS] warp: 42 checks", "383 项检查，0 项失败", "[PASS] drone: 36 checks", "[PASS] camera: 1237 checks",
                  "[PASS] flight: 104 checks", "[PASS] lighting: 82 checks", "[PASS] warp: 37 checks", "[PASS] drone: 34 checks"):
        need(f"old_path.txt 里有「{token}」", token in old)
    for token in ("42 项", "383 项", "36 项", "1237 项", "104 项", "82 项"):
        need(f"正文提到老路的「{token}」", token in text)
    for name in ("e2e_moltenvk.txt", "e2e_kosmickrisp.txt"):
        e2e = read(name)
        need(f"{name} 是 9 条全过", "Ran 9 tests" in e2e and e2e.rstrip().endswith("OK") and "FAILED" not in e2e)
        need(f"正文提到 {name}", name in text)
    need("正文写了端到端 9 条", "9 条全过" in text)

    # 背景的差
    diff = read("background_diff.txt").splitlines()
    data = [line for line in diff if line.startswith(("bloom_only_12", "tone_only_12", "both_12"))]
    need("background_diff.txt 有三行数", len(data) == 3)
    for line in data:
        need(f"background_diff.txt 的每一行逐字在正文：{line[:16]}", line in text)
    shots = os.path.join(HERE, "images")
    pngs = ["nopost_12", "bloom_only_12", "tone_only_12", "both_12"]
    if all(os.path.exists(os.path.join(shots, n + ".png")) for n in pngs):
        import images
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            images.main()
        again = buffer.getvalue().split("\n\n")[0] if "\n\n" in buffer.getvalue() else buffer.getvalue()
        need("背景的差拿 PNG 重量一遍，和 background_diff.txt 一样", again.strip() == read("background_diff.txt").strip())

    # 截图的会话和 stdout
    names = ("nopost_12", "bloom_only_12", "tone_only_12", "both_12", "nopost_60", "both_60", "hud_60")
    for name in names:
        parts = ("shots", name)
        if not os.path.exists(os.path.join(HERE, *parts, "client_session.csv")):
            need(f"shots/{name} 有 client_session.csv", False)
            continue
        s = session(*parts)
        out = read(os.path.join("shots", name, "stdout.txt"))
        need(f"{name} 的构建在正文", s["client_build"] in text and s["client_build"] == "d480749")
        need(f"{name} 停在清单说的神经帧上", ("神经帧 12，" in out) == name.endswith("12") and ("神经帧 60，" in out) == name.endswith("60"))
        posting = name != "nopost_12" and name != "nopost_60"
        need(f"{name} 的 post 对得上", s["post"] == ("1" if posting else "0"))
        need(f"{name} 的 stdout 里后处理那一行对得上", ("后处理：开" in out) == posting and ("后处理：关" in out) == (not posting))
        need(f"{name} 的色调映射那一行对得上", ("不做色调映射" in out) == (name == "bloom_only_12"))
        need(f"{name} 是头盔", s["drone_model"] == "DamagedHelmet.glb")

    # 节拍和 1664x928
    for folder, variants in (("ab", [f"{v}_{i}" for i in (1, 2, 3) for v in ("nopost", "post")]), ("big", ["nopost_1664", "post_1664"])):
        for name in variants:
            s = session(folder, name)
            need(f"{folder}/{name} 的构建在正文", s["client_build"] in text and s["client_build"] == "d480749")
            need(f"{folder}/{name} 帧率不低于 59.98、没有欠载", float(s["fps_mean"]) >= 59.98 and s["underruns"] == "0")
            need(f"{folder}/{name} 是 14 秒（预热之后 12 秒 720 拍）", s["presented_frames"] == "720" and abs(float(s["duration_s"]) - 12.0) < 0.05)
            posting = name.startswith("post")
            need(f"{folder}/{name} 的 post 对得上", s["post"] == ("1" if posting else "0"))
            if posting:
                need(f"{folder}/{name} 的泛光和场景有数", s["gpu_bloom_ms_p50"] != "" and s["gpu_scene_ms_p50"] != "")
            else:
                need(f"{folder}/{name} 的泛光留空、场景有数", s["gpu_bloom_ms_p50"] == "" and s["gpu_scene_ms_p50"] != "")

    fps = [float(session(folder, name)["fps_mean"]) for folder, names in (("ab", [f"{v}_{i}" for i in (1, 2, 3) for v in ("nopost", "post")]),
                                                                      ("big", ["nopost_1664", "post_1664"])) for name in names]
    need(f"正文写了帧率的范围 {min(fps):.2f} 到 {max(fps):.2f}", f"{min(fps):.2f} 到 {max(fps):.2f}" in text)
    bloom = float(session("big", "post_1664")["gpu_bloom_ms_p50"])
    need(f"正文写了 1664x928 上泛光的 p50 {bloom:.3f} 毫秒", f"泛光的 p50 **{bloom:.3f}**" in text)
    state = read("machine_state.txt")
    import re
    m = re.search(r"load averages: ([\d.]+ [\d.]+ [\d.]+)", state)
    need("machine_state.txt 里有负载", m is not None)
    if m:
        need("负载照抄进正文", m.group(1) in text)
    need("构建号 d480749 在正文", "d480749" in text)
    need("build.txt 也是 d480749", read("build.txt").strip().endswith("d480749"))
    for name in ("compare_12.jpg", "compare_60.jpg"):
        path = os.path.join(HERE, "images", name)
        need(f"images/{name} 存在且是 JPEG", os.path.exists(path) and open(path, "rb").read(3) == b"\xff\xd8\xff")
        need(f"正文提及 {name}", name in text)

    for item in missing:
        print("MISSING:", item)
    print(f"MISSING: {len(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
