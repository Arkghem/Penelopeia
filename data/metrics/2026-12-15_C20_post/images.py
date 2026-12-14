#!/usr/bin/env python3
"""C20：悬停那一帧的四张截图（不开后处理、只留泛光、只留色调映射、两样都要）量背景改了多少，写成 background_diff.txt；
再拼并排的图（compare_12.jpg、compare_60.jpg）。要 numpy 和 Pillow。

背景各次运行之间逐字节相同（相机不动、不重投影），机体和桨叶在动，所以只比机体周围一块（x 740–920、y 600–760）以外的地方。

用法：python3 images.py [数据目录]     默认本目录"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = (("nopost_12", "不开后处理"), ("bloom_only_12", "只留泛光（--no-tonemap）"),
            ("tone_only_12", "只留色调映射（--bloom-strength 0）"), ("both_12", "两样都要（默认）"))
BOX = (740, 600, 920, 760)        # x0, y0, x1, y1：机体和桨叶


def load(root, name):
    return np.asarray(Image.open(os.path.join(root, "images", name + ".png")).convert("RGB")).astype(int)


def stats(base, other):
    h, w, _ = base.shape
    outside = np.ones((h, w), bool)
    outside[BOX[1]:BOX[3], BOX[0]:BOX[2]] = False
    diff = np.abs(base - other).max(axis=2)
    d = diff[outside]
    total = h * w
    shift = (other - base)[outside]
    low = (base.max(axis=2) < 226)[outside]
    bins = [(1, 1), (2, 3), (4, 6), (7, 10), (11, 20), (21, 255)]
    share = [100.0 * ((d >= lo) & (d <= hi)).mean() for lo, hi in bins]
    return {
        "total": total, "outside": int(outside.sum()), "outsideShare": 100.0 * outside.sum() / total,
        "changed": 100.0 * (d > 0).mean(), "bins": share, "max": int(d.max()),
        "p95": float(np.percentile(d, 95)), "p99": float(np.percentile(d, 99)), "mean": float(d.mean()),
        "shift": shift.mean(axis=0), "lowShare": 100.0 * low.mean(), "lowChanged": 100.0 * (d[low] > 0).mean(),
        "baseMax": int(base.max()), "otherMax": int(other.max()),
        "whiteTo": int(np.median(other[outside & (base.max(axis=2) == 255)].max(axis=1))) if (outside & (base.max(axis=2) == 255)).any() else -1,
        "whiteShare": 100.0 * (outside & (base.max(axis=2) == 255)).sum() / outside.sum(),
    }


def line(name, label, s):
    b = s["bins"]
    return (f"{name}（{label}）：机体以外 {s['outside']} 个像素（占 {s['outsideShare']:.1f}%），变了的 {s['changed']:.2f}%；"
            f"差 1 的 {b[0]:.2f}%、2 到 3 的 {b[1]:.2f}%、4 到 6 的 {b[2]:.2f}%、7 到 10 的 {b[3]:.2f}%、11 到 20 的 {b[4]:.2f}%、"
            f"21 以上的 {b[5]:.2f}%；最大差 {s['max']}，p95 {s['p95']:.0f}，p99 {s['p99']:.0f}，平均 {s['mean']:.2f} 个灰阶；"
            f"三个通道平均变了 ({s['shift'][0]:+.2f}, {s['shift'][1]:+.2f}, {s['shift'][2]:+.2f})；"
            f"最大的码 {s['baseMax']} 到 {s['otherMax']}；最大的码不到 226 的像素占 {s['lowShare']:.2f}%，其中变了 {s['lowChanged']:.2f}%")


def sheet(root, out):
    imgs = {n: Image.open(os.path.join(root, "images", n + ".png")).convert("RGB") for n, _ in VARIANTS}
    w, pad = 520, 8
    col = 300 + 250 + 270 + 30
    sheetImage = Image.new("RGB", (len(imgs) * (w + pad), col), (16, 16, 16))
    for i, (n, _) in enumerate(imgs.items()):
        im = imgs[n]
        x = i * (w + pad)
        sheetImage.paste(im.resize((832, 464)).crop((150, 0, 150 + w, 300)), (x, 0))          # 整幅的一半，中间一块
        sheetImage.paste(im.crop((330, 30, 330 + w, 30 + 250)), (x, 310))                      # 云和天，1:1
        sheetImage.paste(im.crop((770, 625, 770 + 130, 625 + 115)).resize((260, 230), Image.LANCZOS), (x + 130, 570))   # 机体，2 倍
    sheetImage.save(os.path.join(root, "images", out), quality=92)
    return sheetImage.size


def sheet60(root, out):
    names = ("nopost_60", "both_60")
    w, pad = 840, 10
    sheetImage = Image.new("RGB", (len(names) * (w + pad), 464 + 10 + 260), (16, 16, 16))
    for i, n in enumerate(names):
        im = Image.open(os.path.join(root, "images", n + ".png")).convert("RGB")
        x = i * (w + pad)
        sheetImage.paste(im.resize((832, 464)), (x, 0))
        # 机体在加速中，位置各次略有不同：裁一块大一点的
        sheetImage.paste(im.crop((660, 560, 660 + 400, 560 + 260)), (x + 200, 474))
    sheetImage.save(os.path.join(root, "images", out), quality=92)
    return sheetImage.size


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    base = load(root, "nopost_12")
    lines = [f"基准：images/nopost_12.png（--no-post），和它比的是同一帧（第 12 个神经帧，悬停）的另外三张；"
             f"只比机体和桨叶以外的地方（x {BOX[0]}–{BOX[2]}、y {BOX[1]}–{BOX[3]} 以外）"]
    for name, label in VARIANTS[1:]:
        s = stats(base, load(root, name))
        lines.append(line(name, label, s))
    # 第 60 个神经帧：只留并排的图；那一帧机体在加速，背景也各次略有不同（重投影跟着时间走），不拿来量背景
    text = "\n".join(lines) + "\n"
    with open(os.path.join(root, "background_diff.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text, end="")
    print("compare_12.jpg", sheet(root, "compare_12.jpg"))
    print("compare_60.jpg", sheet60(root, "compare_60.jpg"))


if __name__ == "__main__":
    main()
