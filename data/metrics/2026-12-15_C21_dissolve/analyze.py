#!/usr/bin/env python3
"""C21（溶解噪声）的数：剪影里丢掉的比例（整体、离轮廓 4 个像素以内的那一圈、里面）、留下来的像素上颗粒的幅度；悬停里相邻
的两拍图案变不变；带不带溶解交替各三遍的节拍；1664x928 上的时间。

读 run_c21.sh 的产物：images/ 里按拍停的三张（上屏的、_off 不做溶解的、_bg 不画无人机的），dump/seq/png 里每拍的三张和
beats.csv，ab/、big/ 里的 client_session.csv。写 summary.md、coverage.txt、seq.txt。只用 numpy 和 Pillow。

三张怎么读：_off 对 _bg 不同的像素是无人机的剪影（连它挡掉和带起的泛光）。剪影里上屏的那张和 _bg 对得上（差不到 3 个灰阶）
的是丢掉了的片元；和 _off 对得上（差不到 8 个灰阶）的是留下来、只多了颗粒的；两边都对不上的记成“其余”（轮廓上和拖影里
混在一起的）。

相邻的两拍怎么读：整幅画面不能比（换了神经帧时背景整个都变，桨每一拍都在转）。比两样，都只在“机身不动的像素”上（两拍
不做溶解的那张逐字节相同的剪影像素）：两拍丢掉的片元是不是同一批；上屏的两张差 2 个灰阶以上的有多少。差 1 个灰阶的不算：
解算的光照在两次神经帧之间还在平滑（C19 的时间常数 0.5 秒），不做溶解的那张多数像素的舍入结果不变，颗粒把亮度乘过了舍入
的边界以后上屏的那张会差 1。"""
import csv
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = ("off_1", "on_1", "off_2", "on_2", "off_3", "on_3")
BIG = ("off_1664", "on_1664")
SHOTS = ("hover_45", "body_hover_45", "turn_936", "card_hover_45")
KEYS = ("fps_mean", "frame_ms_p50", "frame_ms_p95", "underruns", "gpu_upload_ms_p50", "gpu_scene_ms_p50", "gpu_motion_ms_p50",
        "gpu_bloom_ms_p50", "gpu_composite_ms_p50", "gpu_frame_ms_p50")
COLUMNS = ("gpu_upload_ms_p50", "gpu_scene_ms_p50", "gpu_motion_ms_p50", "gpu_bloom_ms_p50", "gpu_composite_ms_p50",
           "gpu_frame_ms_p50")
HEADER = ("| 运行 | 帧率 | 间隔 p50 / p95 (ms) | 欠载 | 上传 | 景 | 模 | 泛 | 合 | 整拍 | 备注 |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|")
BAND_PX = 4          # 轮廓带：剪影里离外面不到这么多个像素的


def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def channel_diff(a, b):
    return np.abs(a - b).max(axis=2)


def erode(mask, times):
    """二值图往里缩 times 个像素（四邻域）。"""
    out = mask.copy()
    for _ in range(times):
        grown = out.copy()
        grown[1:, :] &= out[:-1, :]
        grown[:-1, :] &= out[1:, :]
        grown[:, 1:] &= out[:, :-1]
        grown[:, :-1] &= out[:, 1:]
        out = grown
    return out


def classify(on, off, bg):
    silhouette = channel_diff(off, bg) > 8
    discarded = silhouette & (channel_diff(on, bg) <= 3)
    kept = silhouette & (channel_diff(on, off) <= 8)
    inner = erode(silhouette, BAND_PX)
    band = silhouette & ~inner
    grain = channel_diff(on, off)
    return {
        "silhouette": int(silhouette.sum()),
        "discarded": int(discarded.sum()),
        "kept": int(kept.sum()),
        "other": int((silhouette & ~discarded & ~kept).sum()),
        "band": int(band.sum()),
        "band_discarded": int((band & discarded).sum()),
        "inner": int(inner.sum()),
        "inner_discarded": int((inner & discarded).sum()),
        "grain_mean": float(grain[kept].mean()) if kept.any() else float("nan"),
        "grain_max": int(grain[kept].max()) if kept.any() else 0,
        "outside_changed": int(((~silhouette) & (channel_diff(on, off) > 0)).sum()),
    }


def coverage_record(name, c):
    pct = lambda part, whole: 100.0 * part / whole if whole else float("nan")   # noqa: E731
    return (f"{name} 剪影 {c['silhouette']} 丢掉 {c['discarded']} 留下 {c['kept']} 其余 {c['other']} | "
            f"轮廓带 {c['band']} 丢掉 {c['band_discarded']} | 里面 {c['inner']} 丢掉 {c['inner_discarded']} | "
            f"颗粒平均 {c['grain_mean']:.3f} 最大 {c['grain_max']} | 剪影以外变了 {c['outside_changed']}")


def parse_coverage(path):
    """coverage.txt 的一行回到各项的数（PNG 不在了的时候 summary.md 从它重拼）。"""
    out = {}
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            if not line.strip():
                continue
            head, band, inner, grain, outside = line.split("|")
            t = head.split()      # 名字 剪影 N 丢掉 N 留下 N 其余 N
            out[t[0]] = {
                "silhouette": int(t[2]), "discarded": int(t[4]), "kept": int(t[6]), "other": int(t[8]),
                "band": int(band.split()[1]), "band_discarded": int(band.split()[3]),
                "inner": int(inner.split()[1]), "inner_discarded": int(inner.split()[3]),
                "grain_mean": float(grain.split()[1]), "grain_max": int(grain.split()[3]),   # 颗粒平均 N 最大 N
                "outside_changed": int(outside.split()[-1]),
            }
    return out


def seq_pair(a, b, same, on_a, off_a, bg_a, on_b, off_b, bg_b):
    """相邻的两拍各三张。返回 seq.txt 的一行要的数。"""
    sil_a = channel_diff(off_a, bg_a) > 8
    sil_b = channel_diff(off_b, bg_b) > 8
    body = sil_a & sil_b & (channel_diff(off_a, off_b) == 0)          # 机身不动的像素
    disc_a = sil_a & (channel_diff(on_a, bg_a) <= 3)                  # 这一拍丢掉了的片元
    disc_b = sil_b & (channel_diff(on_b, bg_b) <= 3)
    changed = disc_a ^ disc_b
    return (int(body.sum()), int((body & (channel_diff(on_a, on_b) > 2)).sum()),
            int(disc_a.sum()), int(disc_b.sum()), int(changed.sum()), int(changed[body].sum()))


SEQ_HEADER = ("前一拍 后一拍 同一张神经帧 机身不动的像素 机身里上屏的两张差2个灰阶以上 丢掉的前一拍 丢掉的后一拍 "
              "两拍丢掉的不一样 其中在机身上")


def parse_seq(path):
    """seq.txt 的一行回到 (前一拍, 后一拍, 同一张神经帧, 机身不动, 机身里差 2 以上, 丢掉 a, 丢掉 b, 不一样, 其中在机身上)。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            if not line.strip():
                continue
            t = line.split()
            rows.append((int(t[0]), int(t[1]), t[2] == "1", int(t[3]), int(t[4]), int(t[5]), int(t[6]), int(t[7]), int(t[8])))
    return rows


def seq_bullets(seq_rows):
    """summary.md 里“相邻的两拍”那几行；PNG 不在了的时候从 seq.txt 重拼，也是这几行。"""
    if not seq_rows:
        return []
    same = [r for r in seq_rows if r[2]]
    changed = [r for r in seq_rows if not r[2]]

    def span(rows, i, digits=0):
        return lo_hi([r[i] for r in rows], digits)

    out = [f"- {len(seq_rows)} 对相邻的拍，其中 {len(same)} 对放着同一张神经帧、{len(changed)} 对换了神经帧。"]
    per_beat = [v for r in seq_rows for v in (r[5], r[6])]
    out.append(f"- 丢掉的片元（上屏的那张和同一拍的背景差不到 3 个灰阶的剪影像素）：每一拍丢掉 {min(per_beat)} 到 {max(per_beat)} 个。"
               f"同一张神经帧的 {len(same)} 对里，两拍丢掉的不一样的有 {span(same, 7)} 个，落在机身不动的像素上的 "
               f"{span(same, 8)} 个（其余在桨上，桨每一拍都在转）；换了神经帧的 {len(changed)} 对里不一样的有 {span(changed, 7)} 个，"
               f"落在机身不动的像素上的 {span(changed, 8)} 个。")
    out.append(f"- 机身不动的像素（两拍不做溶解的那张逐字节相同）上，上屏的两张差 2 个灰阶以上的：同一张神经帧的 {len(same)} 对里 "
               f"{span(same, 4)} 个（每对 {span(same, 3)} 个像素里），换了神经帧的 {len(changed)} 对里 {span(changed, 4)} 个"
               f"（每对 {span(changed, 3)} 个像素里）。差 1 个灰阶的不算：解算的光照在两次神经帧之间还在平滑，颗粒把亮度乘过了舍入的边界。")
    return out


def coverage_lines(name, on, off, bg):
    c = classify(on, off, bg)
    pct = lambda part, whole: 100.0 * part / whole if whole else float("nan")   # noqa: E731
    line = coverage_record(name, c)
    text = (f"- **{name}**：剪影 {c['silhouette']} 个像素，丢掉的 {c['discarded']} 个（{pct(c['discarded'], c['silhouette']):.1f}%），"
            f"留下来的 {c['kept']} 个，其余 {c['other']} 个（{pct(c['other'], c['silhouette']):.1f}%）。"
            f"离轮廓不到 {BAND_PX} 个像素的那一圈（{c['band']} 个像素）丢掉 {pct(c['band_discarded'], c['band']):.1f}%，"
            f"里面（{c['inner']} 个像素）丢掉 {pct(c['inner_discarded'], c['inner']):.1f}%。"
            f"留下来的像素上颗粒的幅度平均 {c['grain_mean']:.2f} 个灰阶、最大 {c['grain_max']}；"
            f"剪影以外开着和不做溶解的差了 {c['outside_changed']} 个像素。")
    return line, text, c


def session(root, *parts):
    with open(os.path.join(root, *parts, "client_session.csv"), newline="") as f:
        return list(csv.DictReader(f))[0]


def table_row(name, s):
    note = "帧率不到 59.98 或者有欠载" if (float(s["fps_mean"]) < 59.98 or s["underruns"] != "0") else ""
    cells = [name, s["fps_mean"], f"{s['frame_ms_p50']} / {s['frame_ms_p95']}", s["underruns"]] + \
        [s[k] if s[k] else "—" for k in COLUMNS] + [note]
    return "| " + " | ".join(str(c) for c in cells) + " |"


def lo_hi(values, digits=3):
    values = [v for v in values if v == v]
    return f"{min(values):.{digits}f} 到 {max(values):.{digits}f}" if min(values) != max(values) else f"{values[0]:.{digits}f}"


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    img = os.path.join(root, "images")
    lines = ["# C21（溶解噪声）的数，由 analyze.py 生成", ""]
    coverage = []
    # PNG 分析完就删了（不进 git）：不在的时候 summary.md 的这几行从 coverage.txt 重拼，数不动
    have_png = all(os.path.exists(os.path.join(img, n + s + ".png")) for n in SHOTS for s in ("", "_off", "_bg"))

    # ---- 1. 剪影里丢掉的比例 ----
    lines += [f"## 剪影里丢掉的比例（按拍停的三张；轮廓带是离轮廓不到 {BAND_PX} 个像素的那一圈，coverage.txt）", ""]
    if have_png:
        for name in SHOTS:
            paths = [os.path.join(img, name + suffix + ".png") for suffix in ("", "_off", "_bg")]
            line, text, _ = coverage_lines(name, load(paths[0]), load(paths[1]), load(paths[2]))
            coverage.append(line)
            lines += [text, ""]
        with open(os.path.join(root, "coverage.txt"), "w", encoding="utf-8") as f:
            f.write("名字 剪影 丢掉 留下 其余 | 轮廓带 丢掉 | 里面 丢掉 | 颗粒平均 最大 | 剪影以外变了\n" + "\n".join(coverage) + "\n")
    elif os.path.exists(os.path.join(root, "coverage.txt")):
        for name, c in parse_coverage(os.path.join(root, "coverage.txt")).items():
            pct = lambda part, whole: 100.0 * part / whole if whole else float("nan")   # noqa: E731
            lines += [f"- **{name}**：剪影 {c['silhouette']} 个像素，丢掉的 {c['discarded']} 个（"
                      f"{pct(c['discarded'], c['silhouette']):.1f}%），留下来的 {c['kept']} 个，其余 {c['other']} 个"
                      f"（{pct(c['other'], c['silhouette']):.1f}%）。离轮廓不到 {BAND_PX} 个像素的那一圈（{c['band']} 个像素）丢掉 "
                      f"{pct(c['band_discarded'], c['band']):.1f}%，里面（{c['inner']} 个像素）丢掉 "
                      f"{pct(c['inner_discarded'], c['inner']):.1f}%。留下来的像素上颗粒的幅度平均 {c['grain_mean']:.2f} 个灰阶、"
                      f"最大 {c['grain_max']}；剪影以外开着和不做溶解的差了 {c['outside_changed']} 个像素。", ""]

    # ---- 2. 相邻的两拍图案变不变 ----
    seq_dir = os.path.join(root, "dump", "seq")
    seq_rows = []
    if not os.path.isdir(os.path.join(seq_dir, "png")) and os.path.exists(os.path.join(root, "seq.txt")):
        seq_rows = parse_seq(os.path.join(root, "seq.txt"))          # PNG 删了以后从 seq.txt 重拼
    elif os.path.exists(os.path.join(seq_dir, "beats.csv")):
        with open(os.path.join(seq_dir, "beats.csv"), newline="") as f:
            beats = [b for b in csv.DictReader(f) if b["file"].endswith(".png") and not b["file"].endswith(("_off.png", "_bg.png"))]
        frames = {int(b["beat"]): (b["chunk"], b["idx"]) for b in beats}
        order = sorted(frames)
        for a, b in zip(order, order[1:]):
            paths = {k: os.path.join(seq_dir, "png", f"beat_{beat:06d}{suffix}.png")
                     for k, beat, suffix in (("on_a", a, ""), ("off_a", a, "_off"), ("bg_a", a, "_bg"),
                                             ("on_b", b, ""), ("off_b", b, "_off"), ("bg_b", b, "_bg"))}
            if not all(os.path.exists(p) for p in paths.values()):
                continue
            on_a, off_a, bg_a, on_b, off_b, bg_b = (load(paths[k]) for k in ("on_a", "off_a", "bg_a", "on_b", "off_b", "bg_b"))
            seq_rows.append((a, b, frames[a] == frames[b]) + seq_pair(a, b, frames[a] == frames[b], on_a, off_a, bg_a, on_b, off_b, bg_b))
        with open(os.path.join(root, "seq.txt"), "w", encoding="utf-8") as f:
            f.write(SEQ_HEADER + "\n")
            for r in seq_rows:
                f.write(" ".join(str(int(v)) for v in r) + "\n")
    lines += ["## 悬停里相邻的两拍（dump/seq，seq.txt）", ""]
    if seq_rows:
        lines += seq_bullets(seq_rows)
        lines.append("")

    # ---- 3. 节拍和 1664x928 ----
    table = {}
    for title, folder, names in (("带不带溶解交替各三遍（832x464，各 14 秒；client_session.csv 的读数是预热以后的 12 秒）", "ab", RUNS),
                                 ("1664x928 上的时间", "big", BIG)):
        lines += [f"## {title}", "", HEADER]
        for name in names:
            path = os.path.join(root, folder, name, "client_session.csv")
            if not os.path.exists(path):
                continue
            s = session(root, folder, name)
            table[name] = s
            lines.append(table_row(name, s))
            want = "0.00" if name.startswith("off") else "0.50"
            if s.get("dissolve") != want:
                lines.append(f"- **{name} 的 dissolve 和名字不一致**：dissolve={s.get('dissolve')}")
        lines.append("")
    fps = [float(table[n]["fps_mean"]) for n in RUNS if n in table]
    if fps:
        lines.append(f"- 六遍的帧率 {min(fps):.2f} 到 {max(fps):.2f}，欠载合计 "
                     f"{sum(int(table[n]['underruns']) for n in RUNS if n in table)}。")
        scene = [float(table[n]["gpu_scene_ms_p50"]) for n in RUNS if n in table and table[n]["gpu_scene_ms_p50"]]
        off_frame = [float(table[n]["gpu_frame_ms_p50"]) for n in RUNS if n in table and n.startswith("off")]
        on_frame = [float(table[n]["gpu_frame_ms_p50"]) for n in RUNS if n in table and n.startswith("on")]
        # 每一遍都到 59.98 以上、没有欠载才不写“机器不空”（12 月 16 日机器空着时重跑的那一遍）
        steady = all(float(table[n]["fps_mean"]) >= 59.98 and table[n]["underruns"] == "0" for n in table)
        note = "本机的 GPU 时间只看量级，作数的在目标机器上量" if steady else "机器不空，只看量级"
        lines.append(f"- 场景通道的 GPU 时间 p50 {lo_hi(scene)} 毫秒（溶解只在片元着色器里多几十条指令，没有多通道）；整拍的 GPU 时间"
                     f"关是 {lo_hi(off_frame)} 毫秒、开是 {lo_hi(on_frame)} 毫秒（{note}）。")
        lines.append("")

    with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
