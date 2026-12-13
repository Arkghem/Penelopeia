#!/usr/bin/env python3
"""Checks RESULTS.md against the files its numbers come from.

The tables in the document are made by the scripts in this folder (training.py, compare.py, g2_table.py,
totals.py, pictures.py, criteria.py, jobs: totals.py) and sit in it between two comments that name their
file (<!-- g2_table.md --> ... <!-- /g2_table.md -->); this script checks that every block is its file as
the file is now, and the numbers the prose quotes against the JSON the scripts wrote (training.json,
compare.json, g2_table.json, totals.json, pictures.json, pictures_patch.json, criteria.json, weights.json,
smoke_cam.json, smoke_patch.json, frames.json, dupes.txt, jobs.json), each token looked for in the part of the document named with
it. With --write it puts the tables into the document as the files have them now.

    python3 check_numbers.py            # from anywhere; the last line must be "MISSING: 0"
    python3 check_numbers.py --write    # after the table scripts ran
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCKS = ("training.md", "compare.md", "g2_table.md", "totals.md", "pictures.md", "criteria.md", "frames.md", "jobs.md")
doc = (HERE / "RESULTS.md").read_text()
missing = []
FAIL = "\u00a7\u00a7\u00a7"          # what a computed token becomes when its own condition is false


def sgn(v, d=3):
    return "%+.*f" % (d, v)


def num(v, d=3):
    return "%.*f" % (d, v)


def check(where, text, *tokens):
    miss = [t for t in tokens if t not in text]
    if miss:
        missing.append((where, miss))


def render(text):
    """The document with every table block replaced by its file's content."""
    for name in BLOCKS:
        begin, end, path = f"<!-- {name} -->", f"<!-- /{name} -->", HERE / name
        if begin in text and end in text and path.is_file():
            a, b = text.index(begin) + len(begin), text.index(end)
            text = text[:a] + "\n" + path.read_text().rstrip("\n") + "\n" + text[b:]
    return text


if "--write" in sys.argv:
    (HERE / "RESULTS.md").write_text(render(doc))
    print("tables written")
    sys.exit(0)

rendered = render(doc)
for name in BLOCKS:
    if f"<!-- {name} -->\n" + (HERE / name).read_text().rstrip("\n") + f"\n<!-- /{name} -->" not in doc:
        missing.append((f"table {name}", ["the block differs from the file: run with --write"]))


def load(name):
    return json.loads((HERE / name).read_text())


def part(title, until=None):
    """The prose under a heading, up to the next heading of its level or `until`, without the tables."""
    level = len(title) - len(title.lstrip("#"))
    start = rendered.index("\n" + title + "\n") + 1
    rest = rendered[start:]
    stop = re.search(r"\n#{1,%d} " % level, rest)
    text = rest[:stop.start()] if stop else rest
    if until and until in text:
        text = text[:text.index(until)]
    for name in BLOCKS:
        text = re.sub(r"<!-- " + re.escape(name) + r" -->.*?<!-- /" + re.escape(name) + r" -->", "", text, flags=re.S)
    return text.replace("\u2212", "-")


T = {r["name"]: r for r in load("training.json")}                    # cam1..cam4, pilot4, wrong4
G = load("g2_table.json")                                            # the evaluations: arm, alpha, scene, context
W = load("weights.json")["weights"]
S, S0 = load("smoke_cam.json"), load("smoke_patch.json")
P, P0 = load("pictures.json"), load("pictures_patch.json")
TOT = load("totals.json")
K = load("criteria.json")
C = {r["name"]: r for r in load("compare.json")}
J = load("jobs.json")
FR = load("frames.json")                                   # the whole frames (frames.py, on the pod)
REF = FR["_reference"]
DUP = (HERE / "dupes.txt").read_text()
OLD = json.loads((HERE.parent / "2026-12-13_D1_context" / "g2.json").read_text())     # the patch entry's G2 (D1-c's summary)
ARMS = (1, 2, 3, 4)


def g(n, alpha, scene, context):
    """One evaluation's row."""
    return [r for r in G if r["arm"] == n and r["alpha"] == alpha and r["scene"] == scene and r["context"] == context][0]


def follow(n, alpha, scene, kind="wall"):
    return [g(n, alpha, scene, c)["follow"][kind] for c in ("0", "full")]


def keep(n, alpha, scene):
    """(context 0, context full), each (rho, PSNR)."""
    a, b = g(n, alpha, scene, "0"), g(n, alpha, scene, "full")
    return (a["keep_rho"], a["keep_psnr"]), (b["keep_rho"], b["keep_psnr"])


def ratio(name, step=1200, wrong=False):
    e = [e for e in T[name]["evals"] if e["step"] == step][0]
    return e["wrong_ratio"] if wrong else e["ratio"]


def pic(run, key, context=None):
    rows = [r for r in P[run] if context is None or r["context"] == context]
    return sorted(r[key] for r in rows)[len(rows) // 2]


def list_of(values, digits=3, signed=True, sep=" 和 "):
    return sep.join((sgn if signed else num)(v, digits) for v in values)


def fr(n, alpha, scene, context, key):
    """frames.json: one evaluation's median. The wall is read with the window full, stonehenge with its one context."""
    return FR[f"cam{n}{'' if alpha == 1 else f'_a{alpha}'}_{scene}"][context][key]


FRAME_ROWS = [(n, a, s, c) for n in ARMS for a in (1, 2, 4) for s, c in (("heldout", "full"), ("stonehenge", "0"))]


def frame_range(key):
    values = [fr(*r, key) for r in FRAME_ROWS]
    return f"{min(values):.1f} 到 {max(values):.1f}"


def one_decimal(key, n=ARMS):
    return "、".join(f"{fr(a, 1, 'stonehenge', '0', key):.1f}" for a in n)


# ---- 结论 -------------------------------------------------------------------------------------------------
c = part("## 结论")
lattice_wall = g(2, 4, "heldout", "0")["wall_periodic"] + g(2, 4, "heldout", "full")["wall_periodic"]
lattice_stone = g(2, 4, "stonehenge", "0")["wall_periodic"] + g(2, 4, "stonehenge", "full")["wall_periodic"]
weak = [v for n in (1, 3, 4) for v in follow(n, 1, "heldout")]
check("结论 1", c, f"长城上 24 张里 {lattice_wall} 张成了 16 像素的点阵" if lattice_wall == 24 else FAIL,
      f"巨石阵上 28 张里 {lattice_stone} 张" if lattice_stone == 28 else FAIL)
check("结论 2", c, sgn(follow(2, 1, "heldout")[0]), sgn(follow(2, 1, "heldout")[1]), sgn(min(weak)), sgn(max(weak)),
      f"PSNR 是 {keep(2, 1, 'heldout')[0][1]:.1f} dB 和 {keep(2, 1, 'heldout')[1][1]:.1f} dB",
      list_of(follow(2, 2, "heldout")), f"PSNR {keep(2, 2, 'heldout')[0][1]:.1f} 和 {keep(2, 2, 'heldout')[1][1]:.1f} dB",
      list_of(follow(2, 4, "heldout")), f"PSNR {keep(2, 4, 'heldout')[0][1]:.1f} 和 {keep(2, 4, 'heldout')[1][1]:.1f} dB")
check("结论 3", c, *[f"{ratio(f'cam{n}'):.2f}" for n in ARMS], f"{ratio('pilot4'):.2f}", f"{ratio('wrong4'):.2f}",
      f"{ratio('cam3', wrong=True):.2f}", f"{ratio('wrong4', wrong=True):.2f}")
t1 = TOT["camera"]["heldout"]["强度 1"]
check("结论 4", c, f"只标出 {g(2, 1, 'heldout', '0')['wall_covered'] + g(2, 1, 'heldout', 'full')['wall_covered']} 张" if g(2, 1, "heldout", "0")["wall_covered"] + g(2, 1, "heldout", "full")["wall_covered"] == 1 else FAIL,
      f"Q 的中位数 {num(pic('cam2_heldout', 'Q_wall'))}", f"粗糙比 {pic('cam2_heldout', 'wall'):.2f}",
      f"中位数 {sgn(C['cam2']['picture']['kept_median'])}", f"96 张墙里两个量盖着 {t1['covered_two']} 张" if t1["pictures"] == 96 else FAIL,
      f"结构没了的 {t1['gone']} 张", f"{TOT['reference']['pairs']} 对里 {TOT['reference']['under']} 对在 0.5 以下",
      "全在长城上" if all(v["under"] == 0 for k, v in TOT["reference"]["by_scene"].items() if k.startswith("stonehenge")) else FAIL)
check("结论 5", c, "按字面 cam2 过" if K["cam2"]["criterion_1_as_written"] else FAIL, "加上 K 不过" if not K["cam2"]["criterion_1_with_k"] else FAIL,
      "第 2 条只有 cam3 过" if [n for n in ("cam1", "cam2", "cam3", "cam4") if K[n]["criterion_2"]] == ["cam3"] else FAIL,
      sgn(K["cam3"]["follow_wall"]["0"]))

# ---- 结论（13 日补的整幅看，在上面第 7 条）--------------------------------------------------------------------------------
c = part("## 结论")
check("结论 7", c, f"是 {frame_range('wall_own_out')} dB", f"（{frame_range('own_zero')} dB）",
      f"216 对里 {REF['heldout:full']['under_20']} 对在 20 dB 以下")

# ---- 烟测 -------------------------------------------------------------------------------------------------
c = part("## 接法")
check("接法", c, "13 条小模型测试", f"均方根 {S['camera_rms']:.3f}", f"权重 {S['linear_weight_rms']:.4f}", f"向量 {S['embedding_rms']:.3f}",
      f"cam_scale 是 {min(S['film_rms']['scale']):.3f} 到 {max(S['film_rms']['scale']):.3f}", f"cam_shift 是 {min(S['film_rms']['shift']):.3f} 到 {max(S['film_rms']['shift']):.3f}",
      f"q {S['channels_rms'][0]:.3f}", f"天空 {S['channels_rms'][1]:.3f}", f"{S['channels_rms'][2]:.4f} 和 {S['channels_rms'][3]:.4f}",
      f"均方根是 {S['depth_rms_per_weight_rms']:.3f}", f"每秒 {S['samples_per_s']:.2f} 个样本，第 0 层的入口也是 {S0['samples_per_s']:.2f}",
      f"峰值显存 {S['peak_mem_gb']:.1f} GB，第 0 层的入口 {S0['peak_mem_gb']:.1f} GB",
      "逐位相同（差是 0" if S["zero_weights_max_abs"] == 0 and S["scale_zero_max_abs"] == 0 and S["base_vs_base_max_abs"] == 0 else FAIL)

# ---- 训练 -------------------------------------------------------------------------------------------------
c = part("## 训练")
rates = [T[f"cam{n}"]["samples_per_s"] for n in (1, 2, 4)]
peaks = [T[n]["peak_gb"] for n in ("cam1", "cam2", "cam3", "cam4")]
old_peaks = [T[n]["peak_gb"] for n in ("pilot4", "wrong4")]
e = S["embedding_rms"]
share = lambda n, a: 100 * (W[f"cam{n}"]["added_rms"] if a == 1 else W[f"cam{n}"]["added_rms_scaled"][str(a)]) / e  # noqa: E731
check("训练", c, f"每秒 {min(rates):.3f} 到 {max(rates):.3f} 个样本", f"cam3 {T['cam3']['samples_per_s']:.3f}",
      f"峰值显存 {max(peaks):.1f} GB", f"第 0 层的入口 {min(old_peaks):.1f} 到 {max(old_peaks):.1f} GB",
      list_of([W[f"cam{n}"]["norm"] for n in ARMS], 1, False, sep="、"), f"{W['pilot4']['norm']:.1f} 和 {W['wrong4']['norm']:.1f}",
      f"（{e:.3f}）的 " + "、".join(f"{share(n, 1):.1f}%" for n in ARMS),
      "、".join(f"{share(n, 2):.1f}%" for n in ARMS), "、".join(f"{share(n, 4):.1f}%" for n in ARMS),
      *[f"cam{n} {ratio(f'cam{n}'):.2f}" for n in ARMS], f"{ratio('pilot4'):.2f}", f"{ratio('wrong4'):.2f}",
      f"{ratio('cam2', 800):.2f}")

# ---- G2 --------------------------------------------------------------------------------------------------
c = part("## G2：合成的那堵墙")
a2 = [follow(n, 2, "heldout") for n in (1, 3, 4)]
check("G2 长城", c, list_of(follow(1, 1, "heldout")), list_of(follow(2, 1, "heldout")), list_of(follow(3, 1, "heldout")), list_of(follow(4, 1, "heldout")),
      list_of(follow(2, 2, "heldout")), f"+{min(v for p in a2 for v in p):.3f} 到 +{max(v for p in a2 for v in p):.3f}",
      list_of(follow(1, 4, "heldout")), list_of(follow(2, 4, "heldout")), list_of(follow(3, 4, "heldout")), list_of(follow(4, 4, "heldout")),
      f"ρ {g(2, 1, 'heldout', '0')['keep_rho']:.3f} 和 {g(2, 1, 'heldout', 'full')['keep_rho']:.3f}", f"PSNR {g(2, 1, 'heldout', '0')['keep_psnr']:.1f} 和 {g(2, 1, 'heldout', 'full')['keep_psnr']:.1f} dB",
      "唯一过 +0.10 的" if all(max(follow(n, 1, "heldout")) < 0.10 for n in (1, 3, 4)) and min(follow(2, 1, "heldout")) >= 0.10 else FAIL)
stone1 = {n: follow(n, 1, "stonehenge")[0] for n in ARMS}
check("G2 巨石阵", c, *[f"cam{n} {stone1[n]:+.2f}" for n in ARMS], f"ρ {g(2, 1, 'stonehenge', '0')['keep_rho']:.2f}", f"PSNR {g(2, 1, 'stonehenge', '0')['keep_psnr']:.1f} dB",
      f"强度 2 是 {follow(2, 2, 'stonehenge')[0]:+.2f}", f"强度 4 是 {follow(2, 4, 'stonehenge')[0]:+.2f}",
      "比在长城上高" if stone1[2] > follow(2, 1, "heldout")[0] else FAIL)
layout2 = max(follow(2, 4, "heldout", "layout") + follow(2, 2, "heldout", "layout"))
layout_others = max(v for n in (1, 3, 4) for a in (1, 2, 4) for v in follow(n, a, "heldout", "layout"))
check("G2 布局", c, f"cam2 的 {sgn(layout2)}（强度 4）和 {sgn(max(follow(2, 2, 'heldout', 'layout')))}（强度 2）", "都在 +0.05 以下" if layout_others < 0.05 else FAIL)

# ---- 画面 ------------------------------------------------------------------------------------------------
c = part("## 画面")
two = [g(n, 1, "heldout", "0")["wall_covered"] + g(n, 1, "heldout", "full")["wall_covered"] for n in (1, 3, 4)]
gone = [g(n, 1, "heldout", "0")["wall_gone"] + g(n, 1, "heldout", "full")["wall_gone"] for n in (1, 3, 4)]
check("画面", c, "24 张里 0、0、5 张" if two == [0, 0, 5] else FAIL, "24、19、24 张" if gone == [24, 19, 24] else FAIL,
      f"（K {sgn(C['cam2']['picture']['kept_median'])}）", f"跟随 {sgn(follow(2, 1, 'heldout')[0])}",
      f"长城 {lattice_wall} 张里 {lattice_wall} 张带周期，巨石阵 {lattice_stone} 张里 {lattice_stone} 张" if lattice_wall == 24 and lattice_stone == 28 else FAIL,
      "长城 24 张里 24 张带周期" if P0["pilot4_heldout"] and sum(r["Q_wall"] > 0 for r in P0["pilot4_heldout"]) == 24 else FAIL,
      f"长城上 {TOT['reference']['by_scene']['heldout: against cam1_a2_heldout']['pairs']} 对里有 {TOT['reference']['by_scene']['heldout: against cam1_a2_heldout']['under']} 对",
      f"巨石阵 {TOT['reference']['by_scene']['stonehenge: against cam1_a2_stonehenge']['pairs']} 对里 {TOT['reference']['by_scene']['stonehenge: against cam1_a2_stonehenge']['under']} 对",
      "24 张有 19 到 24 张" if min(gone) == 19 and max(gone) == 24 else FAIL)

# ---- 画面（13 日补的整幅看）------------------------------------------------------------------------------------------
c = part("## 画面")
check("画面 整幅", c, f"矩形外的画面是 {frame_range('wall_own_out')} dB", f"矩形里是 {frame_range('wall_own_in')} dB",
      f"里侧对外侧是 {frame_range('edge')} 倍", f"整幅是 {frame_range('own_zero')} dB",
      f"矩形外 {one_decimal('wall_own_out')} dB", f"对自己的标签整幅 {one_decimal('own_zero')} dB", f"矩形里 {one_decimal('wall_own_in')} dB",
      f"长城 {REF['heldout:0']['pairs']} 对里中位数相同、第 10 百分位 {REF['heldout:0']['p10']:.1f} dB、20 dB 以下 {REF['heldout:0']['under_20']} 对",
      f"巨石阵 {REF['stonehenge:0']['pairs']} 对里是 {REF['stonehenge:0']['p10']:.1f} dB、{REF['stonehenge:0']['under_20']} 对",
      f"（{REF['heldout:full']['pairs'] // 2} 对里 {REF['heldout:full']['under_20']} 对）" if REF['heldout:0']['under_20'] == 0 else FAIL,
      f"中位数 {REF['heldout:full']['median']:.1f} dB，{REF['heldout:full']['pairs']} 对里 {REF['heldout:full']['under_20']} 对在 20 dB 以下")
def eval_name(r):
    """g2_table.json's row -> frames.json's evaluation."""
    return f"cam{r['arm']}{'' if r['alpha'] == 1 else '_a' + str(r['alpha'])}_{r['scene']}"


diffs = sorted(abs(FR[eval_name(r)][r["context"]]["own_zero"] - r["keep_psnr"]) for r in G)
check("画面 整幅 (对拍)", c, f"{len(diffs)} 行里差的中位数 {diffs[len(diffs) // 2]:.2f} dB，最大 {diffs[-1]:.2f} dB")

# ---- 标准 ------------------------------------------------------------------------------------------------
c = part("## 按事先定的标准")
check("标准", c, "24 张里 24 张" if K["cam2"]["wall_gone"] == 24 else FAIL, f"只有 cam3 过（{K['cam3']['keep_rho']:.3f} / {K['cam3']['keep_psnr']:.1f} dB）",
      f"cam1 是 {K['cam1']['keep_psnr']:.1f} dB", f"cam2 是 {K['cam2']['keep_psnr']:.1f} dB", f"cam4 是 {K['cam4']['keep_psnr']:.1f} dB",
      "没有组做" if not any(K[f"cam{n}"]["criterion_1_with_k"] and K[f"cam{n}"]["criterion_2"] for n in ARMS) else FAIL)

# ---- 要留意的 --------------------------------------------------------------------------------------------
c = part("## 要留意的")
r = TOT["reference"]["by_scene"]["heldout: against cam1_a2_heldout"]
check("要留意的", c, f"损失比差 {abs(ratio('cam1') - ratio('cam4')):.3f}", f"（{ratio('cam1'):.2f} 对 {ratio('cam4'):.2f}）",
      f"{ratio('cam2'):.2f} 对 {ratio('cam1'):.2f}", f"{follow(2, 1, 'heldout')[0]:+.3f} 对 {follow(1, 1, 'heldout')[0]:+.3f}",
      f"+{stone1[2]:.2f} 对 +{follow(2, 1, 'heldout')[0]:.3f}", f"（{g(2, 1, 'stonehenge', '0')['keep_psnr']:.1f} dB）",
      f"第 0 层的入口在巨石阵上是 +{OLD['pilot4_stonehenge']['follow']['wall']['no_context']:.2f}",
      f"{r['pairs']} 对里 {r['under']} 对",
      "巨石阵上一次也没有" if TOT["reference"]["by_scene"]["stonehenge: against cam1_a2_stonehenge"]["under"] == 0 else FAIL,
      "训练只跑了一遍" if J["d1cam"]["exit"] == 0 else FAIL)


c = part("## 要留意的")
check("要留意的 (第 7 条)", c,
      "224 个样本目录全同" if "stonehenge chunk-1 samples: identical 224, different 0" in DUP else FAIL,
      "114 个全同" if "heldout chunk-1 samples: identical 114, different 0" in DUP else FAIL,
      "114 个全不同" if "heldout chunk-11 samples: identical 0, different 114" in DUP else FAIL,
      f"“28 张”是 14 张" if all(r["wall_pictures"] == 14 for r in G if r["scene"] == "stonehenge") else FAIL,
      f"“112 张”是 {TOT['camera']['stonehenge']['强度 1']['pictures'] // 2} 张" if TOT["camera"]["stonehenge"]["强度 1"]["pictures"] == 112 else FAIL,
      f"{TOT['camera']['heldout']['强度 1']['pictures'] - 24} 张不同的" if TOT["camera"]["heldout"]["强度 1"]["pictures"] == 96 else FAIL)


def clock(text, pattern):
    """The HH:MM of the first time stamp after `pattern` in a job's log."""
    return re.search(re.escape(pattern) + r".*?\((\d\d:\d\d):\d\d\)", text).group(1)


first_pass = (HERE / "jobs" / "d1cam_first_pass.log").read_text()
second_pass = (HERE / "jobs" / "d1camg2.log").read_text()
c = part("## 要留意的")
check("要留意的 (时间)", c, f"（{clock(second_pass, 'camera pilot: G2 only')} 到 {clock(second_pass, 'CAM done, G2 exit codes')} UTC）",
      f"（{clock(first_pass, 'G2 with frames')} 到 {clock(first_pass, 'CAM done, G2 exit codes')} UTC）")

# ---- 任务 ------------------------------------------------------------------------------------------------
c = part("## 决定")
jobs = rendered[rendered.index("<!-- jobs.md -->"):rendered.index("<!-- /jobs.md -->")]
check("任务 (表)", jobs, *[f"| {J[name]['start']} |" for name in ("d1dsmoke", "d1cam", "d1camg2")],
      *[f"| {J[name]['exit']} |" for name in ("d1dsmoke", "d1dsmokepatch", "d1cam", "d1camg2")])

for where, miss in missing:
    print(f"MISSING in {where}: " + "; ".join(repr(m) for m in miss))
print(f"MISSING: {len(missing)}")
sys.exit(1 if missing else 0)
