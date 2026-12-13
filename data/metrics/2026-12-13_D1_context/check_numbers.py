#!/usr/bin/env python3
"""Checks RESULTS.md against the files its numbers come from.

The tables in the document are made by the scripts in this folder (training.py, g2.py, g3_summary.py,
controls.py, criteria.py, curve.py, alpha.py, train/g3_scale_table.py, lattice.py, g2_lattice.py,
texture_shortcut.py, jobs.py) and sit in it between two comments that name their file (<!-- g2.md --> ...
<!-- /g2.md -->); this script checks that every block is its file as the file is now, and the numbers the
prose quotes against the JSON the scripts wrote (training.json, g2.json, g3_summary.json, controls.json,
criteria.json, weights.json, curve.json, alpha.json, lattice.json, g2_lattice.json, texture_shortcut.json,
jobs.json, the evaluations of experiment 0 and the sample logs), each token looked for in the part of the
document named with it. With --write it puts the tables into the document as the files have them now.

    python3 check_numbers.py            # from anywhere; the last line must be "MISSING: 0"
    python3 check_numbers.py --write    # after the table scripts ran
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCKS = ("training.md", "g2.md", "g3_summary.md", "controls.md", "criteria.md", "curve.md", "alpha.md", "scale_table.md",
          "lattice.md", "g2_lattice.md", "texture_shortcut.md", "jobs.md")
doc = (HERE / "RESULTS.md").read_text()
missing = []
FAIL = "\u00a7\u00a7\u00a7"                                       # what a computed token becomes when its own condition is false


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
if doc != rendered and not any(m[0].startswith("table ") for m in missing):
    missing.append(("tables", ["the document differs from its rendering"]))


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


T = {r["n"]: r for r in load("training.json")}                     # 0 is the control
G2 = load("g2.json")                                               # "wrong<n>_heldout", "wrong<n>_stonehenge", "pilot4_heldout"
S = load("g3_summary.json")                                        # set -> context -> medians
C = load("controls.json")                                          # controls -> set, latent_map -> set
K = load("criteria.json")
W = load("weights.json")
CV = load("curve.json")                                            # "wrong<n>_<step>_<set>"
A = load("alpha.json")                                             # "wrong<n>_a2_<set>", "wrong4_a1_<set>"
LT = load("lattice.json")                                          # runs, total, clean_q_max
G2L = load("g2_lattice.json")
TS = load("texture_shortcut.json")
J = load("jobs.json")



def list_of(values, digits=3, signed=True, sep="、"):
    return sep.join((sgn if signed else num)(v, digits) for v in values)


# ---- names -----------------------------------------------------------------------------------------------
WALL, STONE = "wall_lookaway_all", "stonehenge_lookaway"
NAMES = ("wrong1", "wrong2", "wrong3", "wrong4")                  # the wrong-context adapters
GROUPS = (1, 2, 3, 4)
OLD = ("pilot4", "stageA_009600")                                 # the two that came before
HALVED = ("pilot4_s0.5", "pilot4_s0.25", "stageA_009600_s0.5", "stageA_009600_s0.25")
TRAINED = ("第 4 组（P = 1.0），1200 步", "阶段 A，系数 1")          # lattice.json's labels: the trained strength, the context as it is
EXP0 = [v for v in LT["runs"].values() if "系数" in v["label"] and "重评" not in v["label"]]       # experiment 0's frames: scales 1 and 0.5
HALVED_RUNS = [v for v in EXP0 if "系数 0.5" in v["label"]]
w4, p4, sa = S["wrong4"], S["pilot4"], S["stageA_009600"]
tot = LT["total"]


def g3json(folder, weight, s):
    return json.loads((HERE / folder / f"g3_{weight}_{s}.json").read_text())["summary"]["by_context"]


def med(weight, s, k, ctx="full"):
    """A median of experiment 0's evaluations (g3scale/)."""
    return g3json("g3scale", weight, s)[ctx][k]["median"]


def runs_with(labels):
    return [v for v in LT["runs"].values() if v["label"] in labels]


def rows_of(those):
    return [f for v in those for f in v["frames"] if f["follow_oracle"] is not None]


def rough(those, key):
    """How many of those runs' rows have the picture `key` ROUGH times the base's or more (lattice.py's 1.5)."""
    return sum(f.get(key, 0.0) >= 1.5 for f in rows_of(those))


# ---- 结论 -------------------------------------------------------------------------------------------------
c = part("## 结论")
check("结论 1", c, sgn(p4[WALL]["full"]["follow_oracle"]), sgn(w4[WALL]["full"]["follow_oracle"]), "18 行里 15 行过", sgn(w4[WALL]["full"]["follow"]),
      sgn(w4[STONE]["full"]["follow_oracle"]), "8 行里 4 行过")
walls = [v for v in G2L.values() if "wall" in v]                   # 12 December's G2 walls
check("结论 2", c, f"{tot['rows']} 行里 {tot['lattice_over'] + tot['lattice_under']} 行", f"{tot['rows_over']} 行里 {tot['lattice_over']} 行", f"{tot['periodic_over']} 行",
      f"{len(rows_of(runs_with(TRAINED)))} 行里只有 {rough(runs_with(TRAINED), 'own')} 行", f"{len(walls)} 张里 {sum(v['Q_wall'] > 0 for v in walls)} 张")
check("结论 3", c, sgn(med("pilot4", WALL, "follow_oracle")), sgn(med("pilot4_s0.5", WALL, "follow_oracle")), sgn(med("stageA_009600", WALL, "follow_oracle")),
      sgn(med("stageA_009600_s0.5", WALL, "follow_oracle")), sgn(med("pilot4", STONE, "follow_oracle")), sgn(med("pilot4_s0.5", STONE, "follow_oracle")),
      sgn(med("stageA_009600", STONE, "follow_oracle")), sgn(med("stageA_009600_s0.5", STONE, "follow_oracle")),
      f"过线的 {sum(v['rows_over'] for v in EXP0)} 行全部盖着纹理",
      f"{med('pilot4', WALL, 'psnr_prev_zero'):.1f} 到 {med('pilot4_s0.5', WALL, 'psnr_prev_zero'):.1f} dB")
lat = lambda s: [C[w]["latent_map"][s]["follow_latent_oracle"] for w in NAMES]
ret = lambda s: [C[w]["controls"][s]["follow_oracle"] for w in NAMES]
check("结论 4", c, sgn(min(ret("wall_return"))), sgn(max(ret("wall_return"))), sgn(min(ret("stonehenge_return"))), sgn(max(ret("stonehenge_return"))))
check("结论 5", c, sgn(min(lat(WALL))), sgn(max(lat(WALL))), sgn(min(lat(STONE))), sgn(max(lat(STONE))),
      f"{min(C[w]['latent_map'][WALL]['psnr_visit_latent'] for w in NAMES):.1f} 到 {max(C[w]['latent_map'][WALL]['psnr_visit_latent'] for w in NAMES):.1f} dB")

# ---- 问题 ------------------------------------------------------------------------------------------------
c = part("## 问题")
check("问题", c, sgn(p4[WALL]["full"]["follow_oracle"]), sgn(sa[WALL]["full"]["follow_oracle"]), sgn(p4[STONE]["full"]["follow_oracle"]), sgn(sa[STONE]["full"]["follow_oracle"]))

# ---- 实验 1：训练 ----------------------------------------------------------------------------------------
c = part("### 训练和留出评测")
at = lambda n, step: [e for e in T[n]["evals"] if e["step"] == step][0]
check("训练", c, "、".join(f"{round(T[n]['wrong_share'] * 100)}%" for n in GROUPS), f"{T[1]['samples_per_s']:.3f} 到 {T[4]['samples_per_s']:.3f}",
      f"{T[4]['loss_first']:.4f} → {T[4]['loss_last']:.4f}", list_of([at(n, 1200)["ratio"] for n in GROUPS], 2, False), f"{at(0, 1)['ratio']:.2f}",
      list_of([at(n, 1200)["wrong_ratio"] for n in GROUPS], 2, False), f"{at(0, 1)['wrong_ratio']:.2f}", "0.91 到 0.83")
samples = list(csv.DictReader((HERE / "runs" / "wrong4" / "samples_rank0.csv").open()))
eligible = [r for r in samples if int(r["chunk"]) >= 5]           # the first four chunks of a rollout never have a far enough block
check("训练 (样本)", c, f"1200 个样本里 {sum(r['wrong_context'] == '0' and r['rollout'].endswith('/r10') for r in eligible)} 个",
      "占样本的两成" if round(sum(int(r["chunk"]) <= 4 for r in samples) / len(samples), 1) == 0.2 else FAIL,
      "每份录制最后一段短一些（17 到 19 块，其余的段 22 块）")
c = part("## 实验 1：训练里加“上下文错、图对”的样本", "### 训练和留出评测")
check("实验 1 做法", c, "每段是 22 块", "开头 3 块和末尾 6 块" if len([k for k in range(2, 20) if 5 - (k + 2) >= 12 or k - 5 >= 12]) + len([k for k in range(2, 20) if 21 - (k + 2) >= 12 or k - 21 >= 12]) == 9 else FAIL)

# ---- G2 --------------------------------------------------------------------------------------------------
c = part("### G2：合成的那堵墙")
g = lambda w, k, ctx="full": G2[f"{w}_heldout"]["follow"][k][ctx]
check("G2", c, list_of([g(f"wrong{n}", "wall") for n in GROUPS]), sgn(g("pilot4", "wall")), list_of([G2[f"wrong{n}_heldout"]["keep_rho"]["full"] for n in GROUPS], 3, False),
      list_of([G2[f"wrong{n}_heldout"]["keep_psnr_db"]["full"] for n in GROUPS], 1, False), list_of([G2[f"wrong{n}_stonehenge"]["follow"]["wall"]["full"] for n in GROUPS]),
      list_of([g(f"wrong{n}", "layout") for n in GROUPS]), sgn(g("pilot4", "layout")))

# ---- G3 --------------------------------------------------------------------------------------------------
c = part("### G3：回访")
f = lambda n, s, ctx, k: S[f"wrong{n}"][s][ctx][k]
check("G3", c, list_of([f(n, WALL, "full", "follow_oracle") for n in GROUPS]), list_of([f(n, WALL, "full", "follow") for n in GROUPS]), "15 / 18",
      sgn(w4[WALL]["full"]["rho_oracle_map"]), sgn(w4[WALL]["full"]["rho_oracle_zero"]), list_of([f(n, STONE, "full", "follow_oracle") for n in GROUPS]),
      f"{f(1, WALL, 'full', 'keep_rho'):.3f} / {f(1, WALL, 'full', 'keep_psnr_db'):.1f} dB", f"{f(4, WALL, 'full', 'keep_rho'):.3f} / {f(4, WALL, 'full', 'keep_psnr_db'):.1f} dB",
      f"{f(4, STONE, 'full', 'keep_rho'):.3f} / {f(4, STONE, 'full', 'keep_psnr_db'):.1f} dB",
      sgn(min(f(n, WALL, "0", "follow_oracle") for n in GROUPS)), sgn(max(f(n, WALL, "0", "follow_oracle") for n in GROUPS)),
      sgn(min(f(n, STONE, "0", "follow_oracle") for n in GROUPS)), sgn(max(f(n, STONE, "0", "follow_oracle") for n in GROUPS)))

# ---- 对照 ------------------------------------------------------------------------------------------------
c = part("### 对照和隐码地图那一臂")
check("对照", c, list_of(ret("wall_return")), list_of(ret("stonehenge_return")), list_of(lat(WALL)), list_of(lat(STONE)),
      f"{min(C[w]['latent_map'][WALL]['psnr_visit_latent'] for w in NAMES):.1f} 到 {max(C[w]['latent_map'][WALL]['psnr_visit_latent'] for w in NAMES):.1f} dB",
      f"{min(C[w]['latent_map'][STONE]['psnr_visit_latent'] for w in NAMES):.1f} 到 {max(C[w]['latent_map'][STONE]['psnr_visit_latent'] for w in NAMES):.1f} dB")

# ---- 标准 ------------------------------------------------------------------------------------------------
c = part("### 按事先定的标准")
check("标准", c, sgn(K["wrong4"]["g3"][WALL]["follow"]), "15 / 18", f"{K['wrong4']['g3'][WALL]['keep_rho']:.3f} / {K['wrong4']['g3'][WALL]['keep_psnr']:.1f}",
      sgn(K["wrong4"]["g2_wall_full"]), sgn(K["wrong4"]["g3"][STONE]["follow"]), sgn(K["wrong3"]["g2_wall_full"]),
      *[("不过" if not K[f"wrong{n}"]["criterion_1"] else "过") for n in GROUPS])

# ---- 学习曲线 --------------------------------------------------------------------------------------------
c = part("### 学习曲线")
cv = lambda n, step, s, ctx="full", k="follow_oracle": CV[f"wrong{n}_{step}_{s}"][ctx][k]
curve = lambda n, s, ctx="full": " → ".join(sgn(cv(n, st, s, ctx)) for st in (400, 800, 1200))
check("学习曲线", c, curve(4, WALL), "、".join(str(CV[f"wrong4_{st}_{WALL}"]["full"]["over"]) for st in (400, 800, 1200)), curve(4, STONE), curve(4, STONE, "0"), curve(3, WALL),
      list_of([W[f"wrong{n}"]["001200"]["norm"] for n in GROUPS], 2, False), list_of([W[f"wrong{n}"]["001200"]["cosine_pilot4"] for n in GROUPS], 3, False))

# ---- 强度乘 2 --------------------------------------------------------------------------------------------
c = part("### 强度乘 2")
a = lambda key: A[f"wrong4_{key}"]
check("强度乘 2", c, sgn(a(f"a2_{WALL}")["follow_oracle"]), f"{a(f'a2_{WALL}')['over']} / {a(f'a2_{WALL}')['rows']}", f"{a(f'a2_{WALL}')['rho_oracle_oracle']:.3f}",
      f"{a(f'a2_{WALL}')['keep_rho']:.3f} / {a(f'a2_{WALL}')['keep_psnr_db']:.1f} dB", sgn(a(f"a2_{STONE}")["follow_oracle"]),
      f"{a(f'a2_{STONE}')['over']} / {a(f'a2_{STONE}')['rows']}", sgn(A[f"wrong3_a2_{WALL}"]["follow_oracle"]), sgn(A[f"wrong3_a2_{STONE}"]["follow_oracle"]),
      f"{A[f'wrong3_a2_{STONE}']['over']} / {A[f'wrong3_a2_{STONE}']['rows']}")

# ---- 实验 0：做法 ----------------------------------------------------------------------------------------
c = part("## 实验 0：把滚动上下文的“音量”调小（不训练）", "### 数")
compared = [(x[ctx][k]["median"], y[ctx][k]["median"])             # every median both evaluations have
            for s in (WALL, STONE) for w in OLD for (x, y) in ((g3json("../2026-12-12_D1_g3/eval", w, s), g3json("g3scale", w, s)),)
            for ctx in x for k in x[ctx] if isinstance(x[ctx][k], dict) and isinstance(y[ctx].get(k), dict)]
check("实验 0 做法", c, f"{len(compared)} 个中位数逐个相同" if all(abs(x - y) <= 1e-9 for x, y in compared) else FAIL)

# ---- 实验 0：数 ------------------------------------------------------------------------------------------
c = part("### 数", "### 画面")
chain = lambda w, s, k: " → ".join(f"{med(w if i == 0 else w + '_s' + suffix, s, k):.1f}" for i, suffix in enumerate(("", "0.5", "0.25")))
def span3(values, digits=3):
    """(the least, the most) of values, to `digits` decimals."""
    return f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"


rho_wall = span3([med(w, WALL, k) for w in HALVED for k in ("rho_oracle_map", "rho_oracle_oracle")])
rho_stone = span3([med(w, STONE, k) for w in HALVED for k in ("rho_oracle_map", "rho_oracle_oracle")])
visit = span3([med(w, WALL, k) for w in HALVED for k in ("psnr_visit_map", "psnr_visit_oracle")], 1)
prev = span3([med(w, WALL, "psnr_prev_zero") for w in HALVED], 1)
at0 = lambda w, k: med(w, WALL, k, "0")
check("实验 0 数", c, sgn(med("pilot4", WALL, "follow_oracle")), sgn(med("pilot4_s0.5", WALL, "follow_oracle")), sgn(med("pilot4_s0.25", WALL, "follow_oracle")),
      sgn(med("pilot4", STONE, "follow_oracle")), sgn(med("pilot4_s0.5", STONE, "follow_oracle")), sgn(med("pilot4_s0.25", STONE, "follow_oracle")),
      sgn(med("stageA_009600", WALL, "follow_oracle")), sgn(med("stageA_009600_s0.5", WALL, "follow_oracle")), sgn(med("stageA_009600_s0.25", WALL, "follow_oracle")),
      sgn(med("stageA_009600", STONE, "follow_oracle")), sgn(med("stageA_009600_s0.5", STONE, "follow_oracle")), sgn(med("stageA_009600_s0.25", STONE, "follow_oracle")),
      "长城从 1 行和 10 行变成 17 到 18 行，巨石阵从 0 行和 3 行变成 7 到 8 行",
      chain("pilot4", WALL, "psnr_prev_zero") + " dB", chain("pilot4", STONE, "psnr_prev_zero"), chain("stageA_009600", WALL, "psnr_prev_zero"),
      chain("stageA_009600", STONE, "psnr_prev_zero"),
      f"{med('pilot4', WALL, 'keep_rho'):.3f} / {med('pilot4', WALL, 'keep_psnr_db'):.1f} → {med('pilot4_s0.5', WALL, 'keep_rho'):.3f} / {med('pilot4_s0.5', WALL, 'keep_psnr_db'):.1f}"
      f" → {med('pilot4_s0.25', WALL, 'keep_rho'):.3f} / {med('pilot4_s0.25', WALL, 'keep_psnr_db'):.1f} dB",
      sgn(med("pilot4", WALL, "rho_oracle_zero")), sgn(med("pilot4_s0.5", WALL, "rho_oracle_zero")), sgn(med("pilot4_s0.25", WALL, "rho_oracle_zero")),
      sgn(med("pilot4", STONE, "rho_oracle_zero")), sgn(med("pilot4_s0.5", STONE, "rho_oracle_zero")), rho_wall[0], rho_wall[1], rho_stone[0], rho_stone[1],
      "三个系数都是" if all(at0(w, k) == at0("pilot4", k) for w in ("pilot4_s0.5", "pilot4_s0.25") for k in ("follow_oracle", "follow")) else FAIL,
      " +0.010、+0.091" if (round(at0("pilot4", "follow_oracle"), 3), round(at0("pilot4", "follow"), 3)) == (0.010, 0.091) else FAIL,
      f"{min(C[w]['latent_map'][WALL]['psnr_visit_latent'] for w in OLD):.1f} 到 {max(C[w]['latent_map'][WALL]['psnr_visit_latent'] for w in OLD):.1f} dB 对 {visit[0]} 到 {visit[1]} dB",
      f"{C['pilot4']['latent_map'][WALL]['psnr_prev_latent']:.1f} 对 {prev[0]} 到 {prev[1]} dB")

# ---- 实验 0：画面 ----------------------------------------------------------------------------------------
c = part("### 画面")
check("实验 0 画面", c, f"过线的 {sum(v['rows_over'] for v in EXP0)} 行全部糙",       f"{len(rows_of(HALVED_RUNS))} 行里 {rough(HALVED_RUNS, 'own')} 行")

# ---- 适配器画出来的画面是什么 ----------------------------------------------------------------------------
c = part("## 适配器画出来的画面是什么", "### 12 日的 G2 要更正")
n_clean = sum(1 for v in LT["runs"].values() for f in v["frames"] for k in ("Q_visit", "Q_recorded", "Q_prev", "Q_zero") if k in f)
doubled = [v for v in LT["runs"].values() if "强度乘 2" in v["label"]]
check("画面", c, f"{n_clean:,}", f"{LT['clean_q_max']:+.4f}", f"{tot['rows']} 行里 {tot['lattice_over'] + tot['lattice_under']} 行", f"{tot['rows_over']} 行里 {tot['lattice_over']} 行",
      f"{tot['rows_under']} 行里 {tot['lattice_under']} 行", f"{tot['periodic_over']} 行带周期")
r = LT["runs"][f"wrong4_1200_{WALL}"]
check("画面 (第 4 组)", c, f"{r['rows_over']} 行里 {r['lattice_over']} 行糙", f"{A[f'wrong4_a1_{WALL}']['psnr_prev_map']:.1f} dB", f"{A[f'wrong4_a1_{WALL}']['psnr_prev_zero']:.1f}",
      f"{A[f'wrong4_a1_{WALL}']['psnr_visit_oracle']:.1f} dB", f"{A[f'wrong4_a1_{WALL}']['psnr_visit_zero']:.1f}",
      f"{len(rows_of(doubled))} 行里 {rough(doubled, 'own')} 行", f"{len(rows_of(HALVED_RUNS))} 行里 {rough(HALVED_RUNS, 'own')} 行",
      f"强度 1、上下文原样的 {len(rows_of(runs_with(TRAINED)))} 行里 {rough(runs_with(TRAINED), 'own')} 行糙")

# ---- 12 日的 G2 要更正 -----------------------------------------------------------------------------------
c = part("### 12 日的 G2 要更正")
SAMPLES = ("frames/pilot4_heldout/000_wall_forward_s102_r0_c1_full", "frames/pilot4_heldout/006_wall_lookback_s106_r1_c11_full",
           "frames/pilot4_stonehenge/000_stonehenge_forward_s119_r0_c1_0")          # the fourth configuration at strength 1
WALL_SAMPLE = "000_wall_forward_s102_r0_c1_full"
four = [G2L[f"{root}/pilot4{suffix}_heldout/{WALL_SAMPLE}"] for root, suffix in (("frames", ""), ("frames_alpha", "_a2"), ("frames_alpha", "_a4"))]
check("G2 更正", c, f"墙的 {len(walls)} 张里 {sum(v['Q_wall'] > 0 for v in walls)} 张带周期", "周期都是 16 像素" if {v["period_wall"] for v in walls if v["Q_wall"] > 0} == {16} else FAIL,
      f"{max([G2L[k]['zero'] for k in SAMPLES] + [G2L[k]['Q_' + p] for k in SAMPLES for p in ('own', 'floor', 'mirror')]):+.4f}",
      list_of([v["Q_wall"] for v in four]), list_of([v["wall"] for v in four], 2, False),
      "强度 4 时带自己标签的画面也带周期了", list_of([v["Q_own"] for k, v in G2L.items() if k.startswith("frames_alpha/pilot4_a4_heldout/")]),
      f"{G2L['frames_alpha/pilot1_heldout/006_wall_lookback_s106_r1_c11_full']['wall']:.2f}")
old_g3 = (HERE.parent / "2026-12-12_D1_g3" / "RESULTS.md").read_text().replace("\u2212", "-")
check("G2 更正 (引文)", old_g3, "+0.42 到 +0.59")

# ---- 机制 ------------------------------------------------------------------------------------------------
c = part("## 机制", "## 要留意的")
span = lambda k: f"{min(v[k] for v in TS.values()):+.2f} 到 {max(v[k] for v in TS.values()):+.2f}"
check("机制", c, span("all"), span("bands"), span("another_frame"))

# ---- 任务 ------------------------------------------------------------------------------------------------
c = rendered[rendered.index("<!-- jobs.md -->"):rendered.index("<!-- /jobs.md -->")]
check("任务 (表)", c, *[f"| {J[name]['start'][11:19]} |" for name in ("d1wrong", "d1scalefr1")], *[f"| {code} |" for code in sorted({str(v["exit"]) for v in J.values()})])
intro = rendered[:rendered.index("\n## 结论")]
check("任务 (开头)", intro, f"从 12 月 12 日 {J['d1wrong']['start'][11:16]} 起")

for where, miss in missing:
    print(f"MISSING in {where}: " + "; ".join(repr(m) for m in miss))
print(f"MISSING: {len(missing)}")
sys.exit(1 if missing else 0)
