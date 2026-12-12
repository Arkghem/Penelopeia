#!/usr/bin/env python3
"""Checks the numbers in RESULTS.md against the files they come from: eval/weight_norms.json and the
training logs (the training table, the speed, the memory, how the samples' contexts were spread), the
G2 evaluations (both tables, the ranges the prose quotes), g4_reversed/ (the bridge cost), and the G3
evaluations of the final checkpoint (../2026-12-12_D1_g3/eval). Prints what it derived and, last, the
values it did not find in the document.

    python3 check_numbers.py          # from anywhere; the last line must be "MISSING: 0"
"""
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL, RUN, G3 = HERE / "eval", HERE / "runs" / "stageA", HERE.parent / "2026-12-12_D1_g3" / "eval"
doc = (HERE / "RESULTS.md").read_text()
L = [l.replace("\u2212", "-") for l in doc.splitlines()]
D = doc.replace("\u2212", "-")                                    # the prose is checked on this one
missing = []


def sgn(v, d=3):
    return "%+.*f" % (d, v)


def num(v, d=3):
    return "%.*f" % (d, v)


def check(where, text, *tokens):
    miss = [t for t in tokens if t not in text]
    if miss:
        missing.append((where, miss))


def med(summary, ctx, *keys):
    node = summary.get(ctx)
    for key in keys:
        node = (node or {}).get(key)
    return None if not node else node["median"]


def g2(path):
    return json.loads(Path(path).read_text())["summary"]


# ---- training
w = json.loads((EVAL / "weight_norms.json").read_text())
norm = {a["step"]: a for a in w["adapters"]}
ratio = {e["step"]: e for e in w["held_out_eval"]}
check("pilot row", [l for l in L if l.startswith("| 试超参第 4 组（1200 步）")][0], "%.2f" % w["pilot4_final_norm"], "| 1200 |")
for step, a in norm.items():
    text = [l for l in L if l.startswith(f"| {step} | {step * 3} |")][0]
    toks = ["%.2f" % a["norm"], "%.3f" % a["cosine_pilot4"], num(a["cosine_previous"]) if a["cosine_previous"] is not None else "—"]
    if step in ratio:
        toks.append("%.2f" % ratio[step]["ratio"])
    check(f"training row {step}", text, *toks)
rates, peaks, contexts, rows = [], {}, {}, 0
for r in range(3):
    for x in csv.DictReader(open(RUN / f"train_log_rank{r}.csv")):
        rates.append(float(x["samples_per_s"]))
        peaks[x["peak_mem_gb"]] = peaks.get(x["peak_mem_gb"], 0) + 1
        rows += 1
    for x in csv.DictReader(open(RUN / f"samples_rank{r}.csv")):
        contexts[x["context"]] = contexts.get(x["context"], 0) + 1
total = sum(contexts.values())
spread = {k: 100 * v / total for k, v in sorted(contexts.items())}
print("samples", total, "contexts %", {k: round(v, 1) for k, v in spread.items()}, "| rates %.3f %.3f %.3f" % (min(rates), sorted(rates)[len(rates) // 2], max(rates)), "| peaks", peaks, "| rows", rows)
check("speed", D, "%.3f" % min(rates), "%.3f" % max(rates), "%.3f" % sorted(rates)[len(rates) // 2], str(total), "%d 行" % rows)
check("contexts", D, *["%.1f%%" % spread[k] for k in ("0", "1", "2", "3")], *(["26.0 GB"] if set(peaks) == {"26.00"} else []))
r = sorted(ratio.values(), key=lambda e: e["step"])
print("held-out ratio by step:", [(e["step"], e["ratio"]) for e in r])
late = [e["ratio"] for e in r if e["step"] >= 3200]
check("ratio prose", D, "%.2f" % late[0], "%.2f" % max(late), "%.4f" % r[-1]["held_out_loss"], "%.4f" % r[-1]["no_information"], "%.2f" % r[0]["ratio"], "%.2f" % r[-1]["ratio"])
deltas = [norm[s]["norm"] - norm[s - 800]["norm"] for s in sorted(norm) if s > 800]
check("norm deltas", D, "%.1f" % min(deltas), "%.1f" % max(deltas))
t0 = datetime.strptime((HERE / "jobs" / "d1stageA.start").read_text().strip(), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
t1 = datetime.fromtimestamp((HERE / "jobs" / "d1stageA.done").stat().st_mtime, timezone.utc)   # the pod's clock; tar kept it
print("training", t0.strftime("%H:%M:%S"), "to", t1.strftime("%H:%M:%S"), "= %d h %d min" % (*divmod(round((t1 - t0).total_seconds() / 60), 60),))
check("training time", D, t0.strftime("%H:%M:%S"), t1.strftime("%H:%M:%S"), "%d 小时 %d 分" % divmod(round((t1 - t0).total_seconds() / 60), 60))
for name in ("d1curve", "d1g4c"):
    a, b = (datetime.fromtimestamp((HERE / "jobs" / f"{name}.{k}").stat().st_mtime, timezone.utc) for k in ("start", "done"))
    print(name, a.strftime("%H:%M"), "to", b.strftime("%H:%M"))
    if name == "d1curve":
        check("curve time", D, a.strftime("%H:%M"), b.strftime("%H:%M"))

# ---- G2
g2steps = sorted({int(re.search(r"stageA_(\d+)_", p.name).group(1)) for p in EVAL.glob("stageA_*_wall.json")})
summ = {scene: {t: g2(next(EVAL.glob(f"stageA_{t:05d}_{scene}.json"))) for t in g2steps} for scene in ("wall", "stonehenge")}
pilot = {scene: g2(EVAL / f"pilot4_{'heldout' if scene == 'wall' else 'stonehenge'}.json") for scene in ("wall", "stonehenge")}


def tokens(summary):
    return [sgn(med(summary, "0", "follow", "wall")), sgn(med(summary, "full", "follow", "wall")), sgn(med(summary, "0", "follow", "layout")), sgn(med(summary, "full", "follow", "layout")),
            num(med(summary, "0", "keep_rho")), num(med(summary, "full", "keep_rho"))]


pilot_lines = [l for l in L if l.startswith("| 试超参第 4 组 | 1200 |")]
check("pilot wall", pilot_lines[0], *tokens(pilot["wall"]))
check("pilot stonehenge", pilot_lines[1], *tokens(pilot["stonehenge"]))
for scene, i in (("wall", 0), ("stonehenge", 1)):
    for t in g2steps:
        lines = [l for l in L if l.startswith(f"| {t} | {t * 3} |")]      # the training row, the wall row, the stonehenge row
        check(f"g2 {scene} {t}", lines[i + 1], *tokens(summ[scene][t]))
    f = lambda t, ctx, kind: med(summ[scene][t], ctx, "follow", kind)       # the ranges printed below, per scene
    mid, early, late_ = g2steps[1:-1], g2steps[:2], g2steps[2:]    # 1600 to 8000 steps; before 2400; from 2400
    print(scene, "wall full 1600..8000: %.3f..%.3f, 9600 %.3f" % (min(f(t, "full", "wall") for t in mid), max(f(t, "full", "wall") for t in mid), f(9600, "full", "wall")),
          "| layout full before 2400: %.3f..%.3f, from 2400: %.3f..%.3f" % (min(f(t, "full", "layout") for t in early), max(f(t, "full", "layout") for t in early), min(f(t, "full", "layout") for t in late_), max(f(t, "full", "layout") for t in late_)),
          "| layout 0: %.3f..%.3f" % (min(f(t, "0", "layout") for t in g2steps), max(f(t, "0", "layout") for t in g2steps)),
          "| keep %.3f -> %.3f (full), %.3f -> %.3f (0)" % (med(pilot[scene], "full", "keep_rho"), med(summ[scene][9600], "full", "keep_rho"), med(pilot[scene], "0", "keep_rho"), med(summ[scene][9600], "0", "keep_rho")))
wall, stone = summ["wall"], summ["stonehenge"]
fw = lambda t, ctx, kind: med(wall[t], ctx, "follow", kind)
fs = lambda t, ctx, kind: med(stone[t], ctx, "follow", kind)
check("g2 prose wall", D, sgn(min(fw(t, "full", "wall") for t in mid)), sgn(max(fw(t, "full", "wall") for t in mid)), sgn(fw(9600, "full", "wall")),
      sgn(fw(9600, "0", "floor")), sgn(fw(9600, "full", "floor")), sgn(fw(9600, "0", "mirror")), sgn(fw(9600, "full", "mirror")),
      sgn(fw(1600, "full", "wall")), sgn(fw(800, "full", "wall")), sgn(med(pilot["wall"], "full", "follow", "wall")))
check("g2 prose stonehenge", D, sgn(min(fs(t, "full", "wall") for t in g2steps[1:])), sgn(max(fs(t, "full", "wall") for t in g2steps[1:])),
      sgn(fs(9600, "full", "mirror")), sgn(fs(9600, "full", "floor")))
check("g2 prose layout", D, sgn(min(fw(t, "full", "layout") for t in early)), sgn(max(fw(t, "full", "layout") for t in early)),
      sgn(min(fw(t, "full", "layout") for t in late_)), sgn(max(fw(t, "full", "layout") for t in late_)),
      sgn(min(fw(t, "0", "layout") for t in g2steps)), sgn(max(fw(t, "0", "layout") for t in g2steps)),
      sgn(min(fs(t, "0", "layout") for t in g2steps)), sgn(max(fs(t, "0", "layout") for t in g2steps)))
check("keep", D, *["%s → %s" % (num(med(pilot[s], c, "keep_rho")), num(med(summ[s][9600], c, "keep_rho"))) for s in ("wall", "stonehenge") for c in ("full", "0")])
def leaves(node, prefix=""):
    """(key, median) of every statistic under a summary"""
    if isinstance(node, dict):
        if "median" in node:
            return [(prefix, node["median"])]
        return [x for k, v in node.items() for x in leaves(v, prefix + "/" + str(k))]
    return []
same = total = 0
for scene in ("heldout", "stonehenge"):
    old = dict(leaves(json.loads((HERE.parent / "2026-12-12_D1_pilot" / "eval" / f"pilot4_{scene}.json").read_text())["summary"]))
    new = dict(leaves(json.load(open(EVAL / f"pilot4_{scene}.json"))["summary"]))
    total += len(old); same += sum(1 for k in old if k in new and abs(old[k] - new[k]) < 1e-9)
print("pilot4: medians in the first evaluations", total, "identical in the re-evaluation", same)
check("pilot re-evaluation", D, "两份各 %d 个" % (total // 2)) if total == same else missing.append(("pilot re-evaluation", [f"{same} of {total}"]))

# ---- G4 reversed
g4 = json.loads((HERE / "g4_reversed" / "summary.json").read_text())
for arm, label in (("adapter", "| 带 | 先"), ("base", "| 不带 | 后")):
    text = [l for l in L if l.startswith(label)][0]
    g = g4[arm]
    check(f"g4 {arm}", text, "%.4f" % g["dit_s"]["median"], "%.3f" % g["dit_s"]["p10"], "%.3f" % g["dit_s"]["p90"], "%.4f" % g["period_s"]["median"], "%.3f" % g["period_s"]["p10"], "%.3f" % g["period_s"]["p90"], str(g["vram_used_mb_max"]), "%.1f" % g["build_s"])
ratio_d = g4["adapter"]["dit_s"]["median"] / g4["base"]["dit_s"]["median"]
ratio_p = g4["adapter"]["period_s"]["median"] / g4["base"]["period_s"]["median"]
print("g4 reversed: dit %.4f / %.4f = %.4f, period %.4f / %.4f = %.4f, %+.1f ms" % (g4["adapter"]["dit_s"]["median"], g4["base"]["dit_s"]["median"], ratio_d, g4["adapter"]["period_s"]["median"], g4["base"]["period_s"]["median"], ratio_p, 1000 * (g4["adapter"]["period_s"]["median"] - g4["base"]["period_s"]["median"])))
check("g4 prose", D, "%.4f" % ratio_d, "%.4f" % ratio_p, "%.1f 毫秒" % (1000 * (g4["adapter"]["period_s"]["median"] - g4["base"]["period_s"]["median"])))
first = json.loads((HERE.parent / "2026-12-12_D1_g4" / "run2_condition_on_card" / "summary.json").read_text())
print("g4 first, second pass: dit %.4f / %.4f = %.4f, period %.4f / %.4f = %.4f, %+.1f ms" % (first["adapter"]["dit_s"]["median"], first["base"]["dit_s"]["median"], first["adapter"]["dit_s"]["median"] / first["base"]["dit_s"]["median"], first["adapter"]["period_s"]["median"], first["base"]["period_s"]["median"], first["adapter"]["period_s"]["median"] / first["base"]["period_s"]["median"], 1000 * (first["adapter"]["period_s"]["median"] - first["base"]["period_s"]["median"])))
check("g4 first", D, "%.4f" % (first["adapter"]["period_s"]["median"] / first["base"]["period_s"]["median"]), "%.1f 毫秒" % (1000 * (first["adapter"]["period_s"]["median"] - first["base"]["period_s"]["median"])))

# ---- G3 of the final checkpoint
def g3(weight, s):
    return json.loads((G3 / f"g3_{weight}_{s}.json").read_text())["summary"]["by_context"]["full"]
for weight, label in (("pilot4", "| 试超参第 4 组（1200 步） | "), ("stageA_009600", "| 阶段 A（9600 步） |")):
    wall, st = g3(weight, "wall_lookaway_all"), g3(weight, "stonehenge_lookaway")
    toks = [sgn(wall["follow_oracle"]["median"]), sgn(st["follow_oracle"]["median"])]
    if weight == "stageA_009600":
        toks += [sgn(wall["follow"]["median"]), "%d 行里 %d 行过线" % (wall["follow_oracle"]["n"], wall["n_follow_oracle_above_gate"]), "%d 行）" % wall["n_follow_above_gate"], "%d 行）" % st["n_follow_oracle_above_gate"]]
    check(f"g3 {weight}", [l for l in L if l.startswith(label)][-1], *toks)
    if weight == "pilot4":
        subset = g3(weight, "wall_lookaway")
        rows = wall["follow_latent_oracle"]["n"] + st["follow_latent_oracle"]["n"] + subset["follow_latent_oracle"]["n"]
        above = wall["n_follow_latent_above_gate"] + st["n_follow_latent_above_gate"] + subset["n_follow_latent_above_gate"]
        print("g3 latent map, pilot4's run: rows", rows, "above the gate", above)
        check("g3 latent", D, sgn(wall["follow_latent_oracle"]["median"], 2), sgn(st["follow_latent_oracle"]["median"], 2), "%d 行" % rows)
        if rows != above:
            missing.append(("g3 latent rows above the gate", [f"{above} of {rows}"]))
    if weight == "stageA_009600":
        c0w, c0s = (json.loads((G3 / f"g3_{weight}_{s}.json").read_text())["summary"]["by_context"]["0"] for s in ("wall_lookaway", "stonehenge_lookaway"))
        c0w, c0s = (json.loads((G3 / f"g3_{weight}_{s}.json").read_text())["summary"]["by_context"]["0"] for s in ("wall_lookaway", "stonehenge_lookaway"))
        check("g3 context 0", D, sgn(c0s["follow_oracle"]["median"], 2), sgn(c0w["follow"]["median"], 2), sgn(c0w["follow_oracle"]["median"], 2))
        print("g3 stage A, context 0: follow_oracle stonehenge %.3f; wall subset follow %.3f / follow_oracle %.3f" % (c0s["follow_oracle"]["median"], c0w["follow"]["median"], c0w["follow_oracle"]["median"]))

print()
print("MISSING:", len(missing))
for m in missing:
    print("  ", m)
