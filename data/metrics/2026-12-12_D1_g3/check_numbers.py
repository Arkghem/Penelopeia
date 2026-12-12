"""Checks the numbers in RESULTS.md against the JSON files in eval/. Each table row is rebuilt from its
summary and every value must occur in the document's row; the prose lines that quote medians are checked
the same way. Prints what it derived (the ranges the prose quotes) and, last, the values it did not find.

    python3 check_numbers.py          # from anywhere; the last line must be "MISSING: 0"
"""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
ev = root / "eval"
doc = (root / "RESULTS.md").read_text()
L = [l.replace("\u2212", "-") for l in doc.splitlines()]
SETS = {"stonehenge_lookaway": "巨石阵，看开再回头", "wall_lookaway_all": "长城，看开再回头（全部段）", "wall_lookaway": "长城，看开再回头（子集）",
        "wall_return": "长城，倒着退回来（子集）", "stonehenge_return": "巨石阵，倒着退回来"}
W = {"pilot4": "第 4 组", "stageA_009600": "阶段 A"}
missing = []


def sgn(v, d=3):
    return "%+.*f" % (d, v)


def num(v, d=3):
    return "%.*f" % (d, v)


def load(name):
    return json.loads((ev / name).read_text())


def g3(w, s, a=None):
    return load(f"g3_{w}_a{a}_{s}.json" if a else f"g3_{w}_{s}.json")


def med(s, ctx, k):
    v = (s["by_context"][ctx].get(k) or {}).get("median")
    return None if v is None else round(v, 3)


def n(s, ctx, k):
    return (s["by_context"][ctx].get(k) or {}).get("n")


SPAN = [L]


def section(title):
    """The lines from this heading to the next heading of the same or a higher level"""
    start = L.index(title)
    level = len(title) - len(title.lstrip("#"))
    end = next((i for i in range(start + 1, len(L)) if L[i].startswith("#") and len(L[i]) - len(L[i].lstrip("#")) <= level), len(L))
    SPAN[0] = L[start:end]


def line(prefix):
    hit = [l for l in SPAN[0] if l.startswith(prefix)]
    assert len(hit) == 1, (prefix, len(hit))
    return hit[0]


def check(where, text, *tokens):
    miss = [t for t in tokens if t not in text]
    if miss:
        missing.append((where, miss))


# ---- table: the adapter against the oracle, context full
section("### 适配器，对完美图")
for w, label in W.items():
    for s, name in SETS.items():
        sm = g3(w, s)["summary"]; f = sm["by_context"]["full"]
        text = line(f"| {label} | {name} | {n(sm, 'full', 'follow_oracle')} |")
        toks = [sgn(med(sm, "full", k)) for k in ("base_revisit_oracle", "rho_oracle_zero", "rho_oracle_map", "rho_oracle_oracle", "follow_map_vs_oracle", "follow_oracle")]
        toks.append(("%.3f" % med(sm, "full", "keep_rho")).lstrip("+"))
        toks.append(num(med(sm, "full", "keep_psnr_db"), 1))
        toks.append("| %d |" % n(sm, "full", "follow_oracle"))
        toks.append("%d / %d" % (f["n_follow_above_gate"], f["n_follow_oracle_above_gate"]))
        if s in ("stonehenge_lookaway", "wall_lookaway_all") and w == "pilot4":
            toks += [sgn(f["base_revisit_oracle"]["p10"], 2), sgn(f["base_revisit_oracle"]["p90"], 2)]
        check(f"oracle table {w} {s}", text, *toks)
        print("%-13s %-22s rows %2d | above gate map %2d oracle %2d | rho zero->map->oracle %.3f %.3f %.3f" % (
            w, s, n(sm, "full", "follow_oracle"), f["n_follow_above_gate"], f["n_follow_oracle_above_gate"], med(sm, "full", "rho_oracle_zero"), med(sm, "full", "rho_oracle_map"), med(sm, "full", "rho_oracle_oracle")))
for w, label in W.items():
    text = line("对伪标签图的跟随（`follow`）")
    check(f"follow vs map {w}", text, *[sgn(med(g3(w, s)["summary"], "full", "follow")) for s in SETS])
for w, label in W.items():
    total = sum(n(g3(w, s)["summary"], "full", "follow_oracle") for s in SETS)
    above = sum(g3(w, s)["summary"]["by_context"]["full"]["n_follow_oracle_above_gate"] for s in SETS)
    above_map = sum(g3(w, s)["summary"]["by_context"]["full"]["n_follow_above_gate"] for s in SETS)
    print("%-13s rows in all five sets: %d, above the gate: vs oracle %d, vs map %d" % (w, total, above, above_map))

# ---- table: context 0
for w, label in W.items():
    for s in ("stonehenge_lookaway", "wall_lookaway_all", "wall_lookaway"):
        sm = g3(w, s)["summary"]
        text = line(f"| {label} | {SETS[s]} | +")
        check(f"context 0 {w} {s}", text, sgn(med(sm, "0", "follow")), sgn(med(sm, "0", "follow_oracle")), num(med(sm, "0", "keep_rho")), num(med(sm, "0", "keep_psnr_db"), 1))
print("context 0, stage A stonehenge: rho_oracle_zero %.3f -> oracle %.3f; map %.3f" % tuple(med(g3("stageA_009600", "stonehenge_lookaway")["summary"], "0", k) for k in ("rho_oracle_zero", "rho_oracle_oracle", "rho_oracle_map")))
print("context 0, all six: keep_rho %.3f..%.3f psnr %.1f..%.1f" % (
    min(med(g3(w, s)["summary"], "0", "keep_rho") for w in W for s in list(SETS)[:3]), max(med(g3(w, s)["summary"], "0", "keep_rho") for w in W for s in list(SETS)[:3]),
    min(med(g3(w, s)["summary"], "0", "keep_psnr_db") for w in W for s in list(SETS)[:3]), max(med(g3(w, s)["summary"], "0", "keep_psnr_db") for w in W for s in list(SETS)[:3])))

# ---- table: the latent map (the pilot4 run), and the other run on one line
section("### 隐码地图（不用训练）")
order = ["stonehenge_lookaway", "wall_lookaway_all", "wall_lookaway", "stonehenge_return", "wall_return"]
label_of = dict(SETS, stonehenge_return="巨石阵，倒着退回来（对照）", wall_return="长城，倒着退回来（子集，对照）")
for s in order:
    sm = g3("pilot4", s)["summary"]; f = sm["by_context"]["full"]
    text = line(f"| {label_of[s]} |")
    toks = [sgn(med(sm, "full", "rho_oracle_zero")), sgn(med(sm, "full", "rho_latent_oracle")), sgn(med(sm, "full", "rho_latent_oracle_oracle")), sgn(med(sm, "full", "follow_latent_map")),
             num(med(sm, "full", "psnr_visit_zero"), 1), num(med(sm, "full", "psnr_visit_latent"), 1)]
    toks.append("%d / %d" % (f["n_follow_latent_above_gate"], n(sm, "full", "follow_latent_oracle")))
    if s in ("stonehenge_lookaway", "wall_lookaway_all"):
        toks += [sgn(f["rho_latent_oracle"]["p10"]), sgn(f["rho_latent_oracle"]["p90"])]
    check(f"latent table {s}", text, *toks)
    print("latent %-22s rows %d above %d | rho zero %.3f latent %.3f (p10 %.3f p90 %.3f) +oracle %.3f | follow %.3f vsmap %.3f | psnr %.1f -> %.1f" % (
        s, n(sm, "full", "follow_latent_oracle"), f["n_follow_latent_above_gate"], med(sm, "full", "rho_oracle_zero"), med(sm, "full", "rho_latent_oracle"), f["rho_latent_oracle"]["p10"], f["rho_latent_oracle"]["p90"],
        med(sm, "full", "rho_latent_oracle_oracle"), med(sm, "full", "follow_latent_oracle"), med(sm, "full", "follow_latent_map"), med(sm, "full", "psnr_visit_zero"), med(sm, "full", "psnr_visit_latent")))
text = line("阶段 A 的适配器那一次：")
toks = []
for s in ("stonehenge_lookaway", "wall_lookaway_all", "wall_lookaway", "stonehenge_return", "wall_return"):
    sm = g3("stageA_009600", s)["summary"]
    toks += [sgn(med(sm, "full", "rho_oracle_zero")), sgn(med(sm, "full", "rho_latent_oracle"))]
    if s in order[:3]:
        toks.append(sgn(med(sm, "full", "rho_latent_oracle_oracle")))
check("latent: other run", text, *toks)
text = line("- 看开再回头的两个大集合 26 行")
check("latent: 28 rows", text, *[sgn(med(g3("pilot4", s)["summary"], "full", "follow_latent_oracle")) for s in order[:3]])
print("lookaway rows above the gate, both runs:", [(w, sum(g3(w, s)["summary"]["by_context"]["full"]["n_follow_latent_above_gate"] for s in order[:3]), sum(n(g3(w, s)["summary"], "full", "follow_latent_oracle") for s in order[:3])) for w in W])
text = line("- 长城上对图的跟随")
check("latent: map vs oracle", text, sgn(med(g3("pilot4", "wall_lookaway_all")["summary"], "full", "follow_latent_map")), sgn(med(g3("pilot4", "wall_lookaway_all")["summary"], "full", "follow_latent_oracle")),
          sgn(med(g3("pilot4", "stonehenge_lookaway")["summary"], "full", "follow_latent_oracle")), sgn(med(g3("pilot4", "stonehenge_lookaway")["summary"], "full", "follow_latent_map")))
text = line("- **再叠加适配器没有增益**")
check("latent: + adapter", text, *[sgn(med(g3("pilot4", s)["summary"], "full", k)) for k in ("rho_latent_oracle_oracle", "rho_latent_oracle") for s in order[:3]])
for s in order:
    sm = g3("pilot4", s)["summary"]
    print("appearance %-22s psnr %.1f -> %.1f (%+.1f dB); depth follow of the latent map %+.3f" % (s, med(sm, "full", "psnr_visit_zero"), med(sm, "full", "psnr_visit_latent"),
          med(sm, "full", "psnr_visit_latent") - med(sm, "full", "psnr_visit_zero"), med(sm, "full", "follow_latent_oracle")))
g = g3("pilot4", "wall_return")
print("wall return rows (latent map):", [(r["item"].split("/")[-1], r["chunk"], round(r.get("rho_latent_oracle"), 3)) for r in g["rows"] if r["context"] == "full" and r.get("rho_latent_oracle") is not None])

# ---- table: the maps themselves (labels only)
section("### 图本身有多好（只有标签）")
MAPS = [("巨石阵，看开再回头", "stonehenge_lookaway"), ("长城，看开再回头（全部段）", "wall_lookaway_all"), ("长城，倒着退回来（全部段）", "wall_return_all"),
        ("长城，站着回头（留出）", "wall_lookback"), ("巨石阵，站着回头", "stonehenge_lookback")]
for label, s in MAPS:
    m = load(f"g3maps_{s}.json")
    text = line(f"| {label} |")
    sm = m["summary"]
    if s in ("stonehenge_lookaway", "wall_lookaway_all", "wall_return_all"):
        toks = ["%d / %d" % (sm["rollouts"], sm["cover"]["n"]), num(sm["cover"]["median"]), sgn(sm["map_vs_oracle_single"]["median"]), sgn(sm["map_vs_oracle"]["median"]), sgn(sm["own_vs_oracle"]["median"])]
    else:
        toks = ["%d / %d" % (sm["rollouts"], sm["cover"]["n"]), num(sm["cover"]["median"])]
    check(f"maps table {s}", text, *toks)
    print("maps %-24s rollouts %d rows %d (with oracle %s) cover %.3f map_vs_oracle single %.3f fused %.3f own_vs_oracle %.3f | refused %d: %s" % (
        s, sm["rollouts"], sm["cover"]["n"], (sm.get("own_vs_oracle") or sm["cover"])["n"], sm["cover"]["median"], ((sm.get("map_vs_oracle_single") or {}).get("median", float("nan"))),
        (sm.get("map_vs_oracle") or sm.get("map_vs_oracle_single") or {"median": float("nan")})["median"], (sm.get("own_vs_oracle") or {}).get("median", float("nan")), len(m["refused"]), sorted(set(m["refused"].values()))))
for s in ("wall_walkback", "stonehenge_walkback"):
    m = load(f"g3maps_{s}.json"); sm = m["summary"]
    print("maps %-24s rollouts %d refused %d: %s" % (s, sm["rollouts"], len(m["refused"]), sorted(set(m["refused"].values()))))

# ---- table: the switch and how long it holds
section("### 切换那一帧和能维持多久")
SW = [("巨石阵，看开再回头", "stonehenge_lookaway"), ("长城，看开再回头（全部段）", "wall_lookaway_all"), ("长城，看开再回头（子集）", "wall_lookaway"), ("长城，倒着退回来（子集）", "wall_return")]
for label, s in SW:
    sm = g3("pilot4", s)["summary"]
    text = line(f"| {label} | ")
    toks = [num(med(sm, "full", k), 1) for k in ("psnr_prev_recorded", "psnr_prev_zero", "psnr_prev_latent")]
    toks += [num(med(sm, "full", k)) for k in ("rho_latent_oracle", "base_revisit_oracle")]
    toks += [num(med(sm, "full", f"rho_persist_{i}")) for i in (1, 2, 3) if med(sm, "full", f"rho_persist_{i}") is not None]
    toks += [num(med(sm, "full", f"rho_recorded_{i}")) for i in (1, 2, 3) if med(sm, "full", f"rho_recorded_{i}") is not None]
    check(f"switch table {s}", text, *toks)
    print("switch %-22s prev %.1f / %.1f / %.1f | latent n: %s | recorded n: %s" % (
        s, med(sm, "full", "psnr_prev_recorded"), med(sm, "full", "psnr_prev_zero"), med(sm, "full", "psnr_prev_latent"),
        [n(sm, "full", f"rho_persist_{i}") for i in (0, 1, 2, 3, 4)], [n(sm, "full", f"rho_recorded_{i}") for i in (1, 2, 3, 4)]))
sm = g3("stageA_009600", "wall_lookaway_all")["summary"]
text = line("- **维持**")
check("switch: other run", text, *[num(med(sm, "full", k)) for k in ("rho_latent_oracle", "rho_persist_1", "rho_persist_2", "rho_persist_3")])

# ---- alpha
section("### 把强度乘上去")
ALABEL = {"wall_lookaway_all": "长城，全部段", "stonehenge_lookaway": "巨石阵，看开再回头"}
for w, label in W.items():
    sm = g3(w, "wall_lookaway_all")["summary"]
    check(f"alpha 1 {w}", line(f"| {label}，1 | 长城，全部段 |"), sgn(med(sm, "full", "follow")), sgn(med(sm, "full", "follow_oracle")), num(med(sm, "full", "keep_rho")), num(med(sm, "full", "keep_psnr_db"), 1))
    for a in (2, 3):
        for s in ("wall_lookaway_all", "stonehenge_lookaway"):
            try:
                g = g3(w, s, a)
            except FileNotFoundError:
                print("alpha %d %-13s %-22s not here yet" % (a, w, s))
                continue
            sm = g["summary"]; f = sm["by_context"]["full"]
            text = line(f"| {label}，{a} | {ALABEL[s]} |")
            toks = [sgn(med(sm, "full", "follow")), sgn(med(sm, "full", "follow_oracle")), num(med(sm, "full", "keep_rho")), num(med(sm, "full", "keep_psnr_db"), 1)]
            check(f"alpha {a} {w} {s}", text, *toks)
            rows = [r for r in g["rows"] if r["context"] == "full"]
            v = [r["follow"] for r in rows]
            print("ALPHA %d %-13s %-22s follow %+.3f (p10 %.2f p90 %.2f; above %d of %d) | vs oracle %+.3f (p10 %.2f p90 %.2f; above %d) (map %+.3f) | keep %.3f / %.1f dB | min %.3f max %.3f | latent %s" % (
                a, w, s, med(sm, "full", "follow"), f["follow"]["p10"], f["follow"]["p90"], f["n_follow_above_gate"], n(sm, "full", "follow"), med(sm, "full", "follow_oracle"), f["follow_oracle"]["p10"], f["follow_oracle"]["p90"],
                f["n_follow_oracle_above_gate"], med(sm, "full", "follow_map_vs_oracle"), med(sm, "full", "keep_rho"), med(sm, "full", "keep_psnr_db"), min(v), max(v), med(sm, "full", "follow_latent_oracle")))
base = {w: med(g3(w, "wall_lookaway_all")["summary"], "full", "keep_psnr_db") for w in W}
print("PSNR drop at alpha 2 on the wall:", {w: round(base[w] - med(g3(w, "wall_lookaway_all", 2)["summary"], "full", "keep_psnr_db"), 1) for w in W})

# ---- the latent-map arm and the base, over the six runs that measured it (both adapters, alpha 1, 2, 3)
tot = above = 0
low = {"stonehenge_lookaway": 9.0, "wall_lookaway_all": 9.0}
ran = {}
for s in ("stonehenge_lookaway", "wall_lookaway_all"):
    for k in ("rho_latent_oracle", "rho_oracle_zero", "follow_latent_oracle"):
        ran[k, s] = []
    for w in W:
        for a in (None, 2, 3):
            sm = g3(w, s, a)["summary"]; rows = [r for r in g3(w, s, a)["rows"] if r["context"] == "full"]
            tot += len(rows); above += sum(r["follow_latent_oracle"] > 0.05 for r in rows)
            low[s] = min(low[s], min(r["rho_latent_oracle"] for r in rows))
            for k in ("rho_latent_oracle", "rho_oracle_zero", "follow_latent_oracle"):
                ran[k, s].append(med(sm, "full", k))
    print("six runs, %-22s latent rho %.3f..%.3f, base %.3f..%.3f, follow %.3f..%.3f, lowest row %.3f" % (
        s, min(ran["rho_latent_oracle", s]), max(ran["rho_latent_oracle", s]), min(ran["rho_oracle_zero", s]), max(ran["rho_oracle_zero", s]),
        min(ran["follow_latent_oracle", s]), max(ran["follow_latent_oracle", s]), low[s]))
print("six runs: rows measured %d, above the gate %d" % (tot, above))
for s in ("stonehenge_lookaway", "wall_lookaway_all"):
    print("latent + oracle at alpha 3:", s, [(w, med(g3(w, s, 3)["summary"], "full", "rho_latent_oracle_oracle"), med(g3(w, s, 3)["summary"], "full", "psnr_visit_latent_oracle")) for w in W])

print()
print("MISSING:", len(missing))
for m in missing:
    print("  ", m)
