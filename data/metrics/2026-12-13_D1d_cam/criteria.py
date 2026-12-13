#!/usr/bin/env python3
"""The criteria of D1-d as they were set down before anything ran (docs/sessions/D1-d-相机入口.md), read off
G2 at strength 1, for each of the four configurations. From g2_table.json (g2_table.py: the evaluations and
the three measures of pictures.json).

    python3 criteria.py            # writes criteria.md and criteria.json next to itself

    第 1 条  干净地跟随：留出的长城，上下文 0 和上下文满，“墙”的跟随中位数都 ≥ +0.10；
             墙的 24 张画面里盖着纹理的（粗糙比 ≥ 1.5 或周期 Q > 0）不超过 2 张
    第 2 条  不破坏：条件是自己标签时不破坏 ρ ≥ 0.90、PSNR ≥ 20 dB（两种上下文）；
             自己的标签的画面里盖着纹理的不超过六分之一
    第 3 条  回访（G3），不在 G2 里：只有前两条都过的组才做，没有组做

第 1 条 is read twice. As written: the two measures, roughness and period, which were made for the patch
entry's lattice. And with the third measure, K (pictures.py: the base's band-pass structure replaced in
the wall's rectangle), which was added after the first strength-1 pictures showed a mosaic of stone chips
that the two do not see; the eye at 1:1 (images/wall_1to1.jpg) agrees with K on every configuration. The
decision holds itself to the second reading, and the document says so.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLLOW, COVERED, KEEP_RHO, KEEP_PSNR, OWN_SHARE = 0.10, 2, 0.90, 20.0, 1 / 6
ARMS = (1, 2, 3, 4)
WHAT = {1: "学习率 1e-3", 2: "学习率 1e-2", 3: "错上下文 P = 1.0", 4: "cam1 换种子"}
LOOK = {1: "细织纹，画面还在下面", 2: "碎石片马赛克，画面没了", 3: "细织纹，画面还在下面", 4: "细织纹，画面还在下面"}


def sgn(x):
    return f"{x:+.3f}".replace("-", "\u2212")


def main():
    rows = json.loads((HERE / "g2_table.json").read_text())
    out = {}
    for n in ARMS:
        mine = [r for r in rows if r["arm"] == n and r["alpha"] == 1 and r["scene"] == "heldout"]
        if len(mine) != 2:
            continue
        by = {r["context"]: r for r in mine}
        zero, full = by["0"], by["full"]
        strengths = {}
        for a in (1, 2, 4):
            strengths[str(a)] = {r["context"]: r["follow"]["wall"] for r in rows
                                 if r["arm"] == n and r["alpha"] == a and r["scene"] == "heldout"}
        c = dict(what=WHAT[n], look=LOOK[n],
                 follow_wall={"0": zero["follow"]["wall"], "full": full["follow"]["wall"]},
                 follow_wall_all_strengths=strengths,
                 keep_rho=min(zero["keep_rho"], full["keep_rho"]), keep_psnr=min(zero["keep_psnr"], full["keep_psnr"]),
                 wall_pictures=zero["wall_pictures"] + full["wall_pictures"],
                 wall_covered=zero["wall_covered"] + full["wall_covered"],      # 粗糙比或周期：事先写下的两个量
                 wall_gone=zero["wall_gone"] + full["wall_gone"],               # 结构没了：事后补的量
                 own_pictures=sum(r["samples"] for r in mine),
                 own_covered=zero["own_covered"] + full["own_covered"])
        follows = min(c["follow_wall"].values()) >= FOLLOW
        c["criterion_1_as_written"] = bool(follows and c["wall_covered"] <= COVERED)
        c["criterion_1_with_k"] = bool(follows and c["wall_gone"] <= COVERED)
        c["criterion_2"] = bool(c["keep_rho"] >= KEEP_RHO and c["keep_psnr"] >= KEEP_PSNR
                                and c["own_covered"] <= OWN_SHARE * c["own_pictures"])
        out[f"cam{n}"] = c
    lines = ["| 组 | 是什么 | 墙的跟随：上下文 0 / 满 | 墙的画面：事先的两个量盖着 / K 结构没了（张数） | 1:1 看到的 | 不破坏：ρ / PSNR | "
             "自己的标签的画面：盖着（张数） | 第 1 条：按字面 / 加上 K | 第 2 条 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, c in out.items():
        verdict = lambda ok: "过" if ok else "不过"  # noqa: E731
        lines.append(f"| {name} | {c['what']} | {sgn(c['follow_wall']['0'])} / {sgn(c['follow_wall']['full'])} | "
                     f"{c['wall_covered']} / {c['wall_gone']}（{c['wall_pictures']}） | {c['look']} | "
                     f"{c['keep_rho']:.3f} / {c['keep_psnr']:.1f} dB | {c['own_covered']}（{c['own_pictures']}） | "
                     f"{verdict(c['criterion_1_as_written'])} / {verdict(c['criterion_1_with_k'])} | {verdict(c['criterion_2'])} |")
    (HERE / "criteria.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (HERE / "criteria.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
