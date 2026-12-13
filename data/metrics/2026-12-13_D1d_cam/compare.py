#!/usr/bin/env python3
"""The two entries side by side (D1-d): the same four channels, the same 24,576 weights' worth, the same
data and recipes, once beside the start image at layer 0 (the patch entry: D1's pilot 4 and D1-c's
wrong-context 4) and once beside the camera numbers (cam1 to cam4). Per row: the weights' norm, how much
the model leans on the condition when there is no context (the held-out loss with / without, training.json),
G2 on the held-out wall at strength 1 (g2_table.json for the camera entry; D1-c's g2.json for the patch
entry), and the wall's picture: what it is at 1:1 (read by eye, images/wall_1to1.jpg; the words are this
script's) and how many of the pictures the three measures cover (pictures.json for the camera entry;
pictures_patch.json for the patch entry: its frames of 12 December, read the same way on the pod). Both
context lengths: 24 pictures on the wall.

    python3 compare.py            # writes compare.md and compare.json next to itself
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2026-12-13_D1_context"
ROUGH, Q_LATTICE, KEPT = 1.5, 0.0, 0.5


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else {}


def sgn(x, digits=3):
    return f"{x:+.{digits}f}".replace("-", "\u2212")


def num(x, digits=2):
    return f"{x:.{digits}f}".replace("-", "\u2212")


def covered(r, k):
    return r.get(k, 0.0) >= ROUGH or r.get(f"Q_{k}", -1.0) > Q_LATTICE or r.get(f"K_{k}", 1.0) < KEPT


def wall_pictures(pictures, run):
    rows = list(pictures.get(run, []))                        # both context lengths
    return dict(pictures=len(rows), covered=sum(covered(r, "wall") for r in rows),
                rough=sum(r.get("wall", 0.0) >= ROUGH for r in rows), periodic=sum(r.get("Q_wall", -1.0) > Q_LATTICE for r in rows),
                gone=sum(r.get("K_wall", 1.0) < KEPT for r in rows), kept_median=sorted(r["K_wall"] for r in rows)[len(rows) // 2] if rows else None)


def main():
    training = {r["name"]: r for r in load(HERE / "training.json")}
    table = load(HERE / "g2_table.json")
    weights = load(HERE / "weights.json").get("weights", {})
    pictures, patch_pictures = load(HERE / "pictures.json"), load(HERE / "pictures_patch.json")
    old_g2 = load(OLD / "g2.json")

    def ratio_at(name, step=1200):
        e = [e for e in training[name]["evals"] if e["step"] == step]
        return e[0]["ratio"] if e else None

    def cam(n):
        rows = [r for r in table if r["arm"] == n and r["alpha"] == 1 and r["scene"] == "heldout"]
        by = {r["context"]: r for r in rows}
        return dict(follow=(by["0"]["follow"]["wall"], by["full"]["follow"]["wall"]),
                    keep=((by["0"]["keep_rho"], by["0"]["keep_psnr"]), (by["full"]["keep_rho"], by["full"]["keep_psnr"])))

    def old(name):
        g = old_g2[name]
        return dict(follow=(g["follow"]["wall"]["no_context"], g["follow"]["wall"]["full"]),
                    keep=((g["keep_rho"]["no_context"], g["keep_psnr_db"]["no_context"]), (g["keep_rho"]["full"], g["keep_psnr_db"]["full"])))

    rows = [
        ("第 0 层（D1）", "试超参第 4 组：学习率 1e-3，丢弃 0.9", "pilot4", old("pilot4_heldout"), wall_pictures(patch_pictures, "pilot4_heldout"),
         "16 像素的点阵，盖满"),
        ("相机", "同上（cam1）", "cam1", cam(1), wall_pictures(pictures, "cam1_heldout"), "细织纹，画面还在下面"),
        ("第 0 层（D1）", "错上下文 P = 1（D1-c 第 4 组）", "wrong4", old("wrong4_heldout"), wall_pictures(patch_pictures, "wrong4_heldout"),
         "16 像素的点阵，盖满"),
        ("相机", "同上（cam3）", "cam3", cam(3), wall_pictures(pictures, "cam3_heldout"), "细织纹，画面还在下面"),
        ("相机", "学习率 1e-2（cam2）", "cam2", cam(2), wall_pictures(pictures, "cam2_heldout"), "碎石片马赛克，画面没了"),
        ("相机", "cam1 换种子（cam4）", "cam4", cam(4), wall_pictures(pictures, "cam4_heldout"), "细织纹，画面还在下面"),
    ]
    lines = ["| 入口 | 配方 | 权重的范数 | 没有上下文时带 / 不带条件的损失比 | 墙的跟随：上下文 0 / 满 | 不破坏：ρ / PSNR，上下文 0；满 | 墙的画面（1:1 看的） | "
             "墙的画面：盖着的 / 张数（糙 / 带周期 / 结构没了） | K 的中位数 |",
             "|---|---|---|---|---|---|---|---|---|"]
    out = []
    for entry, recipe, name, g2, pic, look in rows:
        if pic["pictures"]:
            measured = f"{pic['covered']} / {pic['pictures']}（{pic['rough']} / {pic['periodic']} / {pic['gone']}） | {sgn(pic['kept_median'])}"
        else:
            measured = "—（那次没有留 G2 的帧） | —"           # D1-c kept G3's frames, not G2's
        lines.append(
            f"| {entry} | {recipe} | {num(weights.get(name, {}).get('norm'), 1) if weights.get(name, {}).get('norm') is not None else '—'} | {ratio_at(name):.2f} | "
            f"{sgn(g2['follow'][0])} / {sgn(g2['follow'][1])} | {num(g2['keep'][0][0], 3)} / {num(g2['keep'][0][1], 1)} dB；"
            f"{num(g2['keep'][1][0], 3)} / {num(g2['keep'][1][1], 1)} dB | {look} | {measured} |")
        out.append(dict(entry=entry, recipe=recipe, name=name, norm=weights.get(name, {}).get("norm"), ratio=ratio_at(name), g2=g2, picture=pic, look=look))
    (HERE / "compare.md").write_text("\n".join(lines) + "\n")
    (HERE / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
