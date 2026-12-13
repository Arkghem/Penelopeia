#!/usr/bin/env python3
"""G2 of the wrong-context adapters (train/pilot_wrong.sh -> train/eval_adapter.py), and of the pilot's
fourth configuration, which is the same one trained without wrong-context samples: the follow per perturbation
with no rolling context and with all of it, and keep. Medians over the rows of an evaluation, as its summary has
them (12 rows on the held-out wall rollouts, 28 on stonehenge).

    python3 g2.py            # writes g2.md and g2.json next to itself
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT4 = HERE.parent / "2026-12-12_D1_stageA" / "eval"
KINDS = (("wall", "墙"), ("layout", "布局"), ("floor", "地面"), ("mirror", "镜像"))
SCENES = (("heldout", "长城的留出 rollout"), ("stonehenge", "巨石阵（没见过的场景）"))
ADAPTERS = [("pilot4", "试超参第 4 组（P = 0）")] + [(f"wrong{n}", f"第 {n} 组") for n in (1, 2, 3, 4)]


def load(name, scene):
    path = (PILOT4 if name == "pilot4" else HERE / "g2") / f"{name}_{scene}.json"
    return json.loads(path.read_text())["summary"] if path.is_file() else None


def med(s, context, *keys):
    """The median under one context length, down a path of keys; None where there is none."""
    node = s.get(context) or {}
    for key in keys:
        node = (node or {}).get(key)
    return float(node["median"]) if isinstance(node, dict) and node.get("median") is not None else None


def slash(s, *keys, digits=3, signed=True):
    fmt = lambda v: "—" if v is None else (f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}").replace("-", "−")
    return f"{fmt(med(s, '0', *keys))} / {fmt(med(s, 'full', *keys))}"


def main():
    out, text = {}, ""
    for scene, title in SCENES:
        head = ["适配器"] + [f"跟随：{label}（上下文 0 / 满）" for _, label in KINDS] + ["不破坏 ρ（0 / 满）", "不破坏 PSNR（dB，0 / 满）"]
        lines = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for name, label in ADAPTERS:
            s = load(name, scene)
            if s is None:
                continue
            cells = [slash(s, "follow", key) for key, _ in KINDS] + [slash(s, "keep_rho", signed=False),
                                                                     slash(s, "keep_psnr_db", digits=1, signed=False)]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
            out[f"{name}_{scene}"] = dict(
                follow={key: dict(no_context=med(s, "0", "follow", key), full=med(s, "full", "follow", key)) for key, _ in KINDS},
                keep_rho=dict(no_context=med(s, "0", "keep_rho"), full=med(s, "full", "keep_rho")),
                keep_psnr_db=dict(no_context=med(s, "0", "keep_psnr_db"), full=med(s, "full", "keep_psnr_db")),
                rows=s["full"]["keep_rho"]["n"])
        text += "\n".join(lines) + "\n\n"
    (HERE / "g2.md").write_text(text)
    (HERE / "g2.json").write_text(json.dumps(out, indent=1))
    print(text, end="")


if __name__ == "__main__":
    main()
