#!/usr/bin/env python3
"""转向那一段的分析（G3 的第 6 步，docs/sessions/G3-位姿与稳定.md）。要 numpy 和 Pillow。

  python3 analyze_turn.py <指标目录> [--dump <留图目录>] [--out 结果.json] [--sheet] [--psnr-csv 路径]
  python3 analyze_turn.py --selftest

<指标目录> 是渲染器 --metrics-dir 写的目录，里面有 client_frames.csv（每一拍一行，从上屏第一个神经帧的那一拍起，
那一拍是第 0 拍）。--dump 是 --dump-beats 的目录，里面有 beat_NNNNNN.png 和 beats.csv。不给 --dump 只做第 2 件。

  1. 转向那一段（只看 client_frames.csv）：pose_delta_deg 第一次到 1 度以上是“开始”，最大值是“峰值”，峰值以后
     第一次落回 0.01 度以下是“接上”（重投影放开，画面换成按新朝向生成的神经帧）。报 pose_delta_deg 的分位数
     （整遍、转向那一段各一组）、重投影一拍最多转了多少度、钳到上限的拍数。钳制的上限该定多大看这一组。
  2. 接上那一拍跳不跳（要留图）：接上那一拍对前一拍的 PSNR，和“转向以前、后一拍换了神经帧的相邻两拍”的 PSNR
     的中位数比，低了多少分贝。判法是事先定的（清单第 6 步）：低不到 8 分贝算合规，低 12 分贝以上算不合规，
     中间的看图定。转向以前大多数拍是同一张画面重复，相邻两拍的 PSNR 是无穷大，所以基线只取换了神经帧的那些对
     （相机不动时模型自己前后两帧的差）。--sheet 把接上前、接上后两张和它们的差（乘 4）按 1:1 拼成一张，给人看。

留图要配 --no-hud：HUD 每拍都在变，带着它的 PSNR 量的是 HUD。重复的拍（同一张神经帧、没重投影）竟然对不上时
脚本会提醒。同一个种子引擎也不是逐位可重复的，几遍用来看方向，不当 A/B。

--selftest 不用渲染器：拿合成的留图把“合规”“不合规”“没接上”三种情形各走一遍，判错了退出码不是 0。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np
from PIL import Image

OK_DROP_DB = 8.0          # 低不到这么多：合规
BAD_DROP_DB = 12.0        # 低了这么多以上：不合规
RISE_DEG = 1.0            # pose_delta_deg 到了这个数算转向开始
CAUGHT_DEG = 0.01         # 峰值以后落回这个数以下算接上（重投影的门槛也是 0.01 度）
INF = float("inf")


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    """两张 8 位的图（RGBA）的 PSNR，只算 RGB。逐像素相同是无穷大。"""
    diff = a[..., :3].astype(np.float64) - b[..., :3].astype(np.float64)
    mse = float(np.mean(diff * diff))
    return INF if mse == 0.0 else 10.0 * math.log10(255.0 * 255.0 / mse)


def quantiles(values: list[float]) -> dict:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    q = np.percentile(v, [50, 90, 95, 99])
    return {"n": int(v.size), "p50": float(q[0]), "p90": float(q[1]), "p95": float(q[2]), "p99": float(q[3]),
            "max": float(v.max())}


def maybe(text: str) -> float | None:
    return float(text) if text else None


def load_frames(metrics_dir: str) -> list[dict]:
    with open(os.path.join(metrics_dir, "client_frames.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        r["beat"] = i                       # 第 0 拍是上屏第一个神经帧的那一拍
        r["delta"] = maybe(r.get("pose_delta_deg"))
        r["applied"] = float(r.get("warp_applied_deg") or 0.0)
        r["clamped"] = r.get("warp_clamped") == "1"
    return rows


def find_turn(frames: list[dict]) -> dict:
    known = [r for r in frames if r["delta"] is not None]
    rise = next((r for r in known if r["delta"] >= RISE_DEG), None)
    if rise is None:
        return {"rise": None, "peak": None, "catchup": None, "why": "pose_delta_deg 没有到过 %.1f 度" % RISE_DEG}
    after = [r for r in known if r["beat"] >= rise["beat"]]
    peak = max(after, key=lambda r: r["delta"])
    caught = next((r for r in after if r["beat"] > peak["beat"] and r["delta"] < CAUGHT_DEG), None)
    return {
        "rise": rise["beat"], "peak": peak["beat"], "peak_deg": peak["delta"],
        "catchup": caught["beat"] if caught else None,
        "why": None if caught else "峰值 %.2f 度在第 %d 拍，以后没有落回 %.2f 度以下" % (peak["delta"], peak["beat"], CAUGHT_DEG),
        "turn_deg": peak["delta"],
    }


def analyze(metrics_dir: str, dump_dir: str | None, sheet: bool, psnr_csv: str | None) -> dict:
    frames = load_frames(metrics_dir)
    turn = find_turn(frames)
    deltas_all = [r["delta"] for r in frames if r["delta"] is not None]
    out: dict = {"metrics": metrics_dir, "dump": dump_dir, "beats": len(frames), "turn": turn,
                 "pose_delta_deg": {"all": quantiles(deltas_all)}}
    if turn["catchup"] is not None:
        window = [r for r in frames if turn["rise"] <= r["beat"] <= turn["catchup"]]
        out["pose_delta_deg"]["turn"] = quantiles([r["delta"] for r in window if r["delta"] is not None])
        out["warp"] = {"applied_max_deg": max(r["applied"] for r in window), "clamped_beats": sum(r["clamped"] for r in window)}
    if dump_dir is None:
        out["psnr"] = None
        return out

    with open(os.path.join(dump_dir, "beats.csv"), newline="") as f:
        beats = list(csv.DictReader(f))
    row_of = {r["t_submit_ns"]: r for r in frames}
    dumped: dict[int, dict] = {}
    for b in beats:
        r = row_of.get(b["t_submit_ns"])
        if r is None:
            raise SystemExit("beats.csv 里第 %s 拍的时刻在 client_frames.csv 里找不到：两份不是同一次运行的" % b["beat"])
        if int(b["beat"]) != r["beat"]:
            raise SystemExit("beats.csv 里第 %s 拍在 client_frames.csv 里是第 %d 拍" % (b["beat"], r["beat"]))
        b["frame"] = r
        dumped[r["beat"]] = b
    numbers = sorted(dumped)
    out["dumped"] = {"first": numbers[0], "last": numbers[-1], "count": len(numbers)}
    if numbers != list(range(numbers[0], numbers[-1] + 1)):
        raise SystemExit("留图不连贯：%d 到 %d 拍之间少了 %d 拍" % (numbers[0], numbers[-1],
                                                       numbers[-1] - numbers[0] + 1 - len(numbers)))

    # 相邻两拍的 PSNR；重复的拍（同一张神经帧、没重投影）要是还对不上，画面里就有别的东西在变
    rows, previous, repeat_mismatch = [], None, 0
    images: dict[int, np.ndarray] = {}
    keep = {n for n in (turn["catchup"], (turn["catchup"] or 0) - 1) if n is not None and n in dumped}
    for n in numbers:
        b = dumped[n]
        img = np.asarray(Image.open(os.path.join(dump_dir, b["file"])).convert("RGBA"))
        if n in keep:
            images[n] = img
        if previous is not None:
            value = psnr_db(previous[1], img)
            f0, f1 = previous[0]["frame"], b["frame"]
            repeat = f1["frame_id"] == f0["frame_id"] and f1["applied"] == 0.0 and f0["applied"] == 0.0
            repeat_mismatch += repeat and math.isfinite(value)
            rows.append({"beat": n, "t_submit_ns": b["t_submit_ns"], "frame_id": f1["frame_id"],
                         "upload": f1["frame_id"] != f0["frame_id"], "pose_delta_deg": f1["delta"],
                         "warp_applied_deg": f1["applied"], "psnr_prev_db": value})
        previous = (b, img)
    out["psnr"] = {"repeat_pairs_finite": repeat_mismatch}

    def pairs(low: int, high: int) -> list[float]:
        return [r["psnr_prev_db"] for r in rows if low <= r["beat"] <= high and r["upload"]]

    catchup = turn["catchup"]
    if catchup is None:
        out["psnr"]["verdict"] = "没接上"
    elif catchup not in dumped or catchup - 1 not in dumped:
        out["psnr"]["verdict"] = "缺图"
        out["psnr"]["why"] = "接上的第 %d 拍或它的前一拍没有留图" % catchup
    else:
        base = pairs(numbers[0], turn["rise"] - 1)
        if not base:
            base = [r["psnr_prev_db"] for r in rows if r["beat"] < turn["rise"]]
        baseline = float(np.median(base)) if base else INF
        value = next(r["psnr_prev_db"] for r in rows if r["beat"] == catchup)
        drop = baseline - value
        verdict = "合规" if drop < OK_DROP_DB else "不合规" if drop >= BAD_DROP_DB else "看图定"
        during = [r for r in rows if turn["rise"] <= r["beat"] <= catchup]
        out["psnr"].update({
            "baseline_db": baseline, "baseline_pairs": len(base),
            "baseline_min_db": min(base) if base else None, "baseline_max_db": max(base) if base else None,
            "catchup_db": value, "drop_db": drop, "verdict": verdict,
            "catchup_delta_prev_deg": dumped[catchup - 1]["frame"]["delta"],
            "turn_uploads_min_db": min((r["psnr_prev_db"] for r in during if r["upload"] and math.isfinite(r["psnr_prev_db"])),
                                       default=None),
        })
        if sheet:
            a, c = images[catchup - 1], images[catchup]
            diff = np.clip(np.abs(a[..., :3].astype(np.int16) - c[..., :3].astype(np.int16)) * 4, 0, 255).astype(np.uint8)
            w = a.shape[1]
            sheet_image = Image.new("RGB", (3 * w + 16, a.shape[0]), (255, 255, 255))
            sheet_image.paste(Image.fromarray(a[..., :3]), (0, 0))
            sheet_image.paste(Image.fromarray(c[..., :3]), (w + 8, 0))
            sheet_image.paste(Image.fromarray(diff), (2 * w + 16, 0))
            path = os.path.join(dump_dir, "catchup_%06d.png" % catchup)
            sheet_image.save(path)
            out["psnr"]["sheet"] = path
    if psnr_csv:
        with open(psnr_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        out["psnr"]["csv"] = psnr_csv
    return out


def show_db(value: float | None) -> str:
    if value is None:
        return "没有"
    return "无穷大" if math.isinf(value) else "%.2f 分贝" % value


def show_q(q: dict, unit: str) -> str:
    if not q.get("n"):
        return "没有数"
    return ("n %d，p50 %.2f、p90 %.2f、p95 %.2f、p99 %.2f、最大 %.2f %s"
            % (q["n"], q["p50"], q["p90"], q["p95"], q["p99"], q["max"], unit))


def report(out: dict) -> None:
    t = out["turn"]
    print("指标：%s，一共 %d 拍；留图：%s" % (out["metrics"], out["beats"], out["dump"] or "没有"))
    if t["rise"] is None:
        print("转向：%s" % t["why"])
    else:
        print("转向：第 %d 拍开始（pose_delta_deg 到 %.1f 度），第 %d 拍峰值 %.2f 度，%s"
              % (t["rise"], RISE_DEG, t["peak"], t["peak_deg"],
                 ("第 %d 拍接上（落回 %.2f 度以下），转向那一段 %d 拍" % (t["catchup"], CAUGHT_DEG, t["catchup"] - t["rise"] + 1))
                 if t["catchup"] is not None else "没有接上（%s）" % t["why"]))
    print("pose_delta_deg，整遍：" + show_q(out["pose_delta_deg"]["all"], "度"))
    if "turn" in out["pose_delta_deg"]:
        print("pose_delta_deg，转向那一段：" + show_q(out["pose_delta_deg"]["turn"], "度"))
        print("重投影，转向那一段：一拍最多转了 %.2f 度，钳到上限 %d 拍" % (out["warp"]["applied_max_deg"], out["warp"]["clamped_beats"]))
    p = out["psnr"]
    if p is None:
        return
    d = out["dumped"]
    print("留图：第 %d 到 %d 拍，%d 张" % (d["first"], d["last"], d["count"]))
    if p["repeat_pairs_finite"]:
        print("提醒：重复的拍里有 %d 对相邻两拍对不上。画面里有别的东西在变（HUD 没关？），PSNR 不干净" % p["repeat_pairs_finite"])
    if "catchup_db" not in p:
        print("接上那一拍：%s%s" % (p["verdict"], "（%s）" % p["why"] if p.get("why") else ""))
        return
    print("接上那一拍（第 %d 拍）：对前一拍 %s；转向以前换了神经帧的 %d 对相邻两拍的 PSNR 中位数 %s（最低 %s，最高 %s）；低 %s"
          % (t["catchup"], show_db(p["catchup_db"]), p["baseline_pairs"], show_db(p["baseline_db"]),
             show_db(p["baseline_min_db"]), show_db(p["baseline_max_db"]),
             "无穷大" if math.isinf(p["drop_db"]) else "%.2f 分贝" % p["drop_db"]))
    print("接上前一拍的 pose_delta_deg 是 %.3f 度；转向期间换帧的拍里 PSNR 最低 %s"
          % (p["catchup_delta_prev_deg"], show_db(p["turn_uploads_min_db"])))
    print("判定：%s（事先定的：低不到 %.0f 分贝合规，低 %.0f 分贝以上不合规）" % (p["verdict"], OK_DROP_DB, BAD_DROP_DB))
    if p.get("sheet"):
        print("给人看的：左是接上前一拍，中是接上那一拍，右是差乘 4：%s" % p["sheet"])


# ---- 自检：合成的留图 ----

def selftest() -> int:
    """合成的世界：一条宽的全景图，转 1 度画面横移 fx·弧度（圆筒全景，转角可以相加）。模型出的帧是全景图在“生成
    时的朝向”上的一个窗口，带高斯噪声；合规的模型按给它的位姿取窗口，不合规的永远取 0 度的。客户端每一拍把上屏
    的帧按 warp_applied_deg 转过去（重投影）。两种模型在接上以前看到的是同一串画面，分别只出在接上那一拍：
    合规的模型给的是已经转过去的帧，画面不动；不合规的给的是 0 度的帧，画面跳回去。"""
    width, height = 208, 116
    fx = 0.5 * width
    pan_w = 3 * width
    x = np.arange(pan_w)[None, :]
    y = np.arange(height)[:, None]
    panorama = np.stack([
        np.broadcast_to(x * 255 // pan_w, (height, pan_w)),
        np.broadcast_to(y * 255 // height, (height, pan_w)),
        ((x // 17 + y // 13) % 2) * 200,
    ], axis=2).astype(np.uint8)
    centre = width + int(round(fx * math.radians(10.0)))          # 0 度的窗口落在全景图的中段

    def shift(deg: float) -> float:
        return fx * math.radians(deg)

    def render(offset_px: float) -> np.ndarray:
        """全景图上从 offset_px 起的 width 列，x 方向双线性。"""
        base = centre + offset_px - width / 2
        x0 = math.floor(base)
        frac = base - x0
        return (1.0 - frac) * panorama[:, x0:x0 + width] + frac * panorama[:, x0 + 1:x0 + 1 + width]

    def run(compliant: bool, last_beat: int, root: str) -> dict:
        rng = np.random.default_rng(7)
        noise: dict[int, np.ndarray] = {}                            # 每张神经帧自己的噪声（模型的），跟着帧走
        os.makedirs(os.path.join(root, "metrics"))
        dump = os.path.join(root, "beats")
        os.makedirs(dump)
        yaw = lambda b: 5.0 * min(max(b - 199, 0), 4)                # 第 200 拍起每拍 5 度，4 拍转完 20 度
        first = 150

        def picture(b: int, applied: float) -> np.ndarray:
            """第 b 拍上屏的画面：第 b // 4 张神经帧，生成时的朝向是 80 拍以前的。"""
            k = b // 4
            gen = yaw(4 * k - 80)
            base = shift(gen) if compliant else 0.0
            if k not in noise:
                noise[k] = rng.normal(0.0, 3.0, (height, width, 3))
            roll = int(round(shift(applied)))
            grain = np.roll(noise[k], -roll, axis=1) if roll else noise[k]   # 帧自己的噪声跟着转过去，取整到像素
            return np.clip(render(base + shift(applied)) + grain, 0.0, 255.0).astype(np.uint8)

        with open(os.path.join(root, "metrics", "client_frames.csv"), "w", newline="") as f, \
                open(os.path.join(dump, "beats.csv"), "w", newline="") as g:
            w = csv.writer(f)
            g = csv.writer(g)
            w.writerow(["t_submit_ns", "frame_id", "pose_delta_deg", "warp_applied_deg", "warp_clamped"])
            g.writerow(["beat", "t_submit_ns", "chunk", "idx", "upload", "pose_delta_deg", "warp_applied_deg", "file"])
            for b in range(last_beat + 1):
                delta = yaw(b) - yaw(4 * (b // 4) - 80)
                applied = min(delta, 25.0) if delta >= 0.01 else 0.0
                w.writerow([b * 16666666, b // 4 + 1, "%.6f" % delta, "%.6f" % applied, int(delta > 25.0)])
                if b >= first:
                    rgba = np.concatenate([picture(b, applied), np.full((height, width, 1), 255, np.uint8)], axis=2)
                    name = "beat_%06d.png" % b
                    Image.fromarray(rgba).save(os.path.join(dump, name))
                    g.writerow([b, b * 16666666, 0, b // 4, int(b % 4 == 0), "%.6f" % delta, "%.6f" % applied, name])
        return analyze(os.path.join(root, "metrics"), dump, sheet=True, psnr_csv=os.path.join(root, "psnr.csv"))

    failures = 0

    def expect(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print("%s %s%s" % ("[PASS]" if ok else "[FAIL]", label, "：" + detail if detail else ""))
        failures += not ok

    def db(value: float | None) -> str:
        if value is None:
            return "没有"
        return "无穷大" if math.isinf(value) else "%.2f 分贝" % value

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for label, compliant, last, verdict in (("合规的模型", True, 330, "合规"), ("不合规的模型", False, 330, "不合规"),
                                                ("没接上", False, 283, "没接上")):
            out = run(compliant, last, os.path.join(tmp, label))
            p = out["psnr"]
            expect(label + "：" + verdict, p["verdict"] == verdict,
                   "判定 %s，接上那一拍 %s，基线 %s，低 %s" % (p["verdict"], db(p.get("catchup_db")), db(p.get("baseline_db")),
                                                            db(p.get("drop_db"))))
            if verdict != "没接上":
                expect(label + "：接上的拍号是 284，前一拍的 pose_delta_deg 是 15 度",
                       out["turn"]["catchup"] == 284 and abs(p["catchup_delta_prev_deg"] - 15.0) < 1e-6,
                       "第 %s 拍，前一拍 %.2f 度" % (out["turn"]["catchup"], p["catchup_delta_prev_deg"]))
            if label == "合规的模型":
                expect("合规的模型：落差小于 3 分贝", p["drop_db"] < 3.0, db(p["drop_db"]))
                expect("合规的模型：拼图是三张并排", Image.open(p["sheet"]).size == (3 * width + 16, height))
                expect("合规的模型：逐拍的 PSNR 表是表头加 180 行", sum(1 for _ in open(p["csv"])) == 181)
            if label == "不合规的模型":
                expect("不合规的模型：落差大于 12 分贝", p["drop_db"] > 12.0, db(p["drop_db"]))
            expect(label + "：重复的拍都对得上", p["repeat_pairs_finite"] == 0)
    print("%s analyze_turn 自检" % ("[PASS]" if failures == 0 else "[FAIL]"))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="转向那一段的分析（G3 的第 6 步）")
    parser.add_argument("metrics", nargs="?", help="渲染器的 --metrics-dir")
    parser.add_argument("--dump", help="--dump-beats 的目录")
    parser.add_argument("--out", help="结果写成 JSON；不给是 <dump>/turn_summary.json，没有 dump 是 <metrics>/turn_summary.json")
    parser.add_argument("--sheet", action="store_true", help="把接上前后的两张和它们的差拼成一张 1:1 的图")
    parser.add_argument("--psnr-csv", help="逐拍的 PSNR 写成 CSV；不给是 <dump>/psnr.csv")
    parser.add_argument("--selftest", action="store_true", help="拿合成的留图自检")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.metrics:
        parser.error("要给指标目录（或者 --selftest）")
    out = analyze(args.metrics, args.dump, args.sheet,
                  args.psnr_csv or (os.path.join(args.dump, "psnr.csv") if args.dump else None))
    report(out)
    path = args.out or os.path.join(args.dump or args.metrics, "turn_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("结果写进了 %s" % path)
    p = out["psnr"]
    if p is None or p.get("verdict") in ("没接上", "缺图"):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
