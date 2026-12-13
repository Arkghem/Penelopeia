#!/usr/bin/env python3
"""在截图里找信标，和按转角手算的投影比。用法：python3 beacon_positions.py [目录]

信标的琥珀色在真帧（湖）上好认，在测试卡上认不出来（颜色太杂），所以只量回放的两张。
转角取自各自的日志：转向中间那张取截图那一拍的重投影角度，稳态那张取玩家的偏航。
内参和信标的位置取自 run_smoke.sh 里回放那两遍的参数。
目录里要有 replay_lake_turn.txt、replay_lake.txt 和 images/ 下的两张截图；不给就是本脚本所在的目录（第二批）。
"""
import math
import os
import re
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
FX, FY, CX, CY = 415.530, 401.836, 415.778, 231.785      # 832 x 464 的像素，渲染器启动时打印
BEACONS = ((4.0, 4.0, 24.0), (12.0, 4.0, 38.0))          # x，底面离相机多远（向下为正），z


def yaw_of(log):
    """截图那一拍的偏航：有“重投影 X 度”就是它，否则是稳态，取玩家偏航的最大值。"""
    text = open(os.path.join(BASE, log), encoding="utf-8").read()
    shot = re.search(r"重投影 ([\d.]+) 度）", text)
    if shot:
        return float(shot[1])
    return float(re.search(r"转角 p50 [\d.]+ 度，p95 [\d.]+，最大 ([\d.]+)", text)[1])


def project(x, base_y, z, yaw_deg):
    t = math.radians(yaw_deg)
    xp, zp = x * math.cos(t) - z * math.sin(t), x * math.sin(t) + z * math.cos(t)
    return FX * xp / zp + CX, CY + FY * base_y / zp, CY - FY * (6.0 - base_y) / zp   # x，底，顶


def found(path):
    """x 在 330 以右（HUD 面板外面）的琥珀色像素，按列聚成几簇。"""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    px = im.load()
    columns = {}
    for y in range(h):
        for x in range(330, w):
            r, g, b = px[x, y]
            if r > 200 and g > 140 and b < 150 and r - b > 70 and g > 0.55 * r:
                columns.setdefault(x, []).append(y)
    xs = sorted(columns)
    groups, cur = [], [xs[0]]
    for x in xs[1:]:
        if x - cur[-1] <= 2:
            cur.append(x)
        else:
            groups.append(cur)
            cur = [x]
    groups.append(cur)
    # 一簇至少 30 个像素：画面里零星几个偏黄的像素（树叶的高光）不算
    return [(sum(g) / len(g), g[0], g[-1], min(y for x in g for y in columns[x]), max(y for x in g for y in columns[x]),
             sum(len(columns[x]) for x in g)) for g in groups if sum(len(columns[x]) for x in g) >= 30]


def main():
    worst = 0.0
    for name, log in (("replay_lake_turn.png", "replay_lake_turn.txt"), ("replay_lake.png", "replay_lake.txt")):
        yaw = yaw_of(log)
        print(f"{name}：偏航 {yaw:.2f} 度（取自 {log}）")
        clusters = found(os.path.join(BASE, "images", name))
        assert len(clusters) == len(BEACONS), f"找到 {len(clusters)} 簇，应该是 {len(BEACONS)}"
        for (cx, left, right, top, bottom, count), (x, base_y, z) in zip(clusters, BEACONS):
            u, vb, vt = project(x, base_y, z, yaw)
            d = abs(cx - u)
            worst = max(worst, d)
            print(f"  信标 ({x:g}, {base_y:g}, {z:g})：图里 x {left} 到 {right}，中心 {cx:.1f}，y {top} 到 {bottom}，{count} 个像素；"
                  f"手算 x {u:.1f}，y {vt:.1f} 到 {vb:.1f}；x 差 {d:.1f} 像素")
    print(f"x 上最大的差 {worst:.1f} 像素：{'对得上' if worst < 1.5 else '对不上'}")


if __name__ == "__main__":
    main()
