#!/usr/bin/env python3
"""在 pod 或目标机器上、引擎的 venv 里跑：桥接的 scene_intrinsics 和引擎自己的换算对六个场景逐位相同。

    python bridge/check_intrinsics.py            # 要能 import lingbot 和 wan（引擎装好、在它的 venv 里），不用显卡

桥接不 import 引擎的 get_Ks_transformed（import wan 会在导入时要一块 CUDA 设备，Mac 上的测试跑不了），
而是把那条公式抄在 bridge.py 里（第一行、按 832x480 缩放到流的尺寸、不裁，float32）。这里拿真引擎核。
12 月 14 日在旧的单卡 pod 上核过一次：六个场景都相同。换了引擎的提交或者场景的 intrinsics.npy 就再跑一次。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "protocol"))
import bridge  # noqa: E402


def main() -> int:
    import numpy as np
    import torch
    from lingbot import cli
    from wan.utils.cam_utils import get_Ks_transformed

    width, height = 832, 464
    bad = 0
    for scene, rel in sorted(cli.SCENES.items()):
        d = os.path.join(cli.REPO, rel)
        ks = torch.from_numpy(np.load(os.path.join(d, "intrinsics.npy"))).float()
        want = get_Ks_transformed(ks, height_org=480, width_org=832, height_resize=height, width_resize=width,
                                  height_final=height, width_final=width)[0]        # 引擎只用第一行
        got = bridge.scene_intrinsics(d, width, height)
        same = len(got) == 4 and all(np.float32(a) == np.float32(b) for a, b in zip(got, want))
        bad += not same
        print("%-11s %-12s %s %s  %s  intrinsics.npy 有 %d 行" % (
            scene, rel, "相同" if same else "不同", " ".join("%.6f" % v for v in got),
            " ".join("%.6f" % float(v) for v in want), ks.shape[0]))
    print("K_CHECK", "OK" if not bad else "MISMATCH")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
