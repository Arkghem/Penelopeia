#!/usr/bin/env python3
"""The recording reader on a recording made here, file by file, in the layout bridge/record_chunks.py and
train/pseudo_depth.py write. CPU only:

    python3 -m unittest discover -s train -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from depth_adapter import sequence_condition
from engine_lite import plucker
from trainer import Rollout

W, H, F = 48, 32, 4                       # a 48x32 frame: a 6x4 latent grid
LAT_W, LAT_H = W // 8, H // 8


def pose(z=0.5):
    m = np.eye(4, dtype=np.float32)
    m[2, 3] = z
    return m


def make_recording(root: Path, gauge: dict | None = None):
    """Two rollouts. Rollout 0: four complete chunks and one the recording stopped inside. Rollout 1:
    chunk 7 has no latents (dropped), so 8 is lost too; chunk 6 is the last with depth."""
    root.mkdir(parents=True)
    rows = [(0, 0, 13), (0, 1, 16), (0, 2, 16), (0, 3, 16), (0, 4, 9),
            (1, 5, 13), (1, 6, 16), (1, 7, 16), (1, 8, 16)]
    (root / "session.json").write_text(json.dumps(dict(width=W, height=H, chunk_size=F, prompt="a lake")))
    (root / "chunks.jsonl").write_text("".join(json.dumps(dict(chunk=c, rollout=r, frames=n)) + "\n" for r, c, n in rows))
    poses = "".join(json.dumps(dict(chunk=c, rollout=r, poses=[np.eye(4).ravel().tolist()] +
                                    [pose(0.25 * (k + 1)).ravel().tolist() for k in range(F - 1)])) + "\n"
                    for r, c, _ in rows)
    (root / "poses.jsonl").write_text(poses)
    np.save(root / "intrinsics.npy", np.tile(np.array([[600.0, 600.0, 416.0, 240.0]], dtype=np.float32), (9, 1)))
    for d in ("latents", "depth", "anchor"):
        (root / d).mkdir()
    g = np.random.default_rng(0)
    for r, c, n in rows:
        if c != 7:
            np.save(root / "latents" / f"chunk_{c:06d}.npy", g.normal(size=(16, F, LAT_H, LAT_W)).astype(np.float16))
        if c in (0, 1, 2, 3, 5, 6):
            np.save(root / "depth" / f"chunk_{c:06d}.npy", g.random((F, LAT_H, LAT_W)).astype(np.float32))
    for r, latents in ((0, 16), (1, 8)):          # the y of every usable chunk: 4 chunks, then 2
        np.save(root / "anchor" / f"rollout_{r:04d}.npy", g.normal(size=(20, F, LAT_H, LAT_W)).astype(np.float16))
        np.save(root / "anchor" / f"y_rollout_{r:04d}.npy",
                g.normal(size=(20, latents, LAT_H, LAT_W)).astype(np.float16))
    if gauge is not None:
        (root / "gauge_flow.json").write_text(json.dumps(dict(rollouts=gauge)))


def depth_of(root, c):
    return np.load(root / "depth" / f"chunk_{c:06d}.npy")


class TestRecording(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "lake_forward"
        make_recording(self.root, gauge={"0": dict(a=2.0, b=0.1)})
        import dataset
        self.dataset = dataset

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_runs_stop_where_the_data_stops(self):
        rec = self.dataset.Recording(self.root)
        for depth in ("none", "raw", "gauge"):
            self.assertEqual(rec.rollout_chunks(0, depth), [0, 1, 2, 3], depth)     # 4 was cut short
            self.assertEqual(rec.rollout_chunks(1, depth), [5, 6], depth)           # 7 has no latents: 8 is lost
        self.assertEqual([e["rollout"] for e in rec.rollouts("random")], [0, 1])
        self.assertEqual(rec.rollout_chunks(1, "random"), [5, 6])        # 7 has no latents: random depth or not
        with self.assertRaises(ValueError):
            rec.rollouts("nonsense")

    def test_what_each_depth_mode_needs(self):
        rec = self.dataset.Recording(self.root)
        self.assertEqual([e["rollout"] for e in rec.rollouts("none")], [0, 1])
        self.assertEqual([e["rollout"] for e in rec.rollouts("raw")], [0, 1])
        self.assertEqual([e["rollout"] for e in rec.rollouts("gauge")], [0])         # rollout 1 has no calibration
        self.assertTrue(all(e["calibrated"] for e in rec.rollouts("gauge")))
        self.assertEqual([e["calibrated"] for e in rec.rollouts("raw")], [True, False])  # only reports a gauge

    def test_a_gauge_without_an_affine_or_above_the_gate_score_does_not_train(self):
        root = Path(self.tmp.name) / "gated"
        make_recording(root, gauge={"0": dict(a=2.0, b=0.1, score=0.3), "1": dict(ok=False, error="refused")})
        rec = self.dataset.Recording(root)
        self.assertEqual([e["rollout"] for e in rec.rollouts("gauge")], [0])
        rec.gate_score = 0.2
        self.assertEqual(rec.rollouts("gauge"), [])

    def test_the_tag_picks_another_label_set_and_its_gauge(self):
        (self.root / "depth_metric").mkdir()
        for f in (self.root / "depth").iterdir():
            f.rename(self.root / "depth_metric" / f.name)
        (self.root / "gauge_flow_metric.json").write_text(
            json.dumps(dict(rollouts={"0": dict(a=2.5, b=0.0), "1": dict(a=2.5, b=0.0)})))
        plain, metric = self.dataset.Recording(self.root), self.dataset.Recording(self.root, depth_tag="_metric")
        self.assertEqual(plain.rollouts("gauge"), [])                              # no depth/ left
        self.assertEqual([e["rollout"] for e in metric.rollouts("gauge")], [0, 1])
        self.assertEqual(metric._depth(0).parent.name, "depth_metric")
        ro = metric.load(metric.rollouts("gauge")[0], torch.device("cpu"))
        self.assertTrue(torch.allclose(ro.cond[0, 0], 2.5 * torch.from_numpy(
            np.load(self.root / "depth_metric" / "chunk_000000.npy"))))      # q = a * d + b from that set

    def test_without_a_calibration_nothing_is_trainable_in_gauge_mode(self):
        root = Path(self.tmp.name) / "no_gauge"
        make_recording(root)
        rec = self.dataset.Recording(root)
        self.assertEqual(rec.rollouts("gauge"), [])
        self.assertEqual(len(rec.rollouts("raw")), 2)

    def test_without_the_y_of_every_chunk_the_recording_is_refused_by_name(self):
        (self.root / "anchor" / "y_rollout_0001.npy").unlink()
        rec = self.dataset.Recording(self.root)
        with self.assertRaisesRegex(FileNotFoundError, "y_rollout_0001.npy.*record it again"):
            rec.rollouts("none")

    def test_without_poses_nothing_is_usable(self):
        (self.root / "poses.jsonl").unlink()
        self.assertEqual(self.dataset.Recording(self.root).rollouts("none"), [])

    def test_a_missing_pose_row_counts_as_missing(self):
        lines = self.root.joinpath("poses.jsonl").read_text().splitlines()
        lines[1] = json.dumps(dict(chunk=1, rollout=0, poses=None))
        self.root.joinpath("poses.jsonl").write_text("\n".join(lines) + "\n")
        rec = self.dataset.Recording(self.root)
        self.assertEqual(rec.rollout_chunks(0, "none"), [0])
        self.assertEqual([(e["rollout"], e["chunks"]) for e in rec.rollouts("none")],
                         [(1, [5, 6])])                        # one chunk on its own is not a rollout

    def test_scan_tags_every_rollout_with_its_prompt(self):
        items, grid = self.dataset.scan([str(self.root)], "raw")
        self.assertEqual([i["rollout"] for i in items], [0, 1])
        self.assertEqual({i["prompt"] for i in items}, {"a lake"})
        self.assertEqual(items[0]["chunks"], [0, 1, 2, 3])
        self.assertEqual(grid, (LAT_H, LAT_W))

    def test_globs_match_recordings_only(self):
        (Path(self.tmp.name) / "result.json").write_text("{}")     # a results file next to the recordings
        (Path(self.tmp.name) / "not_a_recording").mkdir()
        self.assertEqual([p.name for p in self.dataset.recording_paths([str(Path(self.tmp.name) / "*")])],
                         ["lake_forward"])
        self.assertEqual(self.dataset.recording_paths([str(Path(self.tmp.name) / "nothing*")]), [])
        self.assertEqual(self.dataset.recording_paths(["~/*no-such-recording*"]), [])
        other = Path(self.tmp.name) / "bigger"                      # a second frame size under the same glob
        make_recording(other, gauge={"0": dict(a=1.0, b=0.0)})
        (other / "session.json").write_text(json.dumps(dict(width=96, height=32, chunk_size=F, prompt="big")))
        with self.assertRaisesRegex(ValueError, "do not share one frame size"):
            self.dataset.scan([str(Path(self.tmp.name) / "*")], "raw")

    def test_the_training_items_load(self):
        """train_adapter.real_items on real files: what every real run starts with."""
        from types import SimpleNamespace
        import train_adapter
        args = SimpleNamespace(data=[str(Path(self.tmp.name) / "*")], depth="raw", depth_tag="", gate_score=None)
        items, grid = train_adapter.real_items(args, torch.device("cpu"), torch.float32)
        self.assertEqual([i["name"] for i in items], ["lake_forward/r0", "lake_forward/r1"])
        self.assertEqual({i["prompt"] for i in items}, {"a lake"})
        ro = items[1]["load"]()
        self.assertEqual(tuple(ro.x0.shape), (2, 16, F, LAT_H, LAT_W))
        self.assertEqual(grid, (LAT_H, LAT_W))
        args.depth = "gauge"                                        # this fixture calibrates rollout 0 only
        self.assertEqual([i["name"] for i in train_adapter.real_items(args, torch.device("cpu"), torch.float32)[0]],
                         ["lake_forward/r0"])

class TestLoad(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "lake_forward"
        self.gauge = {"0": dict(a=2.0, b=0.1), "1": dict(a=3.0, b=0.5)}
        make_recording(self.root, gauge=self.gauge)
        import dataset
        self.dataset = dataset

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, depth, rollout=0):
        rec = self.dataset.Recording(self.root)
        entry = next(e for e in rec.rollouts(depth) if e["rollout"] == rollout)
        return rec, entry, rec.load(entry, torch.device("cpu"), torch.float32, depth)

    def test_shapes_are_the_trainers(self):
        ro = self.load("gauge")[2]
        self.assertIsInstance(ro, Rollout)
        n = 4
        self.assertEqual(tuple(ro.x0.shape), (n, 16, F, LAT_H, LAT_W))
        self.assertEqual(tuple(ro.y.shape), (n, 20, F, LAT_H, LAT_W))
        self.assertEqual(tuple(ro.plucker.shape), (n, 384, F, LAT_H, LAT_W))
        self.assertEqual(tuple(ro.cond.shape), (n, 4, F, LAT_H, LAT_W))
        self.assertEqual(ro.x0.dtype, torch.float32)
        self.assertEqual(ro.name, "lake_forward/r0")
        self.assertIsNone(ro.sink)

    def test_latents_and_y_come_from_the_files(self):
        rec, entry, ro = self.load("gauge")
        self.assertTrue(torch.equal(ro.x0[2], torch.from_numpy(np.load(rec._latents(2))).float()))
        full = torch.from_numpy(np.load(rec.y_file(0))).float()                 # [20, latents, H, W]
        for i in range(4):                                                      # chunk i takes latents 4i..4i+3
            self.assertTrue(torch.equal(ro.y[i], full[:, 4 * i:4 * i + 4]), f"chunk {i}")
        self.assertFalse(torch.equal(ro.y[0], ro.y[1]))                          # not one y for every chunk

    def test_a_y_file_too_short_for_the_chunks_is_refused(self):
        rec, entry, ro = self.load("gauge")
        np.save(rec.y_file(0), np.zeros((20, 12, LAT_H, LAT_W), dtype=np.float16))
        with self.assertRaisesRegex(ValueError, r"need \[20, >= 16"):
            rec.load(entry, torch.device("cpu"), torch.float32, "gauge")

    def test_the_condition_is_the_calibrated_inverse_depth(self):
        _, _, ro = self.load("gauge")
        for i, c in enumerate([0, 1, 2, 3]):
            q = 2.0 * torch.from_numpy(depth_of(self.root, c)) + 0.1
            self.assertTrue(torch.allclose(ro.cond[i], sequence_condition(q)), f"chunk {c}")

    def test_raw_depth_is_used_as_it_is_and_none_is_blank(self):
        _, _, raw = self.load("raw")
        self.assertTrue(torch.allclose(raw.cond[1], sequence_condition(torch.from_numpy(depth_of(self.root, 1)))))
        self.assertGreater(raw.cond.max().item(), 0.0)
        _, _, none = self.load("none")
        self.assertEqual(none.cond.count_nonzero().item(), 0)

    def test_random_depth_needs_no_files_and_is_the_same_every_time(self):
        import dataset
        for c in (0, 1, 2, 3, 5, 6):                               # take every depth file away
            rec_ = dataset.Recording(self.root)
            rec_._depth(c).unlink()
        rec = dataset.Recording(self.root)
        self.assertEqual([(e["rollout"], e["chunks"]) for e in rec.rollouts("raw")], [])   # raw needs them
        self.assertEqual([(e["rollout"], len(e["chunks"])) for e in rec.rollouts("random")],
                         [(0, 4), (1, 2)])                                              # random does not
        entry = next(e for e in rec.rollouts("random") if e["rollout"] == 1)
        a = rec.load(entry, torch.device("cpu"), torch.float32, "random")
        b = rec.load(entry, torch.device("cpu"), torch.float32, "random")
        self.assertTrue(torch.equal(a.cond, b.cond))
        self.assertEqual(tuple(a.cond.shape), (2, 4, F, LAT_H, LAT_W))
        self.assertFalse(torch.equal(a.cond[0], a.cond[1]))
        self.assertTrue((a.cond[:, 0] >= 0).all() and (a.cond[:, 0] <= 0.6).all())       # inverse depth in [0, 0.6]

    def test_each_rollout_gets_its_own_calibration(self):
        _, _, ro = self.load("gauge", rollout=1)
        q = 3.0 * torch.from_numpy(depth_of(self.root, 6)) + 0.5
        self.assertTrue(torch.allclose(ro.cond[1], sequence_condition(q)))

    def test_the_camera_condition_is_what_the_pipeline_builds_for_the_poses(self):
        rec, entry, ro = self.load("gauge")
        ks = rec.ks(torch.device("cpu"))
        expected = plucker(torch.from_numpy(rec.poses[2]), ks, H, W, LAT_H, LAT_W)[0][0]     # [384, F, H, W]
        self.assertTrue(torch.allclose(ro.plucker[2], expected, rtol=1e-4, atol=1e-6))
        self.assertFalse(torch.equal(ro.plucker[0][:, 0], ro.plucker[0][:, 1]))            # the frames differ


class TestSynthetic(unittest.TestCase):

    def test_synthetic_rollouts_have_random_contents_and_the_engines_layout(self):
        import dataset
        ros = dataset.synthetic(n_rollouts=3, n_chunks=6, lat_h=4, lat_w=6, seed=5)
        self.assertEqual(len(ros), 3)
        for i, ro in enumerate(ros):
            self.assertEqual(tuple(ro.x0.shape), (6, 16, 4, 4, 6))
            self.assertEqual(tuple(ro.y.shape), (6, 20, 4, 4, 6))
            self.assertEqual(tuple(ro.plucker.shape), (6, 384, 4, 4, 6))
            self.assertEqual(tuple(ro.cond.shape), (6, 4, 4, 4, 6))
            for j, other in enumerate(ros):
                self.assertEqual(torch.equal(ro.x0, other.x0), i == j)
        self.assertFalse(torch.equal(ros[0].x0, dataset.synthetic(3, 6, 4, 6, seed=6)[0].x0))


if __name__ == "__main__":
    unittest.main()
