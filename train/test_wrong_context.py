#!/usr/bin/env python3
"""The samples whose context contradicts their condition (train_adapter.py --wrong-context), on the CPU:
which chunks have such a context, what draw makes of them, that probability 0 draws what it did before, the
two held-out losses under a wrong context against the loss written out, and the whole loop on the tiny model.

    python3 -m unittest discover -s train -v
"""
from __future__ import annotations

import contextlib
import csv
import io
import random
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch

import train_adapter
from test_trainer import make_rollout, make_trainer
from trainer import Trainer

warnings.filterwarnings("ignore", message="CUDA is not available")

FULL = 3                                   # the tiny model's whole rolling context, in chunks
RECORDING = 22                             # chunks in a rollout of the dataset (361 frames)


def args(**over):
    """The flags draw reads, as argparse gives them."""
    return SimpleNamespace(**{**dict(context_drop=0.9, zero_region=0.3, wrong_context=0.0, wrong_distance=12, seed=0), **over})


def draw_before(trainer, rollout, a, rng):
    """draw as it was before the wrong-context samples: the same random numbers in the same order."""
    context = trainer.full_context
    if rng.random() < a.context_drop:
        context = rng.randrange(trainer.full_context)
    c = rng.randrange(1, rollout.n_chunks)
    cond = train_adapter.zero_region(rollout.cond[c], rng) if rng.random() < a.zero_region else None
    return dict(c=c, context=context, sigma_idx=rng.randrange(len(trainer.t)), cond=cond)


def same_sample(a, b):
    return (a["c"], a["context"], a["sigma_idx"], a["cond"] is None, "chunks" in a) == \
        (b["c"], b["context"], b["sigma_idx"], b["cond"] is None, "chunks" in b) and \
        (a["cond"] is None or torch.equal(a["cond"], b["cond"])) and a.get("chunks") == b.get("chunks")


class TestBlocks(unittest.TestCase):

    def test_a_recording_of_22_chunks_leaves_9_chunks_a_block_at_12_and_all_but_four_at_8(self):
        twelve = {c for c in range(1, RECORDING) if train_adapter.wrong_blocks(RECORDING, c, FULL, 12)}
        self.assertEqual(twelve, {5, 6, 7} | set(range(16, RECORDING)))
        eight = {c for c in range(1, RECORDING) if train_adapter.wrong_blocks(RECORDING, c, FULL, 8)}
        self.assertEqual(eight, set(range(5, RECORDING)))

    def test_a_block_is_whole_past_the_sink_and_far_from_the_chunk(self):
        for n in (12, RECORDING, 40):
            for distance in (3, 8, 12):
                for c in range(0, n):
                    for k in train_adapter.wrong_blocks(n, c, FULL, distance):
                        self.assertGreaterEqual(k, 2)                       # not chunks 0 and 1
                        self.assertLessEqual(k + FULL, n)                    # whole
                        self.assertGreaterEqual(c - FULL, 2)                 # the chunk has room after it
                        self.assertTrue(c - (k + FULL - 1) >= distance or k - c >= distance, (n, c, k))
        self.assertEqual(train_adapter.wrong_blocks(12, 4, FULL, 3), [])    # the chunk itself too near the sink
        self.assertEqual(train_adapter.wrong_blocks(12, 9, FULL, 12), [])   # nothing that far in a short rollout


class TestDraw(unittest.TestCase):

    def setUp(self):
        self.tr = make_trainer()

    def test_at_probability_zero_the_samples_are_what_they_were(self):
        """No number is drawn for the wrong context at probability 0, so the stream of samples does not move."""
        ro = make_rollout(n=RECORDING)
        a = args(wrong_context=0.0)
        for seed in range(6):
            mine, before = random.Random(seed), random.Random(seed)
            for _ in range(300):
                self.assertTrue(same_sample(train_adapter.draw(self.tr, ro, a, mine), draw_before(self.tr, ro, a, before)))
            self.assertEqual(mine.getstate(), before.getstate())

    def test_a_wrong_sample_is_the_whole_context_of_far_chunks_and_the_condition_is_untouched(self):
        ro = make_rollout(n=RECORDING)
        a = args(wrong_context=1.0, wrong_distance=8, zero_region=0.0)
        eligible = 0
        for seed in range(8):
            rng = random.Random(seed)
            for _ in range(150):
                s = train_adapter.draw(self.tr, ro, a, rng)
                blocks = train_adapter.wrong_blocks(RECORDING, s["c"], FULL, 8)
                self.assertIsNone(s["cond"])                             # the chunk's own labels, as the condition
                if blocks:
                    eligible += 1
                    self.assertEqual(s["context"], FULL)
                    self.assertIn(s["chunks"][0], blocks)
                    self.assertEqual(s["chunks"], list(range(s["chunks"][0], s["chunks"][0] + FULL)))
                else:
                    self.assertNotIn("chunks", s)
        self.assertGreater(eligible, 8 * 150 * 0.5)                      # chunks 5 to 21 of 1 to 21: 17 of 21

    def test_the_probability_is_the_probability_among_the_chunks_that_have_one(self):
        ro = make_rollout(n=RECORDING)
        a = args(wrong_context=0.5, wrong_distance=12, zero_region=0.0)
        wrong = eligible = 0
        rng = random.Random(1)
        for _ in range(3000):
            s = train_adapter.draw(self.tr, ro, a, rng)
            if train_adapter.wrong_blocks(RECORDING, s["c"], FULL, 12):
                eligible += 1
                wrong += "chunks" in s
        self.assertTrue(0.42 < wrong / eligible < 0.58, wrong / eligible)


class TestEvaluate(unittest.TestCase):
    """The two wrong-context losses of the held-out evaluation against the loss written out sample by sample."""

    def setUp(self):
        setup = train_adapter.tiny_setup()
        items = train_adapter.tiny_items(args())
        for item in items:                        # the prompts' contexts, as main gives them on the tiny model
            item["text"] = torch.randn(setup["model"].text_len, setup["model"].text_dim,
                                       generator=torch.Generator().manual_seed(11))
        self.tr = Trainer(setup["model"], items[0]["text"], setup["sched"], setup["lat_h"], setup["lat_w"])
        self.held = items[::6]
        self.n, self.seed, self.distance = 6, 3, 3

    def test_the_wrong_losses_are_the_loss_under_the_middle_block_with_the_same_noise(self):
        got = train_adapter.evaluate(self.tr, train_adapter.Sampler(self.held, 2, 4, self.seed), self.n, self.seed,
                                     self.distance)
        own, blind, wrong_own, wrong_blind = got
        self.assertEqual((len(own), len(blind)), (self.n, self.n))
        sampler, g, prompt = train_adapter.Sampler(self.held, 2, 4, self.seed), torch.Generator().manual_seed(self.seed), None
        want_own, want_blind, want_wrong_own, want_wrong_blind = [], [], [], []
        with torch.no_grad():
            for i in range(self.n):
                item, rollout = sampler.next()
                if item["prompt"] != prompt:
                    self.tr.set_text(item["text"])
                    prompt = item["prompt"]
                c = 1 + (i * 5) % (rollout.n_chunks - 1)
                eps = torch.randn(rollout.x0[c].shape, dtype=torch.float32, generator=g)
                want_own.append(self.tr.loss(rollout, c, 0, i % 4, eps=eps).item())
                want_blind.append(self.tr.loss(rollout, c, 0, i % 4, eps=eps, cond=torch.zeros_like(rollout.cond[c])).item())
                blocks = train_adapter.wrong_blocks(rollout.n_chunks, c, FULL, self.distance)
                if blocks:
                    chunks = list(range(blocks[len(blocks) // 2], blocks[len(blocks) // 2] + FULL))
                    want_wrong_own.append(self.tr.loss(rollout, c, FULL, i % 4, eps=eps, chunks=chunks).item())
                    want_wrong_blind.append(self.tr.loss(rollout, c, FULL, i % 4, eps=eps,
                                                         cond=torch.zeros_like(rollout.cond[c]), chunks=chunks).item())
        self.assertEqual(own, want_own)                                   # bit for bit: the same cache fills, the same noise
        self.assertEqual(blind, want_blind)
        self.assertEqual(wrong_own, want_wrong_own)
        self.assertEqual(wrong_blind, want_wrong_blind)
        self.assertGreaterEqual(len(wrong_own), 2)                        # c = 1, 6, 11, 5, 10, 4: four have a block at 3

    def test_without_a_distance_the_wrong_losses_are_not_read(self):
        got = train_adapter.evaluate(self.tr, train_adapter.Sampler(self.held, 2, 4, self.seed), self.n, self.seed)
        self.assertEqual((len(got[0]), got[2], got[3]), (self.n, [], []))
        empty = train_adapter.evaluate(self.tr, train_adapter.Sampler([], 2, 4, self.seed), self.n, self.seed, 3)
        self.assertEqual(empty, ([], [], [], []))


class TestLoop(unittest.TestCase):
    """The whole of train_adapter.main on the tiny model with every eligible sample wrong-context."""

    def test_the_samples_table_and_the_log_say_which_samples_were_wrong_and_what_the_losses_are(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            with contextlib.redirect_stdout(io.StringIO()):
                code = train_adapter.main(["--tiny", "--out", str(out), "--steps", "8", "--log-every", "4",
                                           "--eval-every", "4", "--eval-samples", "6", "--save-every", "0",
                                           "--wrong-context", "1", "--wrong-distance", "3"])
            self.assertEqual(code, 0)

            def rows(name):
                return list(csv.DictReader((out / name).read_text().splitlines()))

            samples = rows("samples_rank0.csv")
            self.assertEqual(len(samples), 8)
            self.assertEqual(list(samples[0])[-1], "wrong_context")
            for r in samples:                    # at probability 1: wrong exactly where the chunk has a block, and then the whole context
                has = bool(train_adapter.wrong_blocks(12, int(r["chunk"]), FULL, 3))
                self.assertEqual(r["wrong_context"] == "1", has)
                if has:
                    self.assertEqual(r["context"], str(FULL))
            self.assertTrue(any(r["wrong_context"] == "1" for r in samples))
            log = rows("train_log_rank0.csv")
            self.assertEqual([r["step"] for r in log], ["4", "8"])
            for r in log:
                self.assertTrue(r["eval_loss"] and r["eval_loss_no_information"])
                self.assertTrue(r["eval_loss_wrong_context"] and r["eval_loss_wrong_context_no_information"])
            self.assertTrue(all(float(r["eval_loss_wrong_context"]) > 0 for r in log))


if __name__ == "__main__":
    unittest.main()
