#!/usr/bin/env python3
"""Data parallel on the CPU: two processes, a gloo group, the whole of train_adapter.main on the tiny
model. They must end with the same adapter, bit for bit, having trained on different rollouts.

torchrun does not get its processes up on the Mac (its rendezvous cannot resolve this machine's name
over IPv6), so the two processes are started by hand with the environment torchrun would set. On Linux
the same group is found by torchrun; the training code only sees torch.distributed.

    python3 -m unittest discover -s train -v
"""
from __future__ import annotations

import contextlib
import csv
import io
import multiprocessing
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import train_adapter
from train_adapter import split

STEPS = 10


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_rank(rank, port, out, weight_path, parent_conn):
    """One process of the group: the gradient average on a number it can check, then a short training run."""
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        rank, world = train_adapter.setup_distributed()
        assert world == 2
        p = torch.nn.Parameter(torch.zeros(1))
        p.grad = torch.tensor([1.0 + 2.0 * rank])              # rank 0 holds 1, rank 1 holds 3
        train_adapter.average_gradients([p])
        assert p.grad.item() == 2.0, p.grad                    # the group's mean, on both
        q = torch.nn.Parameter(torch.zeros(2, 2))              # one without a gradient ends with zeros of its shape
        train_adapter.average_gradients([p, q])
        assert q.grad is not None and torch.equal(q.grad, torch.zeros(2, 2))
        assert train_adapter.mean_over_group(0.0, 0, torch.device("cpu")) is None          # nobody has a sample
        assert train_adapter.mean_over_group(4.0 * (rank + 1), rank + 1, torch.device("cpu")) == 4.0   # (4 + 8) / (1 + 2)
        assert train_adapter.mean_over_group(0.0 if rank else 9.0, rank, torch.device("cpu")) == 9.0   # only rank 1 has one
        with contextlib.redirect_stdout(io.StringIO()):       # the run's own lines are not the test's
            code = train_adapter.main(["--tiny", "--out", str(out), "--steps", str(STEPS), "--log-every", "5",
                                       "--eval-every", "5", "--eval-samples", "2", "--save-every", "0",
                                       "--dump-weight", str(weight_path)])
        parent_conn.send(code)
    except BaseException as e:                                  # the traceback is worth more than the exit code
        import traceback
        traceback.print_exc()
        parent_conn.send(str(e))
    finally:
        parent_conn.close()


class TestSplit(unittest.TestCase):

    def test_ranks_do_not_overlap_and_every_sixth_is_held_out(self):
        items = list(range(12))
        a, held_a = split(items, 6, 0, 2)
        b, held_b = split(items, 6, 1, 2)
        self.assertEqual((a, b, held_a, held_b), ([1, 3, 5, 8, 10], [2, 4, 7, 9, 11], [0], [6]))
        self.assertEqual(sorted(a + b + held_a + held_b), items)
        self.assertEqual(split(items, 1, 0, 1), (items, []))     # --holdout-every 1: nothing held out

    def test_four_processes(self):
        parts = [split(list(range(10)), 6, r, 4) for r in range(4)]
        self.assertEqual(sorted(x for part in parts for x in part[0] + part[1]), list(range(10)))
        self.assertEqual([p[1] for p in parts], [[0], [6], [], []])   # the held-out ones are dealt out too


class TestTwoProcesses(unittest.TestCase):

    def setUp(self):
        if sys.platform == "darwin":                 # gloo picks the first address of this machine's name, IPv6 here
            os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
            os.environ.setdefault("GLOO_SOCKET_FAMILY", "IPv4")

    def test_the_adapter_is_the_same_on_both_and_the_rollouts_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            ctx = multiprocessing.get_context("spawn")
            port = free_port()
            conns, procs = [], []
            for rank in range(2):
                parent, child = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=run_rank, args=(rank, port, out, Path(tmp) / f"weight{rank}.npy", child))
                proc.start()
                child.close()
                conns, procs = conns + [parent], procs + [proc]
            for proc in procs:
                proc.join(240)
                if proc.is_alive():
                    proc.terminate()
                    self.fail("a process did not finish")
            for rank, (proc, conn) in enumerate(zip(procs, conns)):
                self.assertEqual(proc.exitcode, 0, f"rank {rank} exited with {proc.exitcode}")
                self.assertEqual(conn.recv(), 0)

            w0, w1 = (np.load(Path(tmp) / f"weight{n}.npy") for n in range(2))
            self.assertTrue(np.array_equal(w0, w1))                 # one adapter, not two
            self.assertGreater(np.abs(w0).max(), 0.0)               # and it moved

            def rows(name):
                text = (out / name).read_text().splitlines()
                return list(csv.DictReader(text))

            names = [{r["rollout"] for r in rows(f"samples_rank{n}.csv")} for n in range(2)]
            self.assertTrue(names[0] and names[1])
            self.assertEqual(names[0] & names[1], set())            # no rollout is trained on twice
            self.assertEqual([len(rows(f"samples_rank{n}.csv")) for n in range(2)], [STEPS, STEPS])
            logs = [rows(f"train_log_rank{n}.csv") for n in range(2)]
            for key in ("step", "loss", "lr", "eval_loss", "eval_loss_no_information"):     # not samples_per_s: each its own
                self.assertEqual([r[key] for r in logs[0]], [r[key] for r in logs[1]], key)
            self.assertEqual([r["step"] for r in logs[0]], ["5", str(STEPS)])
            self.assertTrue(all(r["eval_loss"] for r in logs[0]))            # the held-out loss is there at every evaluation
            self.assertEqual(len(list(out.glob("adapter_*.npz"))), 1)         # only the final one: rank 0 writes, --save-every 0
            final = np.load(out / "adapter_final.npz")
            self.assertTrue(np.array_equal(final["weight"], w0))


if __name__ == "__main__":
    unittest.main()
