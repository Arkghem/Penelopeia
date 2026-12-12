#!/usr/bin/env python3
"""G4's summary (train/g4_summary.py) on two made-up runs: what is steady state, the first chunk apart,
the ratio and the gate. CPU only, no model:

    python3 -m unittest discover -s train -p "test_g4_summary.py" -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import g4_summary as g4

T0 = 1_000_000_000_000


def run(folder: Path, first=50.0, dit=0.40, period=0.98, rollouts=3, per_rollout=22, vram=20000):
    """bridge_chunks.jsonl, timing.tsv and summary.json as the bridge leaves them. The first rollout's
    first chunk takes `first` seconds (the trace), every chunk's DiT `dit`."""
    folder.mkdir(parents=True)
    t, rows = T0, []
    for rollout in range(rollouts):
        for c in range(per_rollout):
            start = t
            end = start + int((first if rollout == 0 and c == 0 else dit) * 1e9)
            t = start + int(period * 1e9)
            rows.append(dict(chunk=c, rollout=rollout, produced=16, s_per_chunk=period, t_gen_start_ns=start,
                             t_dit_end_ns=end, t_last_ready_ns=t, vram_used_mb=vram))
    (folder / "bridge_chunks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "timing.tsv").write_text("chunk\tgen_start\tdit_end\tdecode_end\ts_per_chunk\tframes\n")
    (folder / "summary.json").write_text(json.dumps(dict(build_s=10.2, s_per_chunk_median=period, error=None)))


class TestG4(unittest.TestCase):

    def test_steady_state_leaves_the_first_rollout_out_and_reports_the_first_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, adapter = Path(tmp) / "base", Path(tmp) / "adapter"
            run(base, dit=0.40)
            run(adapter, dit=0.42, vram=20100)
            out = {name: g4.arm(p) for name, p in (("base", base), ("adapter", adapter))}
            self.assertEqual(out["base"]["chunks"], 66)
            self.assertEqual(out["base"]["dit_s"]["n"], 44)                          # two rollouts after the first
            self.assertEqual(out["base"]["first_chunk_s"], 50.0)                     # the trace, apart
            self.assertAlmostEqual(out["base"]["period_s"]["median"], 0.98)
            self.assertEqual(out["base"]["vram_used_mb_max"], 20000)
            cmp = g4.compare(out["base"], out["adapter"])
            self.assertAlmostEqual(cmp["dit_s_ratio"], 1.05)
            self.assertAlmostEqual(cmp["period_s_ratio"], 1.0)
            self.assertTrue(cmp["g4_pass"])                                          # 0.98 s between two chunks
            out["adapter"]["period_s"]["median"] = 1.06
            self.assertFalse(g4.compare(out["base"], out["adapter"])["g4_pass"])      # past 1.05 s
            out["adapter"]["period_s"]["median"] = 0.98
            out["adapter"]["dit_s"]["median"] = 0.50                                  # the DiT alone is not the gate
            self.assertTrue(g4.compare(out["base"], out["adapter"])["g4_pass"])

    def test_a_run_without_chunks_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            with self.assertRaises((ValueError, FileNotFoundError)):           # no file, or no rows in it
                g4.arm(empty)
            self.assertEqual(g4.stats([]), None)

    def test_main_writes_the_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "g4"
            run(root / "base")
            run(root / "adapter", dit=0.41)
            self.assertEqual(g4.main([str(root), "--out", str(root / "summary.json")]), 0)
            saved = json.loads((root / "summary.json").read_text())
            self.assertIn("adapter_over_base", saved)
            self.assertAlmostEqual(saved["adapter_over_base"]["dit_s_ratio"], 1.025)


if __name__ == "__main__":
    unittest.main()
