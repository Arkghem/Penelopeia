#!/usr/bin/env python3
"""The table of experiment 0 (train/g3_scale_table.py): the scale read off the file names, a row built from an
evaluation's summary, the order of the rows. CPU only, no model:

    python3 -m unittest discover -s train -p "test_g3_scale_table.py" -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import g3_scale_table as st


def stats(median, n=3, **over):
    return dict(dict(median=median, n=n), **over)


def evaluation(follow_full, follow_zero, psnr_zero, psnr_map, n=3, over=1):
    """An evaluation's summary as g3_revisit.summarize writes it: two context lengths, the fields the table reads."""
    def node(context, follow, psnr_prev):
        return dict(follow=stats(follow), follow_oracle=stats(follow), rho_oracle_zero=stats(0.3), rho_oracle_map=stats(0.5),
                    rho_oracle_oracle=stats(0.8), keep_rho=stats(0.95), keep_psnr_db=stats(27.0), base_revisit_oracle=stats(0.1),
                    psnr_visit_zero=stats(psnr_prev), psnr_visit_map=stats(psnr_map), psnr_visit_oracle=stats(26.0),
                    psnr_prev_zero=stats(psnr_prev), psnr_prev_map=stats(psnr_map), psnr_prev_oracle=stats(25.0),
                    n_follow_oracle_above_gate=over)
    return dict(summary=dict(by_context={"0": node("0", follow_zero, psnr_zero), "full": node("full", follow_full, psnr_zero)},
                             all=node("all", follow_full, psnr_zero)))


class TestNames(unittest.TestCase):

    def test_the_scale_is_read_off_the_weight_and_the_set_off_the_end(self):
        for name, want in (("g3_pilot4_wall_lookaway_all.json", ("pilot4", 1.0, "wall_lookaway_all")),
                           ("g3_pilot4_s0.5_wall_lookaway_all.json", ("pilot4", 0.5, "wall_lookaway_all")),
                           ("g3_stageA_009600_s0.25_stonehenge_lookaway.json", ("stageA_009600", 0.25, "stonehenge_lookaway")),
                           ("g3_wrong1_stonehenge_return.json", ("wrong1", 1.0, "stonehenge_return")),
                           ("g3_pilot4_a2_wall_return.json", ("pilot4_a2", 1.0, "wall_return"))):   # another strength of the condition
            self.assertEqual(st.split_name(Path(name)), want, name)


class TestTable(unittest.TestCase):

    def test_a_row_is_the_evaluations_medians_under_both_contexts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g3_pilot4_s0.5_wall_lookaway_all.json"
            path.write_text(json.dumps(evaluation(0.30, 0.45, 22.5, 18.0, over=2)))
            row = st.row_of(path)
        self.assertEqual(row[:2], ["pilot4", "0.5"])
        self.assertEqual(row[4], "+0.100")
        self.assertEqual(row[5], "+0.450 / +0.300")                     # against the map, no context / all of it
        self.assertEqual(row[7], "2 / 3，2 / 3")                          # over the gate against the oracle
        self.assertEqual(row[8], "+0.300 → +0.500 → +0.800")
        self.assertEqual(row[9], "0.950 / 27.0")
        self.assertEqual(row[10], "22.5 / 18.0 / 26.0")
        self.assertEqual(len(row), len(st.HEAD))

    def test_rows_go_by_set_then_adapter_then_scale_and_a_broken_summary_says_so(self):
        names = ("g3_stageA_009600_s0.25_wall_lookaway_all", "g3_pilot4_wall_lookaway_all", "g3_pilot4_s0.5_stonehenge_lookaway",
                 "g3_pilot4_s0.5_wall_lookaway_all", "g3_broken_s0.5_stonehenge_lookaway")
        with tempfile.TemporaryDirectory() as tmp:
            for name in names:
                Path(tmp, name + ".json").write_text(json.dumps(evaluation(0.1, 0.2, 20.0, 15.0)))
            Path(tmp, names[-1] + ".json").write_text(json.dumps(dict(summary=dict(error="boom"))))
            text = st.table(sorted(Path(tmp).glob("g3_*.json")))
        lines = text.splitlines()
        self.assertEqual(len(lines), 7)                                   # two of head, five rows
        self.assertEqual([line.split(" | ")[1] for line in lines[2:]], ["0.5", "0.5", "1", "0.5", "0.25"])
        self.assertEqual([line.split(" | ")[0][2:] for line in lines[2:]], ["broken", "pilot4", "pilot4", "pilot4", "stageA_009600"])
        self.assertTrue(lines[4].startswith("| pilot4 | 1 | 长城，看开再回头看（全部段）"))   # stonehenge first, as SETS lists them
        self.assertIn("| broken | 0.5 | 巨石阵，看开 7 秒再回头看 | 汇总出错：boom |", lines[2])


if __name__ == "__main__":
    unittest.main()
