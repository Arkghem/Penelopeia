#!/usr/bin/env python3
"""The scripted routes of the recording script (bridge/record_chunks.py: route_keys), as the recorder
polls them. Python only, no engine:

    python3 -m unittest discover -s mock -p "test_record_routes.py" -v
"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location("record_chunks", Path(__file__).resolve().parents[1] / "bridge" / "record_chunks.py")
record_chunks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(record_chunks)


class TestRoutes(unittest.TestCase):

    def test_walkback_is_the_lookback_route_and_then_w(self):
        """G3's revisit protocol (2026-12-12): the way there, the turn, and the way back."""
        for t, keys in [(0.0, {"KeyW"}), (7.9, {"KeyW"}), (8.0, {"ArrowRight"}), (11.9, {"ArrowRight"}),
                        (12.0, {"KeyW"}), (21.9, {"KeyW"})]:
            self.assertEqual(record_chunks.route_keys("walkback", t), keys, t)
        self.assertEqual(record_chunks.route_keys("lookback", 12.0), set())            # it stands and looks back
        self.assertEqual(record_chunks.route_keys("walkback", 5.0), record_chunks.route_keys("lookback", 5.0))

    def test_return_walks_back_facing_the_other_way(self):
        """No turn: the camera retreats along its own path, so it passes what it has already seen."""
        for time, keys in [(0.0, {"KeyW"}), (7.9, {"KeyW"}), (8.0, {"KeyS"}), (21.9, {"KeyS"})]:
            self.assertEqual(record_chunks.route_keys("return", time), keys, time)

    def test_lookaway_turns_away_waits_and_turns_back(self):
        """A revisit the model has had time to forget: the view is out of its window for 7 s."""
        for time, keys in [(0.0, {"KeyW"}), (7.9, {"KeyW"}), (8.0, {"ArrowRight"}), (9.9, {"ArrowRight"}),
                           (10.0, set()), (12.9, set()), (13.0, {"ArrowLeft"}), (14.9, {"ArrowLeft"}),
                           (15.0, set()), (21.9, set())]:
            self.assertEqual(record_chunks.route_keys("lookaway", time), keys, time)

    def test_every_route_is_in_the_list_and_the_none_holds_nothing(self):
        for route in record_chunks.ROUTES:
            record_chunks.route_keys(route, 3.0)
        self.assertEqual(record_chunks.route_keys("none", 3.0), set())
        self.assertEqual(record_chunks.route_keys("detour", 3.0), set())


if __name__ == "__main__":
    unittest.main()
