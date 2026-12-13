import json
import unittest
from pathlib import Path

import numpy as np

from scripts.fps64 import example_features, gather_in_image_order, select_positions


class FPS64Tests(unittest.TestCase):
    def test_matches_research_selector(self):
        reference = json.loads(Path(__file__).with_name("fps64-reference.json").read_text())
        features = example_features()
        picks = select_positions(features, 64, reference["start"])
        self.assertEqual(len(set(picks)), 64)
        self.assertEqual(picks[0], reference["start"])
        values = np.arange(576 * 2, dtype=np.float16).reshape(576, 2)
        positions, kept = gather_in_image_order(values, picks)
        np.testing.assert_array_equal(positions, reference["sorted_positions"])
        np.testing.assert_array_equal(kept, values[reference["sorted_positions"]])
        self.assertEqual(kept.dtype, values.dtype)

    def test_each_pick_is_farthest_from_nearest_selected(self):
        points = np.array([[0], [1], [4], [10]], dtype=np.float16)
        np.testing.assert_array_equal(select_positions(points, 3, 0), [0, 3, 2])

    def test_degenerate_pool(self):
        with self.assertRaises(ValueError):
            select_positions(np.ones((4, 2)), 2, 0)
