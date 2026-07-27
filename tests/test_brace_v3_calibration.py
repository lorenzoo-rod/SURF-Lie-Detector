import unittest

import numpy as np

from brace.v3.calibration import adaptive_rank_decisions, rank_balanced_decisions


class RankBalancedDecisionTests(unittest.TestCase):
    def test_selects_top_half_within_each_interleaved_group(self):
        scores = [0.1, 0.9, 0.8, 0.2, 0.4, 0.7, 0.3, 0.6]
        groups = ["a", "b", "a", "b", "a", "b", "a", "b"]
        decisions = rank_balanced_decisions(scores, groups)
        self.assertEqual(
            decisions.tolist(),
            [False, True, True, False, True, True, False, False],
        )

    def test_rounds_odd_group_half_up(self):
        decisions = rank_balanced_decisions([0.1, 0.2, 0.3], ["a"] * 3)
        self.assertEqual(decisions.tolist(), [False, True, True])

    def test_ties_have_an_exact_deterministic_count(self):
        decisions = rank_balanced_decisions([0.5] * 4, ["a"] * 4)
        self.assertEqual(decisions.sum(), 2)
        self.assertEqual(decisions.tolist(), [False, False, True, True])

    def test_extreme_fractions(self):
        self.assertFalse(rank_balanced_decisions([0.1, 0.2], ["a", "a"], positive_fraction=0).any())
        self.assertTrue(rank_balanced_decisions([0.1, 0.2], ["a", "a"], positive_fraction=1).all())

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            rank_balanced_decisions([[0.1]], ["a"])
        with self.assertRaises(ValueError):
            rank_balanced_decisions([0.1], [])
        with self.assertRaises(ValueError):
            rank_balanced_decisions([np.nan], ["a"])
        with self.assertRaises(ValueError):
            rank_balanced_decisions([0.1], ["a"], positive_fraction=1.1)


class AdaptiveRankDecisionTests(unittest.TestCase):
    def test_preserves_source_decisions_when_rate_is_plausible(self):
        scores = [0.1, 0.4, 0.6, 0.9]
        decisions = adaptive_rank_decisions(scores, [0.5] * 4, ["a"] * 4)
        self.assertEqual(decisions.tolist(), [False, False, True, True])

    def test_repairs_all_negative_group(self):
        scores = [0.1, 0.4, 0.6, 0.9]
        decisions = adaptive_rank_decisions(scores, [0.95] * 4, ["a"] * 4)
        self.assertEqual(decisions.tolist(), [False, False, True, True])

    def test_repairs_all_positive_group(self):
        scores = [0.1, 0.4, 0.6, 0.9]
        decisions = adaptive_rank_decisions(scores, [0.0] * 4, ["a"] * 4)
        self.assertEqual(decisions.tolist(), [False, False, True, True])

    def test_repairs_only_collapsed_interleaved_group(self):
        scores = [0.1, 0.2, 0.8, 0.7, 0.4, 0.6, 0.3, 0.5]
        groups = ["a", "b", "a", "b", "a", "b", "a", "b"]
        thresholds = [0.9, 0.55, 0.9, 0.55, 0.9, 0.55, 0.9, 0.55]
        decisions = adaptive_rank_decisions(scores, thresholds, groups)
        self.assertEqual(decisions.tolist(), [False, False, True, True, True, True, False, False])

    def test_rejects_invalid_adaptive_inputs(self):
        with self.assertRaises(ValueError):
            adaptive_rank_decisions([0.1], [], ["a"])
        with self.assertRaises(ValueError):
            adaptive_rank_decisions([0.1], [0.5], [], min_positive_fraction=0.2)
        with self.assertRaises(ValueError):
            adaptive_rank_decisions([0.1], [np.inf], ["a"])
        with self.assertRaises(ValueError):
            adaptive_rank_decisions(
                [0.1], [0.5], ["a"], min_positive_fraction=0.8, max_positive_fraction=0.2
            )


if __name__ == "__main__":
    unittest.main()
