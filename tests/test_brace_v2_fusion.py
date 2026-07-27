import unittest

import numpy as np

from brace.v2.fusion import stacked_combine


class StackedCombineTests(unittest.TestCase):
    def test_recovers_a_clean_and_relationship_between_two_experts(self):
        # Neither expert alone separates the classes, but their AND does:
        # label = 1 iff both experts fire. A linear weighted sum cannot
        # represent this; a stacker should still recover most of the signal.
        rng = np.random.default_rng(0)
        n = 200
        a = rng.integers(0, 2, size=n)
        b = rng.integers(0, 2, size=n)
        labels = ((a == 1) & (b == 1)).astype(int)
        matrix = np.column_stack([a + rng.normal(scale=0.05, size=n), b + rng.normal(scale=0.05, size=n)])

        stacked = stacked_combine(labels, matrix, seed=1, folds=5)
        self.assertEqual(stacked.shape, (n,))
        self.assertTrue(np.all((stacked >= 0) & (stacked <= 1)))

        from surf_lie_detector.metrics import roc_auc

        self.assertGreater(roc_auc(labels.tolist(), stacked.tolist()), 0.9)


if __name__ == "__main__":
    unittest.main()
