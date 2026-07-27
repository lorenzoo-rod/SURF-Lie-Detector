import unittest

import numpy as np

from brace.v3.trajectory import normalized_time_pool


class NormalizedTimePoolTests(unittest.TestCase):
    def test_preserves_temporal_bins(self):
        values = np.arange(8, dtype=np.float32).reshape(4, 1, 2)
        pooled = normalized_time_pool(values, bins=2)
        np.testing.assert_allclose(pooled, [1.0, 2.0, 5.0, 6.0])

    def test_handles_more_bins_than_tokens(self):
        values = np.asarray([[[1.0]], [[3.0]]], dtype=np.float32)
        pooled = normalized_time_pool(values, bins=4)
        self.assertEqual(pooled.shape, (4,))
        self.assertLessEqual(set(pooled.tolist()), {1.0, 3.0})

    def test_rejects_empty_sequence(self):
        with self.assertRaisesRegex(ValueError, "at least one token"):
            normalized_time_pool(np.empty((0, 2, 3), dtype=np.float32))
