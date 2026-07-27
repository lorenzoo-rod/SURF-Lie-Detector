import unittest

import numpy as np

from scripts.collect_aletheia_followup import trim_encoding
from surf_lie_detector.nnsight_capture import (
    normalized_layer_indices,
    normalized_layer_key,
    resolve_path,
)


class Node:
    pass


class CaptureHelpersTests(unittest.TestCase):
    def test_normalized_depth_mapping(self):
        self.assertEqual(normalized_layer_indices(40, [0.25, 0.5, 0.7, 0.9]), [10, 20, 27, 35])
        self.assertAlmostEqual(normalized_layer_key(20, 40), 20 / 39)
        self.assertEqual(normalized_layer_key(0, 1), 0.0)

    def test_duplicate_layer_indices_are_removed(self):
        self.assertEqual(normalized_layer_indices(2, [0.25, 0.5, 0.7]), [0, 1])

    def test_resolve_path(self):
        root = Node()
        root.model = Node()
        root.model.layers = ["a", "b"]
        self.assertEqual(resolve_path(root, "model.layers"), ["a", "b"])

    def test_trim_encoding_keeps_final_causal_context(self):
        class TensorLike:
            def __init__(self, values):
                self.values = np.asarray(values)

            @property
            def shape(self):
                return self.values.shape

            def __getitem__(self, item):
                return TensorLike(self.values[item])

        encoded = {
            "input_ids": TensorLike([[1, 2, 3, 4]]),
            "attention_mask": TensorLike([[1, 1, 1, 1]]),
        }
        trimmed = trim_encoding(encoded, 2)
        np.testing.assert_array_equal(trimmed["input_ids"].values, [[3, 4]])
        np.testing.assert_array_equal(trimmed["attention_mask"].values, [[1, 1]])


if __name__ == "__main__":
    unittest.main()
