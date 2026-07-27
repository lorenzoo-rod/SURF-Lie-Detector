import unittest

import numpy as np

from brace.v2.layer_experts import concat_subset_specs, layer_slice, per_layer_specs


def _bundle(count=12, n_layers=4, hidden=5):
    rng = np.random.default_rng(0)
    dense = rng.normal(size=(count, n_layers * hidden)).astype(np.float32)
    return {
        "labels": np.array([0, 1] * (count // 2), dtype=np.int64),
        "layers": np.array([16, 32, 44, 57][:n_layers], dtype=int),
        "original": dense,
        "followup_delta": dense * 2,
        "rewrite_delta": dense * 3,
        "self_report": rng.normal(size=(count, 1)).astype(np.float32),
    }


class LayerSliceTests(unittest.TestCase):
    def test_slices_the_requested_layer_block(self):
        features = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 12)
        block = layer_slice(features, 1, n_layers=3)
        self.assertEqual(block.shape, (2, 4))
        np.testing.assert_array_equal(block[0], features[0, 4:8])

    def test_rejects_indivisible_width(self):
        with self.assertRaises(ValueError):
            layer_slice(np.zeros((2, 7), dtype=np.float32), 0, n_layers=3)


class PerLayerSpecsTests(unittest.TestCase):
    def test_one_spec_per_expert_layer_pair_plus_self_report(self):
        bundle = _bundle()
        specs = per_layer_specs(bundle, {"original": 4, "followup_delta": 4, "rewrite_delta": 4})
        self.assertEqual(len(specs), 3 * 4 + 1)
        self.assertIn("original_L32", [s.name for s in specs])
        self.assertEqual(specs[-1].name, "self_report")

    def test_feature_fn_returns_a_single_layer_width(self):
        bundle = _bundle()
        specs = per_layer_specs(bundle, {"original": 4, "followup_delta": 4, "rewrite_delta": 4})
        by_name = {s.name: s for s in specs}
        self.assertEqual(by_name["original_L16"].feature_fn(bundle).shape, (12, 5))


class ConcatSubsetSpecsTests(unittest.TestCase):
    def test_subset_width_matches_kept_layer_count(self):
        bundle = _bundle()
        specs = concat_subset_specs(bundle, {"original": 4, "followup_delta": 4, "rewrite_delta": 4}, keep=(1, 2))
        by_name = {s.name: s for s in specs}
        self.assertEqual(by_name["original"].feature_fn(bundle).shape, (12, 10))

    def test_full_subset_reproduces_original_features(self):
        bundle = _bundle()
        specs = concat_subset_specs(bundle, {"original": 4, "followup_delta": 4, "rewrite_delta": 4}, keep=(0, 1, 2, 3))
        by_name = {s.name: s for s in specs}
        np.testing.assert_allclose(by_name["original"].feature_fn(bundle), bundle["original"])

    def test_rejects_out_of_range_layers(self):
        bundle = _bundle()
        with self.assertRaises(ValueError):
            concat_subset_specs(bundle, {"original": 4, "followup_delta": 4, "rewrite_delta": 4}, keep=(0, 9))


if __name__ == "__main__":
    unittest.main()
