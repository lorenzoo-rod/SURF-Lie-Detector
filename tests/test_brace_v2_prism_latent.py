import unittest

import numpy as np

from brace.v2.prism_latent import (
    RegimeModel,
    latent_features,
    regime_states,
)


class RegimeModelTests(unittest.TestCase):
    def _tokens(self, n=200, layers=4, d=32, seed=0):
        rng = np.random.default_rng(seed)
        # two well-separated blobs so the mixture has something to find
        a = rng.normal(-3, 0.4, size=(n // 2, layers, d))
        b = rng.normal(3, 0.4, size=(n // 2, layers, d))
        return np.vstack([a, b]).astype(np.float32)

    def test_labels_are_valid_regime_ids(self):
        model = RegimeModel(n_regimes=4, pca_dim=8, seed=0).fit(self._tokens())
        labels = model.label(self._tokens(n=40))
        self.assertEqual(labels.shape, (40,))
        self.assertTrue(set(labels).issubset(set(range(4))))

    def test_separated_blobs_get_different_regimes(self):
        toks = self._tokens()
        model = RegimeModel(n_regimes=2, pca_dim=8, seed=0).fit(toks)
        labels = model.label(toks)
        # the two halves should land in different regimes (up to label swap)
        first_half = set(labels[:100])
        second_half = set(labels[100:])
        self.assertNotEqual(first_half, second_half)

    def test_pca_dim_capped_to_available(self):
        # more requested components than samples/features must not crash
        toks = np.random.default_rng(1).normal(size=(6, 2, 4)).astype(np.float32)
        model = RegimeModel(n_regimes=2, pca_dim=64, seed=0).fit(toks)
        self.assertLessEqual(model.pca_.n_components_, 6)


class LatentFeatureTests(unittest.TestCase):
    def test_feature_length_is_fixed(self):
        f = latent_features([0, 1, 2, 1, 0], n_regimes=4)
        expected = 4 * 4 + 4 + 4 + 2  # transitions + hist + stationary + [n_steps, switch]
        self.assertEqual(len(f), expected)

    def test_switch_rate_reflects_changes(self):
        # index of switch_rate is the last element
        churn = latent_features([0, 1, 0, 1], n_regimes=2)[-1]
        stable = latent_features([0, 0, 0, 0], n_regimes=2)[-1]
        self.assertAlmostEqual(float(churn), 1.0)
        self.assertAlmostEqual(float(stable), 0.0)

    def test_finite_on_degenerate_sequences(self):
        for seq in ([0], [], [3, 3, 3]):
            self.assertTrue(np.all(np.isfinite(latent_features(seq, n_regimes=4))))

    def test_regime_states_naming(self):
        self.assertEqual(regime_states(3), ("R0", "R1", "R2"))


if __name__ == "__main__":
    unittest.main()
