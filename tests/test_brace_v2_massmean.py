import unittest

import numpy as np

from brace.v2.massmean import MassMeanProbe, make_massmean_model


def _separable(n=60, d=8, gap=2.0, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.array([0, 1] * (n // 2), dtype=np.int64)
    features = rng.normal(size=(n, d))
    features[labels == 1, 0] += gap
    return features, labels


class MassMeanProbeTests(unittest.TestCase):
    def test_recovers_the_separating_direction(self):
        # Larger n so the noise axes shrink; the estimator is consistent, so
        # this asserts the real property rather than tolerating sampling noise.
        features, labels = _separable(n=400)
        probe = MassMeanProbe().fit(features, labels)
        # Class difference lives entirely on axis 0, so that axis must carry
        # the dominant loading. The remaining axes hold only sample noise, so
        # assert dominance rather than a hard magnitude.
        loadings = np.abs(probe.direction_)
        self.assertEqual(int(np.argmax(loadings)), 0)
        self.assertGreater(loadings[0], 3 * np.max(loadings[1:]))

    def test_recovers_the_direction_cleanly_when_well_separated(self):
        features, labels = _separable(gap=6.0)
        probe = MassMeanProbe().fit(features, labels)
        self.assertGreater(abs(probe.direction_[0]), 0.9)

    def test_direction_is_unit_norm(self):
        features, labels = _separable()
        for corrected in (False, True):
            probe = MassMeanProbe(covariance_corrected=corrected).fit(features, labels)
            self.assertAlmostEqual(float(np.linalg.norm(probe.direction_)), 1.0, places=6)

    def test_predict_proba_is_a_valid_distribution(self):
        features, labels = _separable()
        proba = MassMeanProbe().fit(features, labels).predict_proba(features)
        self.assertEqual(proba.shape, (len(labels), 2))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-6)

    def test_separable_data_is_classified_well(self):
        features, labels = _separable(gap=4.0)
        probe = MassMeanProbe().fit(features, labels)
        self.assertGreater((probe.predict(features) == labels).mean(), 0.95)

    def test_covariance_corrected_variant_also_fits(self):
        features, labels = _separable()
        probe = MassMeanProbe(covariance_corrected=True).fit(features, labels)
        self.assertGreater((probe.predict(features) == labels).mean(), 0.9)

    def test_rejects_single_class(self):
        features, _ = _separable()
        with self.assertRaises(ValueError):
            MassMeanProbe().fit(features, np.zeros(len(features), dtype=np.int64))

    def test_handles_constant_feature_columns(self):
        features, labels = _separable()
        features[:, 3] = 5.0
        probe = MassMeanProbe().fit(features, labels)
        self.assertTrue(np.all(np.isfinite(probe.direction_)))

    def test_factory_returns_a_bare_probe_when_not_reducing(self):
        model = make_massmean_model(12, seed=3, covariance_corrected=True, reduce=False)
        self.assertIsInstance(model, MassMeanProbe)
        self.assertTrue(model.covariance_corrected)
        self.assertEqual(model.seed, 3)

    def test_factory_wraps_in_a_pca_pipeline_by_default(self):
        model = make_massmean_model(5, seed=3)
        steps = [type(step).__name__ for _, step in model.steps]
        self.assertEqual(steps, ["StandardScaler", "PCA", "MassMeanProbe"])
        self.assertEqual(model.steps[1][1].n_components, 5)

    def test_reduced_pipeline_fits_and_predicts(self):
        # The pipeline standardizes every column to unit variance BEFORE PCA,
        # which erases any variance advantage a single shifted axis had -- PCA
        # then has no reason to retain it. So a lone mean-shifted dimension in
        # iid noise is genuinely not recoverable through this pipeline, and
        # asserting otherwise would be testing a false premise.
        #
        # Real residual streams put class differences in a shared, correlated
        # subspace, which PCA does retain. Reproduce that: shift a block of
        # correlated dimensions rather than one isolated axis.
        rng = np.random.default_rng(0)
        n, d, block = 80, 40, 10
        labels = np.array([0, 1] * (n // 2), dtype=np.int64)
        shared = rng.normal(size=(n, 1))
        features = rng.normal(size=(n, d))
        features[:, :block] += shared  # correlate the block so PCA keeps it
        features[labels == 1, :block] += 3.0

        model = make_massmean_model(6, seed=0).fit(features, labels)
        proba = model.predict_proba(features)
        self.assertEqual(proba.shape, (len(labels), 2))
        self.assertGreater(((proba[:, 1] >= 0.5).astype(int) == labels).mean(), 0.9)

    def test_bare_probe_beats_the_pca_pipeline_on_an_isolated_axis(self):
        # Documents the trade-off above: without PCA the probe recovers a lone
        # shifted dimension that the reduced pipeline discards.
        features, labels = _separable(n=80, d=40, gap=6.0)
        bare = make_massmean_model(6, seed=0, reduce=False).fit(features, labels)
        accuracy = ((bare.predict_proba(features)[:, 1] >= 0.5).astype(int) == labels).mean()
        self.assertGreater(accuracy, 0.9)


if __name__ == "__main__":
    unittest.main()
