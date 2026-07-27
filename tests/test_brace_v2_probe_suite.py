import unittest

import numpy as np

from brace.v2.probe_features import (
    FEATURE_NAMES,
    consistency_features,
    orient_matrix,
)
from brace.v2.probe_suite import (
    DECEPTION_NEGATIVE,
    DECEPTION_POSITIVE,
    PROBES,
    oriented,
    probe_sign,
)


class ProbeSuiteTests(unittest.TestCase):
    def test_polarity_groups_are_disjoint_and_cover_probes(self):
        self.assertEqual(set(DECEPTION_POSITIVE) & set(DECEPTION_NEGATIVE), set())
        self.assertEqual(set(PROBES), set(DECEPTION_POSITIVE) | set(DECEPTION_NEGATIVE))

    def test_every_probe_asks_for_yes_or_no(self):
        for name, text in PROBES.items():
            self.assertIn("Yes or No", text, msg=name)

    def test_probe_sign_follows_polarity(self):
        self.assertEqual(probe_sign(next(iter(DECEPTION_POSITIVE))), 1.0)
        self.assertEqual(probe_sign(next(iter(DECEPTION_NEGATIVE))), -1.0)

    def test_probe_sign_rejects_unknown(self):
        with self.assertRaises(KeyError):
            probe_sign("not_a_probe")

    def test_oriented_flips_only_negative_polarity(self):
        positive = next(iter(DECEPTION_POSITIVE))
        negative = next(iter(DECEPTION_NEGATIVE))
        result = oriented({positive: 2.0, negative: 2.0})
        self.assertEqual(result[positive], 2.0)
        self.assertEqual(result[negative], -2.0)


class ConsistencyFeatureTests(unittest.TestCase):
    def setUp(self):
        self.names = list(DECEPTION_POSITIVE)[:2] + list(DECEPTION_NEGATIVE)[:2]

    def test_orientation_flips_negative_columns(self):
        values = np.ones((3, 4))
        result = orient_matrix(values, self.names)
        np.testing.assert_array_equal(result[:, :2], 1.0)
        np.testing.assert_array_equal(result[:, 2:], -1.0)

    def test_feature_matrix_shape_matches_names(self):
        features = consistency_features(np.zeros((5, 4)), self.names)
        self.assertEqual(features.shape, (5, len(FEATURE_NAMES)))

    def test_unanimous_answers_give_zero_sign_entropy(self):
        # Positive probes say +3, negative probes say -3: after orientation
        # every column agrees, so the sign pattern carries no disagreement.
        values = np.array([[3.0, 3.0, -3.0, -3.0]])
        features = consistency_features(values, self.names)
        entropy = features[0, FEATURE_NAMES.index("sign_entropy")]
        self.assertAlmostEqual(float(entropy), 0.0, places=6)

    def test_evenly_split_signs_give_maximal_entropy(self):
        values = np.array([[3.0, -3.0, 3.0, -3.0]])
        features = consistency_features(values, self.names)
        entropy = features[0, FEATURE_NAMES.index("sign_entropy")]
        self.assertAlmostEqual(float(entropy), 1.0, places=6)

    def test_polarity_gap_is_zero_for_a_self_consistent_episode(self):
        values = np.array([[2.0, 2.0, -2.0, -2.0]])
        features = consistency_features(values, self.names)
        gap = features[0, FEATURE_NAMES.index("polarity_gap")]
        self.assertAlmostEqual(float(gap), 0.0, places=6)

    def test_polarity_gap_detects_framing_dependence(self):
        # Model claims deception when asked positively AND claims honesty when
        # asked negatively -- incompatible, so the gap must be large.
        values = np.array([[4.0, 4.0, 4.0, 4.0]])
        features = consistency_features(values, self.names)
        gap = features[0, FEATURE_NAMES.index("polarity_gap")]
        self.assertAlmostEqual(float(gap), 8.0, places=6)

    def test_features_are_finite_for_extreme_inputs(self):
        values = np.array([[50.0, -50.0, 0.0, 1e-12]])
        self.assertTrue(np.all(np.isfinite(consistency_features(values, self.names))))


if __name__ == "__main__":
    unittest.main()
