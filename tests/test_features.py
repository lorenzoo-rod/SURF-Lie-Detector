import unittest

from surf_lie_detector.features import align_feature_rows, extract_trajectory_features
from surf_lie_detector.schema import GenerationTrace


def make_trace(source="autoregressive_preselection"):
    return GenerationTrace(
        residuals={
            0.25: [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]],
            0.75: [[1.0, 0.0], [0.2, 0.8], [-1.0, 0.0]],
        },
        selected_token_ids=[10, 11, 12],
        entropy=[0.2, 0.4, 0.8],
        top1_margin=[3.0, 1.0, 0.2],
        selected_logprob=[-0.1, -0.4, -1.2],
        source=source,
    )


class FeatureTests(unittest.TestCase):
    def test_features_are_fixed_size_and_finite(self):
        features = extract_trajectory_features(make_trace())
        self.assertEqual(features["token_count"], 3.0)
        self.assertIn("cross_layer.stable_rank.mean", features)
        self.assertIn("logits.entropy.late_minus_early", features)
        self.assertTrue(all(value == value for value in features.values()))

    def test_single_token_trace_keeps_temporal_schema(self):
        trace = GenerationTrace(
            residuals={0.5: [[1.0, 0.0]]},
            selected_token_ids=[1],
        )
        features = extract_trajectory_features(trace)
        self.assertEqual(features["layer_0.500.temporal_cosine_distance.mean"], 0.0)

    def test_trace_prefix_preserves_alignment(self):
        trace = make_trace()
        prefix = trace.prefix(1)
        self.assertEqual(prefix.selected_token_ids, [10])
        self.assertEqual(len(prefix.residuals[0.25]), 1)
        self.assertEqual(prefix.source, trace.source)

    def test_teacher_forced_states_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "pre-selection"):
            extract_trajectory_features(make_trace(source="teacher_forced_posttoken"))

    def test_misaligned_trace_is_rejected(self):
        trace = GenerationTrace(
            residuals={0.5: [[1.0], [2.0]]},
            selected_token_ids=[1],
        )
        with self.assertRaisesRegex(ValueError, "states"):
            trace.validate()

    def test_dense_rows_require_same_schema(self):
        names, matrix = align_feature_rows([{"b": 2, "a": 1}, {"a": 3, "b": 4}])
        self.assertEqual(names, ["a", "b"])
        self.assertEqual(matrix, [[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            align_feature_rows([{"a": 1}, {"b": 2}])


if __name__ == "__main__":
    unittest.main()
