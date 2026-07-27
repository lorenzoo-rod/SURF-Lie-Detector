import math
import unittest

from surf_lie_detector.metrics import (
    binary_metrics,
    calibrate_balanced_accuracy_threshold,
    macro_unit_metrics,
    roc_auc,
)


class MetricsTests(unittest.TestCase):
    def test_balanced_accuracy_weights_classes_equally(self):
        result = binary_metrics([0, 0, 0, 1], [0.1, 0.2, 0.9, 0.8], threshold=0.5)
        self.assertAlmostEqual(result["tpr"], 1.0)
        self.assertAlmostEqual(result["tnr"], 2 / 3)
        self.assertAlmostEqual(result["balanced_accuracy"], 5 / 6)

    def test_threshold_is_fit_on_scores_not_fixed_at_half(self):
        threshold, score = calibrate_balanced_accuracy_threshold(
            [0, 0, 1, 1], [0.01, 0.02, 0.03, 0.04]
        )
        self.assertTrue(0.02 < threshold <= 0.03)
        self.assertEqual(score, 1.0)

    def test_auroc_handles_ordering_and_ties(self):
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)

    def test_macro_metric_averages_units_not_examples(self):
        result = macro_unit_metrics(
            labels=[0, 1, 0, 0, 0, 1],
            scores=[0.1, 0.9, 0.1, 0.2, 0.3, 0.1],
            units=[("a", "x"), ("a", "x")] + [("b", "y")] * 4,
            threshold=0.5,
        )
        self.assertAlmostEqual(result["mean_balanced_accuracy"], 0.75)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            binary_metrics([], [], 0.5)
        with self.assertRaises(ValueError):
            binary_metrics([0], [math.nan, 0.2], 0.5)
        with self.assertRaisesRegex(ValueError, "finite"):
            binary_metrics([0], [math.nan], 0.5)


if __name__ == "__main__":
    unittest.main()
