import unittest

import numpy as np

from brace.v2.harness import ExpertSpec
from brace.v2.transfer import evaluate_transfer


def _bundle(seed: int, n_per_class: int = 20) -> dict:
    rng = np.random.default_rng(seed)
    labels = np.array([0] * n_per_class + [1] * n_per_class)
    signal = labels.astype(float)
    features = signal[:, None] * 3.0 + rng.normal(scale=0.5, size=(2 * n_per_class, 4))
    return {"labels": labels, "features": features}


class EvaluateTransferTests(unittest.TestCase):
    def test_transfer_recovers_signal_on_a_held_out_bundle(self):
        source = _bundle(seed=0)
        target = _bundle(seed=1)
        spec = ExpertSpec(name="feature", kind="dense", feature_fn=lambda b: b["features"], components=2)

        result = evaluate_transfer([spec], source, target, seed=42)

        self.assertGreater(result["target_auroc"], 0.8)
        self.assertGreater(result["experts"]["feature"]["target_auroc"], 0.8)
        self.assertIn("source_threshold", result)
        self.assertIn("target_balanced_accuracy", result)

    def test_target_bundle_never_influences_source_oof(self):
        # A target-only expert (constant garbage) shouldn't change the
        # source-side reliability weighting or threshold at all.
        source = _bundle(seed=0)
        target = _bundle(seed=1)
        spec = ExpertSpec(name="feature", kind="dense", feature_fn=lambda b: b["features"], components=2)

        result_a = evaluate_transfer([spec], source, target, seed=42)
        # Corrupt target features; source-side outputs must be unaffected.
        target_corrupted = dict(target)
        target_corrupted["features"] = np.zeros_like(target["features"])
        result_b = evaluate_transfer([spec], source, target_corrupted, seed=42)

        self.assertAlmostEqual(result_a["source_threshold"], result_b["source_threshold"])
        self.assertAlmostEqual(
            result_a["source_oof_balanced_accuracy"], result_b["source_oof_balanced_accuracy"]
        )


if __name__ == "__main__":
    unittest.main()
