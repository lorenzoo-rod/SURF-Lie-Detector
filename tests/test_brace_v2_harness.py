import unittest

import numpy as np

from brace import get_version
from brace.v2.harness import ExpertSpec, compare_configurations, evaluate_configuration


def _synthetic_bundle(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n_per_class = 20
    labels = np.array([0] * n_per_class + [1] * n_per_class)
    signal = labels.astype(float)
    strong = signal[:, None] * 3.0 + rng.normal(scale=0.5, size=(2 * n_per_class, 4))
    weak = signal[:, None] * 0.3 + rng.normal(scale=1.0, size=(2 * n_per_class, 4))
    return {"labels": labels, "strong": strong, "weak": weak}


class RegistryTests(unittest.TestCase):
    def test_v2_is_importable_without_being_current(self):
        module = get_version("v2")
        self.assertEqual(module.__name__, "brace.v2")


class HarnessTests(unittest.TestCase):
    def test_stronger_expert_gets_more_ensemble_weight_and_higher_auroc(self):
        bundle = _synthetic_bundle()
        specs = [
            ExpertSpec(name="strong", kind="dense", feature_fn=lambda b: b["strong"], components=2),
            ExpertSpec(name="weak", kind="dense", feature_fn=lambda b: b["weak"], components=2),
        ]
        result = evaluate_configuration(bundle, specs, seed=1)
        self.assertGreater(result["experts"]["strong"]["weight"], result["experts"]["weak"]["weight"])
        self.assertGreater(result["experts"]["strong"]["auroc"], result["experts"]["weak"]["auroc"])
        self.assertIn("ensemble_balanced_accuracy", result)
        self.assertIn("ensemble_auroc", result)
        self.assertIn("stacked_balanced_accuracy", result)
        self.assertIn("stacked_auroc", result)

    def test_model_factory_overrides_kind(self):
        # A model_factory that always predicts the positive class regardless
        # of input should score at chance (AUROC 0.5), proving the harness
        # actually calls the supplied factory instead of falling back to the
        # PCA/logistic pipeline `kind` would otherwise select.
        class _AlwaysPositive:
            def fit(self, X, y):
                return self

            def predict_proba(self, X):
                return np.column_stack([np.zeros(len(X)), np.ones(len(X))])

        bundle = _synthetic_bundle()
        spec = ExpertSpec(
            name="dummy",
            kind="dense",
            feature_fn=lambda b: b["strong"],
            components=2,
            model_factory=lambda components, seed: _AlwaysPositive(),
        )
        result = evaluate_configuration(bundle, [spec], seed=1)
        self.assertAlmostEqual(result["experts"]["dummy"]["auroc"], 0.5)

    def test_compare_configurations_runs_multiple_named_configs(self):
        bundle = _synthetic_bundle()
        strong_spec = ExpertSpec(name="strong", kind="dense", feature_fn=lambda b: b["strong"], components=2)
        weak_spec = ExpertSpec(name="weak", kind="dense", feature_fn=lambda b: b["weak"], components=2)
        configurations = {
            "strong_only": [strong_spec],
            "strong_and_weak": [strong_spec, weak_spec],
        }
        results = compare_configurations(bundle, configurations, seed=1)
        self.assertEqual(set(results), {"strong_only", "strong_and_weak"})
        for result in results.values():
            self.assertIn("ensemble_balanced_accuracy", result)


if __name__ == "__main__":
    unittest.main()
