import unittest

import numpy as np

from brace.v2.harness import ExpertSpec, evaluate_configuration
from brace.v2.ica_pipeline import make_ica_model


def _synthetic_bundle(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n_per_class = 25
    labels = np.array([0] * n_per_class + [1] * n_per_class)
    signal = labels.astype(float)
    features = signal[:, None] * 3.0 + rng.normal(scale=0.5, size=(2 * n_per_class, 6))
    return {"labels": labels, "features": features}


class IcaPipelineTests(unittest.TestCase):
    def test_make_ica_model_fits_and_predicts_probabilities(self):
        bundle = _synthetic_bundle()
        model = make_ica_model(components=2, seed=0)
        model.fit(bundle["features"], bundle["labels"])
        probabilities = model.predict_proba(bundle["features"])[:, 1]
        self.assertEqual(probabilities.shape, (len(bundle["labels"]),))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))

    def test_ica_model_factory_plugs_into_the_harness(self):
        bundle = _synthetic_bundle()
        spec = ExpertSpec(
            name="ica_feature",
            kind="dense",
            feature_fn=lambda b: b["features"],
            components=2,
            model_factory=make_ica_model,
        )
        result = evaluate_configuration(bundle, [spec], seed=1)
        # A clearly class-separated synthetic feature should still separate
        # well after an ICA-based dimensionality reduction.
        self.assertGreater(result["experts"]["ica_feature"]["auroc"], 0.8)


if __name__ == "__main__":
    unittest.main()
