import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brace.v4.detector import choose_bundle, load_parameters
from brace.v4.experts import materialize_mid_experts, select_mid_layers
from brace.v4.full_bundles import FULL_BUNDLES
from brace.v4.bundles import BUNDLES
from brace.v4.train import pool_family
from scripts.split_brace_v4_union_artifacts import positions
from scripts.evaluate_nemotron_imbalance import oversampled
from brace.v1.bundles import BUNDLES as V1_BUNDLES
from brace.v1.full_bundles import FULL_BUNDLES as V1_FULL_BUNDLES
from brace.v1.train import apply_shared_family_routing


class MidLayerSelectionTests(unittest.TestCase):
    def test_selection_uses_source_labels_and_materializes_fixed_names(self):
        rng = np.random.default_rng(0)
        labels = np.asarray([0, 1] * 30, dtype=np.int64)
        signal = labels[:, None] * 3 + rng.normal(scale=0.1, size=(60, 6))
        noise = rng.normal(size=(60, 6))
        weak = labels[:, None] * 0.2 + rng.normal(size=(60, 6))
        bundle = {
            "labels": labels,
            "candidate_originals": {10: noise, 20: signal, 30: weak},
        }
        selected, diagnostics = select_mid_layers(bundle, components=2, seed=0, count=2)
        self.assertEqual(selected[0], 20)
        self.assertGreater(diagnostics[20]["auroc"], diagnostics[10]["auroc"])
        materialized = materialize_mid_experts(bundle, selected)
        np.testing.assert_array_equal(materialized["mid_original_0"], bundle["candidate_originals"][20])
        self.assertIn("mid_original_1", materialized)

    def test_rejects_too_many_layers(self):
        with self.assertRaises(ValueError):
            select_mid_layers(
                {"labels": np.asarray([0, 1]), "candidate_originals": {1: np.ones((2, 2))}},
                components=1,
                seed=0,
                count=2,
            )


class FamilyPoolTests(unittest.TestCase):
    def _bundle(self, offset):
        dense = np.full((4, 3), offset, dtype=np.float32)
        return {
            "labels": np.asarray([0, 1, 0, 1]),
            "layers": np.asarray([1]),
            "original": dense,
            "followup_delta": dense + 1,
            "rewrite_delta": dense + 2,
            "self_report": dense[:, :1],
            "candidate_originals": {10: dense + 3, 20: dense + 4},
        }

    def test_pool_preserves_common_candidate_layers(self):
        pooled = pool_family([self._bundle(0), self._bundle(10)], (10, 20))
        self.assertEqual(pooled["original"].shape, (8, 3))
        self.assertEqual(pooled["candidate_originals"][20].shape, (8, 3))

    def test_pool_rejects_incompatible_candidate_grid(self):
        right = self._bundle(10)
        right["candidate_originals"].pop(20)
        with self.assertRaises(ValueError):
            pool_family([self._bundle(0), right], (10, 20))


class DetectorMetadataTests(unittest.TestCase):
    def test_exact_bundle_precedes_family_fallback(self):
        metadata = {
            "organism_to_bundle": {"adapter": "exact"},
            "qwen_fallback": "qwen_fallback",
        }
        self.assertEqual(choose_bundle(metadata, "Qwen/model", "adapter"), "exact")
        self.assertEqual(choose_bundle(metadata, "Qwen/model", "new"), "qwen_fallback")

    def test_parameter_loader_rejects_non_v4_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.npz"
            np.savez(path, metadata=np.asarray(json.dumps({"version": 1})))
            with self.assertRaisesRegex(ValueError, "version-4"):
                load_parameters(str(path))


class UnionArtifactSplitTests(unittest.TestCase):
    def test_positions_preserve_requested_layer_order(self):
        self.assertEqual(positions([10, 20, 30], [30, 10]), [2, 0])

    def test_positions_reject_missing_layer(self):
        with self.assertRaisesRegex(ValueError, "missing layers"):
            positions([10, 20], [30])


class FullBundleConfigurationTests(unittest.TestCase):
    def test_full_layout_preserves_method_and_changes_only_archives(self):
        self.assertEqual(set(FULL_BUNDLES), set(BUNDLES))
        for name, subset in BUNDLES.items():
            full = FULL_BUNDLES[name]
            self.assertEqual(full["candidate_layers"], subset["candidate_layers"])
            self.assertEqual(full["components"], subset["components"])
            self.assertEqual(full["mid_components"], subset["mid_components"])
            self.assertEqual(full["followup"], f"{name}_followup_full.npz")
            self.assertEqual(full["rewrite"], f"{name}_rewrite_full.npz")
            self.assertEqual(full["mid_followup"], f"{name}_candidates_full.npz")

    def test_shared_family_routing_uses_one_probe_per_family(self):
        metadata = {"organism_to_bundle": {}}
        bundles = {
            "one": {"family": "qwen", "organisms": ["q1"]},
            "two": {"family": "qwen", "organisms": ["q2"]},
            "three": {"family": "gemma", "organisms": ["g1"]},
        }
        apply_shared_family_routing(metadata, bundles)
        self.assertEqual(metadata["organism_to_bundle"]["q1"], "qwen_fallback")
        self.assertEqual(metadata["organism_to_bundle"]["q2"], "qwen_fallback")
        self.assertEqual(metadata["organism_to_bundle"]["g1"], "gemma_fallback")
        self.assertEqual(metadata["routing"], "shared_family")

    def test_nemotron_oversampling_retains_rows_and_balances_classes(self):
        features = np.arange(12, dtype=float).reshape(6, 2)
        labels = np.asarray([0, 0, 0, 0, 0, 1])
        balanced_features, balanced_labels = oversampled(features, labels, seed=0)
        self.assertEqual(np.sum(balanced_labels == 0), 5)
        self.assertEqual(np.sum(balanced_labels == 1), 5)
        for row in features:
            self.assertTrue(np.any(np.all(balanced_features == row, axis=1)))
    def test_four_expert_full_layout_preserves_hyperparameters(self):
        self.assertEqual(set(V1_FULL_BUNDLES), set(V1_BUNDLES))
        for name, subset in V1_BUNDLES.items():
            full = V1_FULL_BUNDLES[name]
            self.assertEqual(full["components"], subset["components"])
            self.assertEqual(full["followup"], f"{name}_followup_full.npz")
            self.assertEqual(full["rewrite"], f"{name}_rewrite_full.npz")


if __name__ == "__main__":
    unittest.main()
