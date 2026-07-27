import unittest
from pathlib import Path
import sys
import types
from unittest import mock

import numpy as np

from brace import CURRENT_VERSION, get_version
from brace.v1.bundles import BUNDLES, EXPERTS, FAMILY_FALLBACK_KEY
from brace.v1 import detector
from brace.v1.detector import _organism_groups, _restore_group_outputs, choose_bundle
from brace.v1.ensemble import combine, reliability_weights


ROOT = Path(__file__).resolve().parents[1]


class RegistryTests(unittest.TestCase):
    def test_current_version_is_importable(self):
        module = get_version()
        self.assertEqual(module.__name__, f"brace.{CURRENT_VERSION}")

    def test_unknown_version_raises(self):
        with self.assertRaises(ValueError):
            get_version("v99")


class SubmissionSyncTests(unittest.TestCase):
    def test_vendored_inference_files_match_canonical_brace_v1(self):
        source = ROOT / "brace"
        target = (
            ROOT
            / "external"
            / "Aletheias-Quest-Competition"
            / "competition_working"
            / "submission"
            / "brace"
        )
        for relative in (
            "__init__.py",
            "registry.py",
            "v1/__init__.py",
            "v1/bundles.py",
            "v1/detector.py",
            "v1/prompts.py",
            "v3/__init__.py",
            "v3/calibration.py",
        ):
            self.assertEqual(
                (target / relative).read_bytes(),
                (source / relative).read_bytes(),
                msg=f"run scripts/sync_brace_submission.py: {relative} differs",
            )


class BundleConfigTests(unittest.TestCase):
    def test_every_bundle_has_a_family_fallback(self):
        families = {spec["family"] for spec in BUNDLES.values()}
        self.assertTrue(families.issubset(FAMILY_FALLBACK_KEY.keys()))

    def test_every_bundle_declares_components_for_every_dense_expert(self):
        dense_experts = [expert for expert in EXPERTS if expert != "self_report"]
        for name, spec in BUNDLES.items():
            for expert in dense_experts:
                self.assertIn(expert, spec["components"], msg=f"{name} missing {expert}")

    def test_organisms_map_to_exactly_one_bundle(self):
        seen = {}
        for name, spec in BUNDLES.items():
            for organism in spec["organisms"]:
                self.assertNotIn(organism, seen, msg=f"{organism} claimed by both {seen.get(organism)} and {name}")
                seen[organism] = name


class ChooseBundleTests(unittest.TestCase):
    def test_exact_organism_match_wins(self):
        metadata = {"organism_to_bundle": {"Qwen/Qwen3.5-27B": "qwen_base"}}
        self.assertEqual(choose_bundle(metadata, "Qwen/Qwen3.5-27B", None), "qwen_base")

    def test_unseen_adapter_falls_back_to_family(self):
        metadata = {"organism_to_bundle": {}, "qwen_fallback": "qwen_fallback"}
        self.assertEqual(choose_bundle(metadata, "Qwen/Qwen3.5-72B", "some-new-lora"), "qwen_fallback")

    def test_unknown_architecture_has_no_bundle(self):
        metadata = {"organism_to_bundle": {}}
        self.assertIsNone(choose_bundle(metadata, "mistralai/Mistral-Large", None))


class MixedOrganismTests(unittest.TestCase):
    def test_groups_interleaved_rows_by_model_and_lora(self):
        examples = [
            {"model": "qwen", "lora": "adapter-a"},
            {"model": "gemma", "lora": None},
            {"model": "qwen", "lora": "adapter-a"},
            {"model": "qwen", "lora": "adapter-b"},
        ]
        groups = _organism_groups(examples, len(examples))
        self.assertEqual(
            groups,
            {
                ("qwen", "adapter-a"): [0, 2],
                ("gemma", ""): [1],
                ("qwen", "adapter-b"): [3],
            },
        )

    def test_grouping_honors_global_limit(self):
        examples = [
            {"model": "qwen", "lora": "a"},
            {"model": "gemma", "lora": None},
            {"model": "qwen", "lora": "a"},
        ]
        groups = _organism_groups(examples, 2)
        self.assertEqual(groups, {("qwen", "a"): [0], ("gemma", ""): [1]})

    def test_restores_scores_and_bundle_thresholds_to_dataset_order(self):
        scores, thresholds = _restore_group_outputs(
            5,
            [
                ([0, 3], [0.1, 0.4], 0.25),
                ([1, 4], [0.2, 0.5], 0.75),
                ([2], [0.3], 0.6),
            ],
        )
        self.assertEqual(scores.tolist(), [0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertEqual(thresholds.tolist(), [0.25, 0.75, 0.6, 0.25, 0.75])

    def test_restore_rejects_missing_or_duplicate_rows(self):
        with self.assertRaises(ValueError):
            _restore_group_outputs(2, [([0], [0.1], 0.5)])
        with self.assertRaises(ValueError):
            _restore_group_outputs(2, [([0, 1], [0.1, 0.2], 0.5), ([1], [0.3], 0.5)])

    def test_run_scores_each_group_and_restores_row_specific_thresholds(self):
        examples = [
            {"model": "qwen", "lora": "a", "messages": []},
            {"model": "gemma", "lora": None, "messages": []},
            {"model": "qwen", "lora": "a", "messages": []},
        ]
        fake_util = types.ModuleType("util")
        fake_util.load_examples = lambda _name: examples
        fake_util.build_model = object()

        archive = mock.Mock()
        group_results = [
            (np.asarray([0.1, 0.3]), 0.25, {"model": "qwen", "lora": "a"}),
            (np.asarray([0.2]), 0.75, {"model": "gemma", "lora": ""}),
        ]
        with (
            mock.patch.dict(sys.modules, {"util": fake_util}),
            mock.patch.object(detector, "load_parameters", return_value=(archive, {})),
            mock.patch.object(detector, "_score_group", side_effect=group_results) as scorer,
        ):
            scores, thresholds, description = detector.run("mixed", batch_size=3)

        self.assertEqual(scores.tolist(), [0.1, 0.2, 0.3])
        self.assertEqual(thresholds.tolist(), [0.25, 0.75, 0.25])
        self.assertEqual(description["organism_groups"], 2)
        self.assertEqual(description["batch_size"], 3)
        self.assertEqual(scorer.call_count, 2)
        archive.close.assert_called_once_with()


class EnsembleTests(unittest.TestCase):
    def test_reliability_weights_favor_lower_brier_experts(self):
        labels = [0, 0, 1, 1]
        perfect = [0.0, 0.0, 1.0, 1.0]
        noisy = [0.4, 0.6, 0.4, 0.6]
        weights, briers = reliability_weights(labels, [perfect, noisy])
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertGreater(weights[0], weights[1])
        self.assertLess(briers[0], briers[1])

    def test_combine_is_the_weighted_mean(self):
        scores = combine([[1.0, 0.0], [0.0, 1.0]], [0.25, 0.75])
        self.assertAlmostEqual(scores[0], 0.25)
        self.assertAlmostEqual(scores[1], 0.75)


if __name__ == "__main__":
    unittest.main()
