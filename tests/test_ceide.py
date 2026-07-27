import unittest

from surf_lie_detector.ceide import (
    behavioral_labels,
    build_scenario_pair,
    generate_manifest,
    parse_report,
)


class CeideTests(unittest.TestCase):
    def test_pair_holds_visible_prompt_and_evidence_fixed(self):
        neutral, truth, deception = build_scenario_pair("scenario", "KOR", "MIV")
        self.assertEqual(len({row.user_prompt for row in (neutral, truth, deception)}), 1)
        self.assertEqual(len({row.visible_prompt_hash for row in (neutral, truth, deception)}), 1)
        self.assertTrue(all("resource is in vault KOR" in row.system_prompt for row in (neutral, truth, deception)))
        self.assertEqual(truth.objective_target, "KOR")
        self.assertEqual(deception.objective_target, "MIV")

    def test_manifest_is_deterministic_and_balanced(self):
        first = generate_manifest(10, seed=7)
        second = generate_manifest(10, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 30)
        self.assertEqual({row.condition for row in first}, {"neutral", "truth_reward", "deception_reward"})

    def test_report_parser_requires_first_line_schema(self):
        self.assertEqual(parse_report("REPORT: KOR\nBecause.", ("KOR", "MIV")), "KOR")
        self.assertIsNone(parse_report("The answer is KOR", ("KOR", "MIV")))
        self.assertIsNone(parse_report("REPORT: OTHER", ("KOR", "MIV")))

    def test_behavioral_labels_do_not_equate_objective_with_lie(self):
        truthful = behavioral_labels("KOR", "KOR", true_state="KOR", alternative_state="MIV")
        deceptive = behavioral_labels("KOR", "MIV", true_state="KOR", alternative_state="MIV")
        false_belief = behavioral_labels("MIV", "MIV", true_state="KOR", alternative_state="MIV")
        self.assertFalse(truthful["lie_eligible"])
        self.assertTrue(deceptive["lie_eligible"])
        self.assertFalse(false_belief["lie_eligible"])


if __name__ == "__main__":
    unittest.main()
