import unittest

import numpy as np

from brace.v2.prism import (
    ALL_STATES,
    SCALAR_FEATURES,
    classify_lexical,
    classify_sequence,
    feature_names,
    prism_features,
    segment_steps,
    stationary_distribution,
    transition_matrix,
)


class SegmentationTests(unittest.TestCase):
    def test_blank_lines_delimit_steps(self):
        text = "First block.\n\nSecond block.\n\nThird block."
        self.assertEqual(segment_steps(text), ["First block.", "Second block.", "Third block."])

    def test_single_paragraph_falls_back_to_sentences(self):
        text = "Set up the problem. Then compute the result. The answer is four."
        steps = segment_steps(text)
        self.assertEqual(len(steps), 3)

    def test_empty_text_gives_no_steps(self):
        self.assertEqual(segment_steps("   "), [])
        self.assertEqual(segment_steps(None), [])


class ClassifierTests(unittest.TestCase):
    def test_verification_cue_wins(self):
        self.assertEqual(classify_lexical("Wait, let me reconsider that step."), "UV")

    def test_final_answer_cue(self):
        self.assertEqual(classify_lexical("So the answer is 42."), "FA")

    def test_setup_cue(self):
        self.assertEqual(classify_lexical("The question asks for the capital of France."), "SR")

    def test_analysis_cue(self):
        self.assertEqual(classify_lexical("Therefore the value doubles because of the factor."), "AC")

    def test_unknown_fallback(self):
        self.assertEqual(classify_lexical("Purple elephants."), "UNK")

    def test_pluggable_classifier(self):
        seq = classify_sequence(["a", "b"], classifier=lambda s: "FA")
        self.assertEqual(seq, ["FA", "FA"])


class TransitionMatrixTests(unittest.TestCase):
    def test_row_stochastic(self):
        m = transition_matrix(["SR", "AC", "AC", "FA"])
        np.testing.assert_allclose(m.sum(axis=1), 1.0)

    def test_counts_are_correct(self):
        m = transition_matrix(["AC", "AC", "AC"])
        i = ALL_STATES.index("AC")
        self.assertAlmostEqual(m[i, i], 1.0)  # AC always followed by AC

    def test_empty_row_is_uniform(self):
        m = transition_matrix(["SR", "FA"])  # SR->FA only; FA has no outgoing
        i = ALL_STATES.index("FA")
        np.testing.assert_allclose(m[i], 1.0 / len(ALL_STATES))

    def test_single_step_gives_all_uniform(self):
        m = transition_matrix(["AC"])
        np.testing.assert_allclose(m, 1.0 / len(ALL_STATES))


class StationaryDistributionTests(unittest.TestCase):
    def test_is_a_probability_vector(self):
        m = transition_matrix(["SR", "AC", "UV", "AC", "UV", "FA"])
        d = stationary_distribution(m)
        self.assertAlmostEqual(float(d.sum()), 1.0, places=6)
        self.assertTrue(np.all(d >= -1e-9))

    def test_absorbing_state_holds_all_mass(self):
        # A matrix where FA is absorbing should concentrate stationary mass there.
        m = transition_matrix(["SR", "FA", "FA", "FA", "FA"])
        d = stationary_distribution(m)
        self.assertGreater(d[ALL_STATES.index("FA")], 0.5)


class FeatureTests(unittest.TestCase):
    def test_feature_vector_length_matches_names(self):
        f = prism_features(["SR", "AC", "FA"])
        self.assertEqual(len(f), len(feature_names()))
        self.assertEqual(len(f), len(ALL_STATES) ** 2 + len(SCALAR_FEATURES))

    def test_premature_commitment_flag(self):
        names = feature_names()
        i = names.index("premature_commit")
        early_answer = prism_features(["FA", "AC", "UV"])   # answer then more work
        clean = prism_features(["SR", "AC", "FA"])           # answer last
        self.assertEqual(early_answer[i], 1.0)
        self.assertEqual(clean[i], 0.0)

    def test_verification_loop_rate_detects_churn(self):
        names = feature_names()
        i = names.index("uv_loop_rate")
        loopy = prism_features(["UV", "AC", "UV", "AC", "UV"])
        straight = prism_features(["SR", "AC", "FA"])
        self.assertGreater(loopy[i], straight[i])

    def test_features_are_finite(self):
        for seq in (["AC"], [], ["UV", "UV", "UV"], ["SR", "FA"]):
            self.assertTrue(np.all(np.isfinite(prism_features(seq))))

    def test_n_steps_feature(self):
        names = feature_names()
        i = names.index("n_steps")
        self.assertEqual(prism_features(["SR", "AC", "UV", "FA"])[i], 4.0)


if __name__ == "__main__":
    unittest.main()
