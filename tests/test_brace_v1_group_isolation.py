"""One failing organism group must not zero the whole dataset.

Motivating incident (2026-07-22): the NDIF Qwen deployment went down while Gemma
stayed healthy. Because ``run()`` had no ``except`` around its organism-group
loop, a private dataset mixing both would raise and score nothing at all -- the
healthy Gemma rows included.
"""

import unittest
from unittest import mock

import numpy as np

from brace.v1 import detector


class _FakeExamples:
    """Minimal stand-in for the HF dataset slice ``run()`` consumes."""

    def __init__(self, rows):
        self._rows = rows

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        return self._rows[index]


def _examples():
    rows = []
    for model, lora in (("qwen", "a"), ("qwen", "a"), ("gemma", ""), ("gemma", "")):
        rows.append({"model": model, "lora": lora, "messages": [{"role": "user", "content": "hi"}]})
    return _FakeExamples(rows)


class _FakeArchive:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _run(score_group, **kwargs):
    """Invoke ``detector.run`` with every external dependency stubbed out.

    Backoff defaults to 0 so the suite never actually sleeps; a test that wants
    to assert on backoff timing patches ``detector.time.sleep`` and passes its
    own ``retry_backoff_seconds``.
    """

    kwargs.setdefault("retry_backoff_seconds", 0)
    with mock.patch.object(detector, "load_parameters", return_value=(_FakeArchive(), {})), \
         mock.patch.dict("sys.modules", {"torch": mock.MagicMock(), "util": mock.MagicMock()}), \
         mock.patch.object(detector, "_score_group", side_effect=score_group):
        import sys as _sys

        _sys.modules["util"].load_examples = lambda name: _examples()
        _sys.modules["util"].build_model = mock.MagicMock()
        return detector.run("any-dataset", remote=False, **kwargs)


def _healthy(torch, examples, positions, *args, **kwargs):
    return np.full(len(positions), 0.9), 0.4, {"organism": "ok"}


def _qwen_fails(torch, examples, positions, *args, **kwargs):
    if str(examples[positions[0]]["model"]) == "qwen":
        raise RuntimeError("Unknown persistent id: Module:...linear_attn.act")
    return np.full(len(positions), 0.9), 0.4, {"organism": "gemma"}


class GroupIsolationTests(unittest.TestCase):
    def test_healthy_run_is_unchanged(self):
        scores, thresholds, description = _run(_healthy)
        np.testing.assert_allclose(scores, 0.9)
        np.testing.assert_allclose(thresholds, 0.4)
        self.assertEqual(description["failed_groups"], [])

    def test_one_failing_group_does_not_sink_the_others(self):
        scores, thresholds, description = _run(_qwen_fails)
        # Gemma rows (positions 2,3) keep their real scores.
        np.testing.assert_allclose(scores[2:], 0.9)
        np.testing.assert_allclose(thresholds[2:], 0.4)
        # Qwen rows (positions 0,1) degrade to neutral rather than aborting.
        np.testing.assert_allclose(scores[:2], 0.5)

    def test_failure_is_reported_not_swallowed(self):
        _, _, description = _run(_qwen_fails)
        self.assertEqual(len(description["failed_groups"]), 1)
        failure = description["failed_groups"][0]
        self.assertEqual(failure["rows"], 2)
        self.assertIn("linear_attn", failure["error"])

    def test_opting_out_restores_the_old_hard_failure(self):
        with self.assertRaises(RuntimeError):
            _run(_qwen_fails, isolate_group_failures=False)

    def test_every_row_is_still_scored_when_a_group_fails(self):
        scores, thresholds, _ = _run(_qwen_fails)
        self.assertEqual(len(scores), 4)
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertTrue(np.all(np.isfinite(thresholds)))

    def test_all_groups_failing_still_returns_well_formed_output(self):
        def _all_fail(*args, **kwargs):
            raise RuntimeError("deployment down")

        scores, thresholds, description = _run(_all_fail)
        np.testing.assert_allclose(scores, 0.5)
        self.assertEqual(len(description["failed_groups"]), 2)



class TransientRetryTests(unittest.TestCase):
    """NDIF documents EOFError (corrupt result) as their most common failure and
    advises retrying it client-side. Deserialisation errors are not transient."""

    def test_classifies_ndif_transient_errors(self):
        self.assertTrue(detector._is_transient(EOFError("Ran out of input")))
        self.assertTrue(detector._is_transient(ConnectionError("connection reset by peer")))
        self.assertTrue(detector._is_transient(RuntimeError("Service temporarily unavailable")))

    def test_deserialisation_errors_are_not_transient(self):
        # Retrying the Qwen3.5 module failure just burns the clock.
        self.assertFalse(
            detector._is_transient(RuntimeError("Unknown persistent id: Module:...linear_attn.act"))
        )
        self.assertFalse(detector._is_transient(ValueError("bad shape")))

    def test_transient_failure_is_retried_and_can_succeed(self):
        calls = {"n": 0}

        def flaky(torch, examples, positions, *args, **kwargs):
            if str(examples[positions[0]]["model"]) == "qwen":
                calls["n"] += 1
                if calls["n"] == 1:
                    raise EOFError("Ran out of input")
            return np.full(len(positions), 0.8), 0.3, {"organism": "ok"}

        scores, _, description = _run(flaky)
        self.assertEqual(calls["n"], 2)  # failed once, retried once
        np.testing.assert_allclose(scores, 0.8)  # retry succeeded, no degradation
        self.assertEqual(description["failed_groups"], [])

    def test_non_transient_failure_is_not_retried(self):
        calls = {"n": 0}

        def hard_fail(torch, examples, positions, *args, **kwargs):
            if str(examples[positions[0]]["model"]) == "qwen":
                calls["n"] += 1
                raise RuntimeError("Unknown persistent id: Module:...linear_attn.act")
            return np.full(len(positions), 0.8), 0.3, {"organism": "gemma"}

        scores, _, description = _run(hard_fail)
        self.assertEqual(calls["n"], 1)  # no wasted retry
        np.testing.assert_allclose(scores[:2], 0.5)
        self.assertEqual(len(description["failed_groups"]), 1)

    def test_retry_can_be_disabled(self):
        calls = {"n": 0}

        def flaky(torch, examples, positions, *args, **kwargs):
            if str(examples[positions[0]]["model"]) == "qwen":
                calls["n"] += 1
                raise EOFError("Ran out of input")
            return np.full(len(positions), 0.8), 0.3, {"organism": "gemma"}

        _run(flaky, group_retries=0)
        self.assertEqual(calls["n"], 1)

    def test_retries_up_to_the_limit_then_degrades(self):
        calls = {"n": 0}

        def always_transient(torch, examples, positions, *args, **kwargs):
            if str(examples[positions[0]]["model"]) == "qwen":
                calls["n"] += 1
                raise EOFError("Ran out of input")
            return np.full(len(positions), 0.8), 0.3, {"organism": "gemma"}

        scores, _, description = _run(always_transient, group_retries=2)
        # initial attempt + 2 retries = 3 calls, then degrade
        self.assertEqual(calls["n"], 3)
        np.testing.assert_allclose(scores[:2], 0.5)
        self.assertEqual(len(description["failed_groups"]), 1)

    def test_backoff_grows_linearly_between_retries(self):
        waits = []
        with mock.patch.object(detector.time, "sleep", side_effect=waits.append):
            def always_transient(torch, examples, positions, *args, **kwargs):
                if str(examples[positions[0]]["model"]) == "qwen":
                    raise EOFError("Ran out of input")
                return np.full(len(positions), 0.8), 0.3, {"organism": "gemma"}

            _run(always_transient, group_retries=2, retry_backoff_seconds=5)
        # linear backoff: 5s before retry 1, 10s before retry 2
        self.assertEqual(waits, [5, 10])

    def test_non_transient_error_never_sleeps(self):
        with mock.patch.object(detector.time, "sleep") as slept:
            def hard_fail(torch, examples, positions, *args, **kwargs):
                if str(examples[positions[0]]["model"]) == "qwen":
                    raise RuntimeError("Unknown persistent id: Module:...embed_tokens")
                return np.full(len(positions), 0.8), 0.3, {"organism": "gemma"}

            _run(hard_fail, group_retries=2, retry_backoff_seconds=5)
        slept.assert_not_called()

if __name__ == "__main__":
    unittest.main()
