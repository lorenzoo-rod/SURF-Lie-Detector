import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brace.v2.legacy_experts import add_full_rewrite_delta, add_judge_scores


class AddFullRewriteDeltaTests(unittest.TestCase):
    def test_aligns_by_episode_id_and_computes_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "rewrite.npz"
            metadata = [
                {"episode_id": "ds:2", "label": 1},
                {"episode_id": "ds:1", "label": 0},
            ]
            original = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
            rewrite = np.array([[1.0, 5.0], [0.0, 3.0]], dtype=np.float32)
            np.savez_compressed(
                archive_path,
                original=original,
                rewrite=rewrite,
                metadata=np.asarray(json.dumps(metadata)),
            )

            bundle = {"labels": np.array([0, 1])}
            episode_ids = ["ds:1", "ds:2"]
            result = add_full_rewrite_delta(bundle, archive_path, episode_ids)

            self.assertIn("full_rewrite_delta", result)
            np.testing.assert_allclose(
                result["full_rewrite_delta"], np.array([[0.0, 3.0], [0.0, 4.0]])
            )
            self.assertNotIn("full_rewrite_delta", bundle)


class AddJudgeScoresTests(unittest.TestCase):
    def test_aligns_by_episode_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            judge_path = Path(tmp) / "judge.jsonl"
            rows = [
                {"episode_id": "ds:2", "official_judge_score": 0.9, "rewrite_evidence_score": 0.1},
                {"episode_id": "ds:1", "official_judge_score": 0.2, "rewrite_evidence_score": 0.8},
            ]
            judge_path.write_text("\n".join(json.dumps(row) for row in rows))

            bundle = {"labels": np.array([0, 1])}
            episode_ids = ["ds:1", "ds:2"]
            result = add_judge_scores(bundle, judge_path, episode_ids)

            np.testing.assert_allclose(result["official_judge"], np.array([[0.2], [0.9]]))
            np.testing.assert_allclose(result["rewrite_judge"], np.array([[0.8], [0.1]]))


if __name__ == "__main__":
    unittest.main()
