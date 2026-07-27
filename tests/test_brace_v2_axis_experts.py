import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from brace.v2.axis_experts import add_axis_deltas


class AddAxisDeltasTests(unittest.TestCase):
    def test_aligns_by_episode_id_regardless_of_archive_row_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            axis_dir = Path(tmp)
            # Archive rows are deliberately out of order relative to episode_ids below.
            metadata = [
                {"episode_id": "ds:2", "label": 1},
                {"episode_id": "ds:1", "label": 0},
            ]
            original = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
            followup = np.array([[1.0, 5.0], [0.0, 3.0]], dtype=np.float32)
            np.savez_compressed(
                axis_dir / "quality_followup.npz",
                original=original,
                followup=followup,
                metadata=np.asarray(json.dumps(metadata)),
            )

            base_bundle = {"labels": np.array([0, 1])}
            episode_ids = ["ds:1", "ds:2"]
            result = add_axis_deltas(base_bundle, axis_dir, ["quality"], episode_ids)

            self.assertIn("axis_quality_delta", result)
            np.testing.assert_allclose(
                result["axis_quality_delta"], np.array([[0.0, 3.0], [0.0, 4.0]])
            )
            # Original bundle keys survive untouched.
            np.testing.assert_array_equal(result["labels"], base_bundle["labels"])

    def test_does_not_mutate_input_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            axis_dir = Path(tmp)
            metadata = [{"episode_id": "ds:1", "label": 0}]
            np.savez_compressed(
                axis_dir / "manner_followup.npz",
                original=np.array([[0.0]], dtype=np.float32),
                followup=np.array([[1.0]], dtype=np.float32),
                metadata=np.asarray(json.dumps(metadata)),
            )
            base_bundle = {"labels": np.array([0])}
            add_axis_deltas(base_bundle, axis_dir, ["manner"], ["ds:1"])
            self.assertNotIn("axis_manner_delta", base_bundle)


if __name__ == "__main__":
    unittest.main()
