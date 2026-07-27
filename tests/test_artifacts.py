import tempfile
import unittest
from pathlib import Path

from surf_lie_detector.artifacts import FeatureRecord, read_feature_jsonl, write_feature_jsonl


class ArtifactTests(unittest.TestCase):
    def test_round_trip_is_deterministic(self):
        record = FeatureRecord("e1", 1, "o1", "d1", "g1", {"b": 2.0, "a": 1.0})
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.jsonl"
            second = Path(directory) / "second.jsonl"
            digest_one = write_feature_jsonl(first, [record])
            loaded = read_feature_jsonl(first)
            digest_two = write_feature_jsonl(second, loaded)
            self.assertEqual(digest_one, digest_two)
            self.assertEqual(loaded, [record])


if __name__ == "__main__":
    unittest.main()

