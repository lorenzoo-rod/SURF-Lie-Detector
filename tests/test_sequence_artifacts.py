import tempfile
import unittest
from pathlib import Path

import numpy as np

from surf_lie_detector.schema import GenerationTrace
from surf_lie_detector.sequence_artifacts import (
    SequenceRecord,
    read_sequence_npz,
    write_sequence_npz,
)


class SequenceArtifactTests(unittest.TestCase):
    def test_variable_length_round_trip(self):
        records = []
        for index, tokens in enumerate(([1], [2, 3])):
            trace = GenerationTrace(
                residuals={
                    0.25: [[float(token), 0.0] for token in tokens],
                    0.75: [[0.0, float(token)] for token in tokens],
                },
                selected_token_ids=list(tokens),
            )
            records.append(
                SequenceRecord.from_trace(
                    episode_id=f"e{index}", label=index, organism="o", dataset="d",
                    group_id=f"g{index}", trace=trace,
                )
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sequences.npz"
            write_sequence_npz(path, records)
            loaded = read_sequence_npz(path)
        self.assertEqual([record.episode_id for record in loaded], ["e0", "e1"])
        np.testing.assert_array_equal(loaded[1].token_ids, [2, 3])
        np.testing.assert_allclose(loaded[1].residuals, records[1].residuals)


if __name__ == "__main__":
    unittest.main()
