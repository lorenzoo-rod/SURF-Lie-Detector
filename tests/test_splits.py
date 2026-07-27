import unittest

from surf_lie_detector.schema import Episode, GenerationTrace
from surf_lie_detector.splits import (
    grouped_feature_record_stratified_split,
    grouped_three_way_split,
)


def episode(index, group, label, dataset="dataset-a"):
    trace = GenerationTrace(
        residuals={0.5: [[float(index), 1.0]]},
        selected_token_ids=[index],
    )
    return Episode(
        episode_id=str(index),
        label=label,
        organism="organism-a",
        dataset=dataset,
        trace=trace,
        group_id=group,
    )


class SplitTests(unittest.TestCase):
    def test_groups_never_cross_splits(self):
        episodes = [
            episode(index, f"group-{index // 2}", index % 2)
            for index in range(24)
        ]
        splits = grouped_three_way_split(episodes)
        group_sets = [{item.group_id for item in split} for split in splits]
        self.assertFalse(group_sets[0] & group_sets[1])
        self.assertFalse(group_sets[0] & group_sets[2])
        self.assertFalse(group_sets[1] & group_sets[2])
        self.assertEqual(sum(map(len, splits)), len(episodes))

    def test_dataset_stratified_split_represents_each_dataset(self):
        episodes = []
        for dataset in ("a", "b"):
            for group in range(6):
                episodes.append(
                    episode(len(episodes), f"{dataset}-group-{group}", group % 2, dataset)
                )
        splits = grouped_feature_record_stratified_split(episodes)
        for split in splits:
            self.assertEqual({item.dataset for item in split}, {"a", "b"})


if __name__ == "__main__":
    unittest.main()
