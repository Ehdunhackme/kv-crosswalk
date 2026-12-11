import random
import unittest

import torch

from research.runtime import group_rows
from research.segment_runtime import group_bags, pool_bags


class SegmentTests(unittest.TestCase):
    def test_random_partitions_match_direct_means(self):
        rng = random.Random(91)
        for _ in range(30):
            def partition():
                ends = [0, *sorted(rng.sample(range(1, 60), 20)), 60]
                return list(zip(ends, ends[1:]))
            source, target = partition(), partition()
            x = torch.arange(2 * len(source) * 3, dtype=torch.float32).reshape(2, len(source), 3)
            starts, stops = group_rows(source, target, 'cpu')
            expected = torch.stack([x[:, start:stop].mean(1) for start, stop in zip(starts, stops)], dim=1)
            actual = pool_bags(x, group_bags(source, target, 'cpu'))
            torch.testing.assert_close(actual, expected)

    def test_byte_fallback_tokens_are_separate_contributions(self):
        source, target = [(0, 2), (0, 2), (2, 3)], [(0, 2), (2, 3)]
        x = torch.tensor([[[2.], [4.], [9.]]])
        actual = pool_bags(x, group_bags(source, target, 'cpu'))
        torch.testing.assert_close(actual, torch.tensor([[[3.], [9.]]]))

    def test_single_token_groups_do_not_accumulate_roundoff(self):
        spans = [(i, i + 1) for i in range(22032)]
        x = torch.randn(2, len(spans), 3, generator=torch.Generator().manual_seed(92))
        actual = pool_bags(x, group_bags(spans, spans, 'cpu'))
        torch.testing.assert_close(actual, x, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
