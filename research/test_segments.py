import random
import unittest
from types import SimpleNamespace

import torch

from research.runtime import group_rows
from research.segment_runtime import SegmentTransfer, group_bags, pool_bags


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

    def test_joint_features_keep_key_value_and_layer_order(self):
        runner = SegmentTransfer.__new__(SegmentTransfer)
        runner.meta = {'method': 'group', 'joint_kv': 'true'}
        runner.src = SimpleNamespace(device='cpu')
        runner.sh = []
        runner.weights = {'layer_support': torch.tensor([[0, 1]])}
        source = [(0, 1), (1, 2), (2, 4)]
        target = [(0, 2), (2, 4)]
        keys = [torch.tensor([[[[1., 2.]], [[3., 4.]], [[5., 6.]]]]) + i * 10 for i in range(2)]
        values = [x + 100 for x in keys]
        cache = SimpleNamespace(pre_norm_keys=dict(enumerate(keys)),
            layers=[SimpleNamespace(values=x.transpose(1, 2)) for x in values])
        actual = runner.features(cache, source, target, 0)
        expected = torch.tensor([[2., 3., 102., 103., 12., 13., 112., 113.],
                                 [5., 6., 105., 106., 15., 16., 115., 116.]])[None].expand(2, -1, -1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(runner.features(cache, source, target, 0), actual)


if __name__ == '__main__':
    unittest.main()
