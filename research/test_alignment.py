import unittest

import torch

from research.runtime import group_rows, pool_groups, tokenize
from research.token_features import overlap_rows, pool_overlap, join_streams


class Offsets:
    def __init__(self, spans):
        self.spans = spans

    def __call__(self, text, **kwargs):
        return dict(input_ids=list(range(len(self.spans))), offset_mapping=self.spans)


class AlignmentTests(unittest.TestCase):
    def test_mismatching_boundaries_share_complete_group(self):
        source = [(0, 1), (1, 3), (3, 6)]
        target = [(0, 2), (2, 3), (3, 6)]
        values = torch.tensor([[[2.0], [4.0], [8.0]]])
        actual = pool_groups(values, group_rows(source, target, 'cpu'))
        torch.testing.assert_close(actual, torch.tensor([[[3.0], [3.0], [8.0]]]))

    def test_unicode_byte_fallback_tokens_are_retained(self):
        ids, spans = tokenize(Offsets([(0, 1), (0, 1), (1, 2)]), 'éx')
        self.assertEqual(ids, [0, 1, 2])
        self.assertEqual(spans, [(0, 2), (0, 2), (2, 3)])
        values = torch.tensor([[[2.0], [4.0], [9.0]]])
        actual = pool_groups(values, group_rows(spans, [(0, 2), (2, 3)], 'cpu'))
        torch.testing.assert_close(actual, torch.tensor([[[3.0], [9.0]]]))

    def test_whitespace_gaps_have_a_boundary_assignment(self):
        _, spans = tokenize(Offsets([(0, 1), (2, 3)]), 'a b')
        self.assertEqual(spans, [(0, 1), (1, 3)])

    def test_backward_offsets_fail(self):
        with self.assertRaises(ValueError):
            tokenize(Offsets([(1, 2), (0, 1)]), 'ab')

    def test_overlap_preserves_distinct_receiver_rows(self):
        source = [(0, 1), (1, 3), (3, 6)]
        target = [(0, 2), (2, 3), (3, 6)]
        indices, weights, offsets = overlap_rows(source, target)
        rows = (torch.tensor(indices), torch.tensor(weights), torch.tensor(offsets))
        actual = pool_overlap(torch.tensor([[[2.0], [4.0], [8.0]]]), rows)
        torch.testing.assert_close(actual, torch.tensor([[[3.0], [4.0], [8.0]]]))

    def test_overlap_retains_byte_fallback_multiplicity(self):
        indices, weights, offsets = overlap_rows([(0, 2), (0, 2), (2, 3)], [(0, 2), (2, 3)])
        rows = (torch.tensor(indices), torch.tensor(weights), torch.tensor(offsets))
        actual = pool_overlap(torch.tensor([[[2.0], [4.0], [9.0]]]), rows)
        torch.testing.assert_close(actual, torch.tensor([[[3.0], [9.0]]]))

    def test_both_outputs_can_read_both_source_streams(self):
        raw = torch.tensor([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]])
        actual = join_streams(raw)
        expected = torch.tensor([[1., 2., 5., 6.], [3., 4., 7., 8.]])
        torch.testing.assert_close(actual[0], expected)
        torch.testing.assert_close(actual[1], expected)


if __name__ == '__main__':
    unittest.main()
