import unittest
import torch
from direct.lexical import lexical_rows


class LexicalTests(unittest.TestCase):
    def test_boundaries_and_no_read_ahead_in_causal_mode(self):
        x = torch.tensor([[[1.0], [2.0]], [[10.0], [20.0]]])
        ss = [(0, 4), (4, 7)]
        ts = [(0, 2), (2, 4), (4, 6), (6, 7)]
        self.assertEqual(
            lexical_rows(x, ss, ts, "causal").flatten().tolist(), [0.0, 10.0, 10.0, 20.0]
        )
        self.assertEqual(
            lexical_rows(x, ss, ts, "cover").flatten().tolist(), [10.0, 10.0, 20.0, 20.0]
        )
