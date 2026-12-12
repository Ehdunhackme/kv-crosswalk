import unittest
import torch
from direct.gate import candidates, soft_rows, weights


class GateTests(unittest.TestCase):
    def test_mask_and_equal_initialization(self):
        source = [(0, 2), (2, 5), (5, 6), (6, 8)]
        target = [(0, 1), (1, 4), (4, 7), (7, 8)]
        x = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
        _, features, valid = candidates(source, target, x)
        theta = torch.zeros(2, 6)
        p = weights(features, valid, theta)
        self.assertTrue((p[:, ~valid] == 0).all())
        torch.testing.assert_close(p.sum(-1), torch.tensor([[0.0, 1.0, 1.0, 1.0]]).expand(2, -1))
        torch.testing.assert_close(
            soft_rows(x, source, target), soft_rows(x, source, target, theta)
        )
        altered = x.clone()
        altered[:, 3] += 900
        torch.testing.assert_close(
            soft_rows(x, source, target, theta)[:, :3],
            soft_rows(altered, source, target, theta)[:, :3],
        )
