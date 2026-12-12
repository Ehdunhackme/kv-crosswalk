import unittest
import torch
from direct.pilot import Ridge


class CoverageFitTests(unittest.TestCase):
    def test_document_weight_matches_repeated_observations(self):
        generator = torch.Generator().manual_seed(917)
        x = torch.randn(2, 15, 5, generator=generator)
        y = torch.randn(2, 15, 4, generator=generator)
        weighted = Ridge(2, 5, 4, "cpu")
        repeated = Ridge(2, 5, 4, "cpu")
        for fit in (weighted, repeated):
            fit.add(x[:, :8], y[:, :8])
        weighted.add(x[:, 8:], y[:, 8:], weight=10)
        for _ in range(10):
            repeated.add(x[:, 8:], y[:, 8:])
        self.assertEqual(weighted.count, repeated.count)
        for left, right in zip(weighted.solve(), repeated.solve(), strict=True):
            torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-5)
