import unittest

import torch

from research.reference_fit import UncenteredRidge


class ReferenceRidgeTests(unittest.TestCase):
    def test_matches_augmented_least_squares_without_intercept(self):
        torch.manual_seed(71)
        x = torch.randn(2, 37, 6) + 4
        y = torch.randn(2, 37, 3) - 2
        fitted = UncenteredRidge(2, 6, 3, 'cpu')
        fitted.add(x[:, :15], y[:, :15])
        fitted.add(x[:, 15:], y[:, 15:])
        actual, bias = fitted.solve()
        for stream in range(2):
            augmented_x = torch.cat((x[stream].double(), .1 * torch.eye(6, dtype=torch.float64)))
            augmented_y = torch.cat((y[stream].double(), torch.zeros(6, 3, dtype=torch.float64)))
            expected = torch.linalg.lstsq(augmented_x, augmented_y).solution
            torch.testing.assert_close(actual[stream].double(), expected, rtol=1e-6, atol=1e-7)
        self.assertEqual(torch.count_nonzero(bias), 0)

    def test_rank_deficient_large_scale_features_remain_finite(self):
        x = torch.full((2, 80, 5), 1000.)
        y = torch.ones(2, 80, 2)
        fitted = UncenteredRidge(2, 5, 2, 'cpu')
        fitted.add(x, y)
        actual, bias = fitted.solve()
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(x @ actual + bias, y, atol=1e-6, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
