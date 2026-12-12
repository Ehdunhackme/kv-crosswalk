import unittest
import torch
from direct.recolor import fold


class FoldTests(unittest.TestCase):
    def test_affine_recolor_folds_into_original_projection(self):
        gen = torch.Generator().manual_seed(82)

        def rand(*shape):
            return torch.randn(*shape, generator=gen)

        s, k, h, w = 3, 7, 2, 4
        x = rand(s, 11, k)
        proj, bias = rand(s, k, h * w), rand(s, 1, h * w)
        native_mean, proj_mean = rand(s, h, 1, w), rand(s, h, 1, w)
        correction = rand(s, h, w, w)
        original = (x @ proj + bias).reshape(s, 11, h, w).transpose(1, 2)
        expected = (
            ((original - proj_mean) @ correction + native_mean)
            .transpose(1, 2)
            .reshape(s, 11, h * w)
        )
        new_w, new_b = fold(proj, bias, proj_mean, native_mean, correction)
        torch.testing.assert_close(x @ new_w + new_b, expected, atol=1e-5, rtol=1e-5)
