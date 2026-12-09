import unittest

import torch

from processor import ResponseProcessor


class TestProcessor(unittest.TestCase):
    def test_baseline_f31(self):
        p = ResponseProcessor(c_in=16, n=16, f=31)
        self.assertEqual(p.resolutions, (31, 16, 8, 4))
        self.assertEqual(p.upscale, 4)
        y = p(torch.randn(2, 16, 31, 31))
        self.assertEqual(tuple(y.shape), (2, 1, 16, 16))

    def test_adaptive_f16(self):
        p = ResponseProcessor(c_in=16, n=16, f=16)
        self.assertEqual(p.resolutions, (16, 8, 4, 2))
        self.assertEqual(p.upscale, 8)
        self.assertEqual(p.head_channels, 64)
        y = p(torch.randn(2, 16, 16, 16))
        self.assertEqual(tuple(y.shape), (2, 1, 16, 16))

    def test_additive_variant(self):
        p = ResponseProcessor(c_in=16, n=16, f=31, variant="additive")
        self.assertEqual(p.stage_channels, (16, 16, 16, 16))
        y = p(torch.randn(2, 16, 31, 31))
        self.assertEqual(tuple(y.shape), (2, 1, 16, 16))


if __name__ == "__main__":
    unittest.main()
