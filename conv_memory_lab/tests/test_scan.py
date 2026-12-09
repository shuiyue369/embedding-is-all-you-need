import unittest

import torch

from scan import CosineScan


class TestCosineScan(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.C, self.m, self.n, self.s1 = 16, 256, 16, 8
        self.scan = CosineScan(self.C, self.m, self.n, self.s1)
        self.a = torch.randn(3, self.n, self.n)

    def test_shape_and_naive_convolution(self):
        r, aux = self.scan(self.a, return_aux=True)
        self.assertEqual(tuple(r.shape), (3, self.C, 31, 31))
        num = aux["num"]
        g = torch.Generator().manual_seed(0)
        for _ in range(3):
            b = int(torch.randint(0, 3, (1,), generator=g).item())
            c = int(torch.randint(0, self.C, (1,), generator=g).item())
            i = int(torch.randint(0, 31, (1,), generator=g).item())
            j = int(torch.randint(0, 31, (1,), generator=g).item())
            patch = self.scan.m1[
                c, i * self.s1:i * self.s1 + self.n, j * self.s1:j * self.s1 + self.n
            ]
            expected = (self.a[b] * patch).sum()
            got = num[b, c, i, j]
            self.assertLess(
                abs(float((got - expected).detach())), 1e-4,
                msg=f"scan mismatch at b={b} c={c} i={i} j={j}: {got} vs {expected}",
            )

    def test_cosine_denominator(self):
        _, aux = self.scan(self.a, return_aux=True)
        b, c, i, j = 1, 3, 7, 11
        patch = self.scan.m1[
            c, i * self.s1:i * self.s1 + self.n, j * self.s1:j * self.s1 + self.n
        ]
        expected = (self.a[b] * patch).sum() / (
            self.a[b].norm().clamp_min(1e-8) * patch.norm().clamp_min(1e-8)
        )
        self.assertLess(abs(float((aux["cos"][b, c, i, j] - expected).detach())), 1e-4)

    def test_s1_16_geometry(self):
        scan = CosineScan(16, 256, 16, 16)
        r, _ = scan(torch.randn(2, 16, 16))
        self.assertEqual(tuple(r.shape), (2, 16, 16, 16))

    def test_tau_initialisation(self):
        tau = self.scan.tau()
        self.assertTrue(torch.allclose(tau, torch.full_like(tau, 16.0), atol=1e-3))
        self.assertEqual(tuple(tau.shape), (16,))

    def test_geometry_assert(self):
        with self.assertRaises(AssertionError):
            CosineScan(16, 256, 16, 7)


if __name__ == "__main__":
    unittest.main()
