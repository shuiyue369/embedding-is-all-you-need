import unittest

import torch

from config import Config
from model import ConvMemoryLM


class TestModel(unittest.TestCase):
    def test_parameter_count_and_table(self):
        cfg = Config()
        model = ConvMemoryLM(cfg)
        total = model.total_parameters()
        self.assertEqual(total, 1_602_273)
        self.assertEqual(model.m1().numel(), 1_048_576)
        table = model.parameter_table()
        self.assertEqual(sum(v for _, v in table), total)
        self.assertAlmostEqual(model.m1().numel() / total, 0.6544, places=3)

    def test_causality(self):
        torch.manual_seed(1)
        cfg = Config(B=2, T=8)
        model = ConvMemoryLM(cfg).eval()
        ids = torch.randint(0, cfg.V, (2, 8))
        ids2 = ids.clone()
        ids2[:, 5] = (ids2[:, 5] + 1) % cfg.V
        with torch.no_grad():
            logits1, _ = model(ids)
            logits2, _ = model(ids2)
        past_diff = (logits1[:, :5] - logits2[:, :5]).abs().max().item()
        future_diff = (logits1[:, 5:] - logits2[:, 5:]).abs().max().item()
        self.assertLess(past_diff, 1e-6, f"causal leak: past_diff={past_diff}")
        self.assertGreater(future_diff, 1e-6)

    def test_w_out_is_scaled_identity(self):
        cfg = Config()
        model = ConvMemoryLM(cfg)
        w = model.blocks[0].memory.w_out.weight
        self.assertTrue(torch.allclose(w, 0.1 * torch.eye(cfg.d_model), atol=1e-7))

    def test_b1_scan_activation(self):
        cfg = Config(scan_output_activation="gelu", B=2, T=8)
        model = ConvMemoryLM(cfg).eval()
        ids = torch.randint(0, cfg.V, (2, 8))
        with torch.no_grad():
            logits, loss = model(ids, ids)
        self.assertEqual(tuple(logits.shape), (2, 8, cfg.V))
        self.assertIsNotNone(loss)

    def test_b5b_geometry_and_params(self):
        cfg = Config(C=56, m=136, s1=8, B=2, T=64)
        self.assertEqual(cfg.f, 16)
        model = ConvMemoryLM(cfg)
        self.assertEqual(model.m1().numel(), 1_035_776)
        self.assertEqual(model.total_parameters(), 1_593_865)
        ids = torch.randint(0, cfg.V, (2, 64))
        with torch.no_grad():
            logits, loss = model(ids, ids)
        self.assertEqual(tuple(logits.shape), (2, 64, cfg.V))
        self.assertIsNotNone(loss)

    def test_ffn_control_runs(self):
        cfg = Config(B=2, T=8, memory_type="ffn", ffn_hidden=32)
        model = ConvMemoryLM(cfg).eval()
        ids = torch.randint(0, cfg.V, (2, 8))
        with torch.no_grad():
            logits, loss = model(ids, ids)
        self.assertEqual(tuple(logits.shape), (2, 8, cfg.V))
        self.assertIsNotNone(loss)

    def test_gate_and_tau(self):
        cfg = Config()
        model = ConvMemoryLM(cfg)
        self.assertAlmostEqual(float(model.gate().detach()), 0.1, places=6)
        tau = model.scan_module().tau()
        self.assertTrue(torch.allclose(tau, torch.full_like(tau, 16.0), atol=1e-3))


if __name__ == "__main__":
    unittest.main()
