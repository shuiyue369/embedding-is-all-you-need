import unittest

from config import Config
from model import ConvMemoryLM
from train import build_param_groups, lr_at


class TestParamGroups(unittest.TestCase):
    def test_baseline_grouping(self):
        cfg = Config()
        model = ConvMemoryLM(cfg)
        groups, names = build_param_groups(model, cfg)
        self.assertIn("blocks.0.memory.scan.m1", names["m1"])
        self.assertIn("token_emb.weight", names["no_decay"])
        self.assertIn("pos_emb.weight", names["no_decay"])
        self.assertIn("blocks.0.memory.scan.theta", names["no_decay"])
        self.assertIn("blocks.0.memory.gate", names["no_decay"])
        self.assertIn("blocks.0.memory.w_out.weight", names["decay"])
        self.assertIn("blocks.0.attn.q_proj.weight", names["decay"])
        self.assertIn("blocks.0.memory.processor.head_pw.weight", names["decay"])
        self.assertIn("blocks.0.memory.processor.stem.1.weight", names["no_decay"])
        self.assertIn("blocks.0.memory.processor.stem.1.bias", names["no_decay"])
        for g in groups:
            if g["name"] == "m1":
                self.assertEqual(g["weight_decay"], 0.0)
            elif g["name"] == "no_decay":
                self.assertEqual(g["weight_decay"], 0.0)
            else:
                self.assertAlmostEqual(g["weight_decay"], 0.1)

    def test_frozen_m1_omitted(self):
        cfg = Config(freeze_m1=True)
        model = ConvMemoryLM(cfg)
        groups, names = build_param_groups(model, cfg)
        self.assertNotIn("m1", names)
        self.assertNotIn(
            "blocks.0.memory.scan.m1",
            [n for v in names.values() for n in v],
        )

    def test_b2_lr_multiplier(self):
        cfg = Config(lr_mem_multiplier=3.0)
        model = ConvMemoryLM(cfg)
        groups, names = build_param_groups(model, cfg)
        by_name = {g["name"]: g for g in groups}
        self.assertEqual(by_name["m1"]["lr_mult"], 3.0)
        self.assertEqual(by_name["decay"]["lr_mult"], 1.0)
        self.assertEqual(by_name["no_decay"]["lr_mult"], 1.0)

    def test_lr_schedule(self):
        cfg = Config()
        self.assertAlmostEqual(lr_at(0, cfg), cfg.lr / cfg.warmup_steps)
        self.assertAlmostEqual(lr_at(cfg.warmup_steps - 1, cfg), cfg.lr)
        self.assertAlmostEqual(lr_at(cfg.max_steps, cfg), cfg.min_lr)


if __name__ == "__main__":
    unittest.main()
