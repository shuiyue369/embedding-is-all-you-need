# -*- coding: utf-8 -*-
"""Print parameter counts / layer composition for candidate architectures (CPU only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from model import GPT, GPTConfig

CASES = [
    ("4L d=128 h=4  (nanoGPT toy baseline)", 4, 4, 128, 4),
    ("12L d=256 h=8 all-attn", 12, 8, 256, 12),
    ("12L d=256 h=8 attn[0:4] + 8 MLP-only", 12, 8, 256, 4),
    ("12L d=256 h=8 attn[0:2] + 10 MLP-only", 12, 8, 256, 2),
    ("12L d=256 h=8 attn[0:0] pure MLP", 12, 8, 256, 0),
    ("12L d=288 h=8 all-attn", 12, 8, 288, 12),
    ("12L d=384 h=8 all-attn", 12, 8, 384, 12),
    ("12L d=384 h=8 attn[0:4] + 8 MLP-only", 12, 8, 384, 4),
    ("6L d=384 h=6 all-attn (nanoGPT char)", 6, 6, 384, 6),
]

print("%-42s %10s %10s %8s %7s" % ("case", "params", "attn_p", "mlp_p", "GB*"))
print("-" * 82)
for name, nl, nh, ne, na in CASES:
    cfg = GPTConfig(block_size=256, vocab_size=65, n_layer=nl, n_head=nh, n_embd=ne, attn_layers=na)
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m = GPT(cfg)
    b = m.param_breakdown()
    tot = m.num_parameters()
    print("%-42s %10d %10d %9d %7s" % (name, tot, b["attn"], b["mlp"], "-"))
    del m
