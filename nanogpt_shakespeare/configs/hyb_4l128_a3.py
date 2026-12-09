# -*- coding: utf-8 -*-
# 4L d=128, attention in layers 1-3; layer 4 is residual MLP-only (4d)
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = dict(
    out_dir=os.path.join(BASE, "runs", "hyb_4l128_a3"),
    n_layer=4, n_head=4, n_embd=128, attn_layers=3,
    mlp_only_mult=4, mlp_only_depth=1,
    block_size=256, dropout=0.0,
    batch_size=64, grad_accum=1,
    max_iters=3000, eval_interval=250, eval_iters=100,
    lr=1e-3, min_lr=1e-4, warmup_iters=100,
    weight_decay=0.1, seed=1337,
)
