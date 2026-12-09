# -*- coding: utf-8 -*-
# 12L, d=256, 8 heads, attention ONLY in first 4 layers; last 8 are residual MLP-only (~7.4M params)
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = dict(
    out_dir=os.path.join(BASE, "runs", "hyb_12l256"),
    n_layer=12, n_head=8, n_embd=256, attn_layers=4,
    block_size=256, dropout=0.0,
    batch_size=64, grad_accum=1,
    max_iters=3000, eval_interval=250, eval_iters=100,
    lr=1e-3, min_lr=1e-4, warmup_iters=100,
    weight_decay=0.1, seed=1337,
)
