# -*- coding: utf-8 -*-
# 4L d=128, attn only layer 1; 3 MLP-only blocks each stack 2 residual MLPs of hidden 3d (384) -> same params, deeper
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = dict(
    out_dir=os.path.join(BASE, "runs", "hyb_4l128_a1_deep"),
    n_layer=4, n_head=4, n_embd=128, attn_layers=1,
    mlp_only_mult=3, mlp_only_depth=2,
    block_size=256, dropout=0.0,
    batch_size=64, grad_accum=1,
    max_iters=3000, eval_interval=250, eval_iters=100,
    lr=1e-3, min_lr=1e-4, warmup_iters=100,
    weight_decay=0.1, seed=1337,
)
