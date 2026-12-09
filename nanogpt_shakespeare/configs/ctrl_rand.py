# -*- coding: utf-8 -*-
# 4.1 attention self-observation: ctrl_rand
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = dict(
    out_dir=os.path.join(BASE, "runs", "ctrl_rand_s1337"),
    n_layer=4, n_head=4, n_embd=128, attn_layers=4,
    block_size=256, dropout=0.0,
    batch_size=64, grad_accum=1,
    max_iters=3000, eval_interval=500, eval_iters=20,
    lr=1e-3, min_lr=1e-4, warmup_iters=100,
    weight_decay=0.1, seed=1337,
    self_obs="ctrl_rand",
    so_stats_bf16=True, so_detach_stats=True,
)