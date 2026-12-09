# 6 层 / d=384（"加强配置"），每个参数 = 2x2 矩阵（约 43.0M 参数）
# 4GB 显存建议 batch 16 x 4 累积；如 OOM 把 batch 降到 8、累积升到 8。
# 配方对齐 nanoGPT shakespeare_char（dropout 0.2, lr 1e-3, 5000 步, beta2 0.99）。
CONFIG = dict(
    out_dir="runs/matrix_6l384",
    n_layer=6, n_head=6, n_embd=384, block_size=256,
    dropout=0.2,
    matrix=True, init="iid", init_std=0.02, readout_scale="sqrt_d",
    batch_size=16, grad_accum=4,
    max_iters=5000, eval_interval=250, eval_iters=50,
    lr=1e-3, min_lr=1e-4, warmup_iters=200,
    weight_decay=0.1, beta1=0.9, beta2=0.99,
    grad_clip=1.0, seed=1337,
)
