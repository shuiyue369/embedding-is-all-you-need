# 6 层 / d=384 标量基线（约 10.75M 参数），对齐 nanoGPT shakespeare_char 配方（1.4697 附近）
CONFIG = dict(
    out_dir="runs/scalar_6l384",
    n_layer=6, n_head=6, n_embd=384, block_size=256,
    dropout=0.2,
    matrix=False, init_std=0.02,
    batch_size=32, grad_accum=2,
    max_iters=5000, eval_interval=250, eval_iters=50,
    lr=1e-3, min_lr=1e-4, warmup_iters=200,
    weight_decay=0.1, beta1=0.9, beta2=0.99,
    grad_clip=1.0, seed=1337,
)
