# 4 层 / d=128 标量基线（约 0.83M 参数），复现社区 ~1.72 的 3000 步基线
CONFIG = dict(
    out_dir="runs/scalar_4l128",
    n_layer=4, n_head=4, n_embd=128, block_size=256,
    dropout=0.0,
    matrix=False, init_std=0.02,
    batch_size=64, grad_accum=1,
    max_iters=3000, eval_interval=250, eval_iters=100,
    lr=1e-3, min_lr=1e-4, warmup_iters=100,
    weight_decay=0.1, beta1=0.9, beta2=0.99,
    grad_clip=1.0, seed=1337,
)
