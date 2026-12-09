# -*- coding: utf-8 -*-
"""验证「反馈梯度窗口 W」在不同 K 下是否真的产生差异。

用途：规范 §11 的 A/B/C 三组实验里，B 保留最近 1 个 token 的反馈梯度、C 保留 3 个。
在本实现的「每轮整段并行」展开下，反馈链每轮只前进 1 个 token，所以：

    K=2 时链长最大 1  ->  W=1 与 W=3 完全相同（B 组 = C 组）
    K>=3 时 W=1 开始切断第 2、3 轮的反馈 -> 两组才不同
    W=3 本身要到 K>=5 才真正截断

运行：python probe_window.py
"""
import torch

from model_matrix_loop import MatrixLoopConfig, MatrixLoopLM


def flat_grads(K: int, W: int, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    cfg = MatrixLoopConfig(vocab_size=97, block_size=32, d=32, r=4,
                           n_layer=2, n_head=4, n_rounds=K)
    m = MatrixLoopLM(cfg)
    with torch.no_grad():
        m.gamma_extra.fill_(0.5)
        m.eta_extra.fill_(0.5)
        m.lam_extra.fill_(0.5)
    idx = torch.randint(0, 97, (2, 8))
    out = m(idx, targets=idx, feedback_window=W)
    out["loss"].backward()
    return torch.cat([p.grad.reshape(-1) for p in m.parameters() if p.grad is not None])


if __name__ == "__main__":
    for K in (2, 3, 4, 5, 6):
        g1, g3 = flat_grads(K, 1), flat_grads(K, 3)
        print(f"K={K}: W=1 vs W=3 identical={torch.equal(g1, g3)}  "
              f"max|diff|={(g1 - g3).abs().max().item():.3e}")
