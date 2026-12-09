# -*- coding: utf-8 -*-
"""反馈梯度到底能传几个 token？

方法：把 Block 数设为 0（n_layer=0），此时模型里**唯一**连接不同 token 的通路
就是跨 token 反馈项（注意力不存在）。于是「位置 T-1 的损失对位置 T-1-d 的
token embedding 的梯度」严格等于「反馈链能否走 d 跳」。

预期：K=4 时链长上限 3；W 控制实际允许的跳数。
    W=0 -> 只有 d=0
    W=1 -> d<=1
    W=2 -> d<=2
    W=3 -> d<=3
    W=9 -> d<=3（架构上限，不是窗口上限）
"""
import torch
import torch.nn.functional as F

from model_matrix_loop import MatrixLoopConfig, MatrixLoopLM


def build(K, W, gamma=0.5):
    cfg = MatrixLoopConfig(
        vocab_size=64, block_size=8, d=8, r=2, n_layer=0, n_head=2,
        n_rounds=K, tie_embedding=False, row_base_std=0.0,
        feedback_window=W, extra_gamma_init=gamma,
        extra_lam_init=0.0, extra_eta_init=1.0, final_norm=False)
    return MatrixLoopLM(cfg)


@torch.no_grad()
def _noop():
    pass


def grad_profile(K, W, T=6):
    torch.manual_seed(0)
    m = build(K, W).train()
    idx = torch.arange(1, T + 1).unsqueeze(0)      # 每个位置一个唯一 token
    out = m(idx)
    target = torch.tensor([63])                    # 词表里没用到的 token
    loss = F.cross_entropy(out["logits"][0, T - 1].unsqueeze(0), target)
    m.zero_grad(set_to_none=True)
    loss.backward()
    g = m.wte.weight.grad
    prof = []
    for d in range(T):
        tok = idx[0, T - 1 - d].item()
        prof.append(g[tok].abs().sum().item())
    return prof


if __name__ == "__main__":
    print("K=4，n_layer=0（没有注意力，只有反馈通路）")
    print("行=W，列=距离 d（0=当前位置，3=往前三个 token）\n")
    header = "  W |" + "".join(f"   d={d}    " for d in range(6))
    print(header)
    for W in (0, 1, 2, 3, 9):
        prof = grad_profile(4, W)
        row = f"{W:3d} |" + "".join(f"{v:9.2e} " for v in prof)
        print(row)

    print("\nK=2/3 的上限验证（W=9，不截断）：")
    for K in (2, 3, 4):
        prof = grad_profile(K, 9)
        reach = max([d for d, v in enumerate(prof) if v > 1e-12] or [-1])
        print(f"  K={K}: 最远可达 d={reach}  ({'符合 K-1' if reach == K - 1 else '异常'})")
