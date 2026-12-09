# -*- coding: utf-8 -*-
"""玩具模型诊断：表征是否退化 / MLP 权重秩 / 注意力是否健康"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = r"C:\Users\34318\Desktop\embedding is all you need\matrix_param_study\data\tinyshakespeare\input.txt"


def eff_rank(W):
    """参与率有效秩：exp(熵(归一化奇异值))"""
    W = W.detach().float()
    s = torch.linalg.svdvals(W)
    s = s[s > 1e-12]
    p = s / s.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def spec_cosine(W):
    """奇异值谱的平坦度：最大奇异值 / 中位奇异值"""
    s = torch.linalg.svdvals(W.detach().float())
    return float(s[0] / s.median())


@torch.no_grad()
def diag(m, ids, V, tag):
    m.eval()
    acts = []
    hooks = []
    for b in m.blocks:
        hooks.append(b.register_forward_hook(lambda mod, i, o: acts.append(o)))
    lg = m(ids)
    for hk in hooks:
        hk.remove()

    # 1) 表征：把每层输出摊平成 (tokens, dim)，看有效秩与跨 token 余弦
    print(f"\n  【{tag}】")
    for li, a in enumerate(acts):
        if a.dim() == 3:            # (B,T,d) 单流
            X = a.reshape(-1, a.size(-1))
        else:                        # (B,S,T,d) 多流
            X = a.permute(0, 2, 1, 3).reshape(-1, a.size(1) * a.size(-1))
        X = X - X.mean(0, keepdim=True)
        r = eff_rank(X)
        Xn = F.normalize(X, dim=-1)
        C = Xn @ Xn.T
        n = C.size(0)
        off = (C.sum() - C.diag().sum()) / (n * n - n)
        print(f"    层{li}: 有效秩 {r:6.2f} / {X.size(1):<4}  跨token余弦 {off:+.4f}")

    # 2) MLP 权重秩
    print(f"    MLP 权重：", end="")
    for li, b in enumerate(m.blocks):
        mlp = b.mlp if hasattr(b, "mlp") else b
        G = mlp.gate_proj.weight if hasattr(mlp, "gate_proj") else mlp[0].gate_proj.weight
        U = mlp.up_proj.weight if hasattr(mlp, "up_proj") else mlp[0].up_proj.weight
        D = mlp.down_proj.weight if hasattr(mlp, "down_proj") else mlp[0].down_proj.weight
        print(f" L{li}[gate {eff_rank(G):5.1f} up {eff_rank(U):5.1f} down {eff_rank(D):5.1f}]",
              end="")
    print()

    # 3) 注意力健康度
    b0 = m.blocks[0]
    h = b0.n1(acts[0])
    if h.dim() == 3:
        h = h[:, None]
    S = h.size(1)
    wq = b0.wq if isinstance(b0.wq, torch.nn.ModuleList) else None
    if wq is not None:
        q = torch.stack([b0.wq[s](h[:, s]) for s in range(S)], 1)
        k = torch.stack([b0.wk[s](h[:, s]) for s in range(S)], 1)
    else:
        q = b0.wq(h)
        k = b0.wk(h)
    Bn, Sn, Tn, d = q.shape
    H = getattr(b0, "H", 4)
    hd = d // H
    q = q.view(Bn, Sn, Tn, H, hd)
    k = k.view(Bn, Sn, Tn, H, hd)

    # 时间轴注意力（每段独立）
    qt = q.permute(0, 1, 3, 2, 4)
    kt = k.permute(0, 1, 3, 2, 4)
    s = (qt @ kt.transpose(-1, -2)) / math.sqrt(hd)
    mask = torch.triu(torch.ones(Tn, Tn, device=s.device), diagonal=1).bool()
    s = s.masked_fill(mask, float("-inf"))
    a = s.softmax(-1)
    ent = -(a.clamp_min(1e-9) * a.clamp_min(1e-9).log()).sum(-1).mean()
    print(f"    时间注意力: 熵 {ent:.2f} nats (上限 ln{Tn}={math.log(Tn):.2f})  "
          f"最大权重 {a.max():.3f}  对角线占比 {a.diagonal(dim1=-2, dim2=-1).mean():.3f}")

    # token 内注意力（四段互相看）
    qs = q.permute(0, 2, 3, 1, 4)
    ks = k.permute(0, 2, 3, 1, 4)
    s2 = (qs @ ks.transpose(-1, -2)) / math.sqrt(hd)
    a2 = s2.softmax(-1)
    ent2 = -(a2.clamp_min(1e-9) * a2.clamp_min(1e-9).log()).sum(-1).mean()
    A = a2.mean(dim=(0, 1, 2))
    print(f"    token内注意力: 熵 {ent2:.2f} nats (上限 ln{S}={math.log(S):.2f})  "
          f"最大权重 {a2.max():.3f}  平均矩阵:\n{A.cpu().numpy().round(3)}")
    m.train()


if __name__ == "__main__":
    from sparsewidth_toy import SparseWidthToy
    from fair_stream_vs_single import SingleStreamLM

    txt = open(DATA, encoding="utf-8").read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    V = len(chars)
    ids_all = np.array([stoi[c] for c in txt], dtype=np.int64)
    n = int(len(ids_all) * 0.9)
    tr, va = ids_all[:n], ids_all[n:]
    T, B, L, steps, lr, dev = 128, 16, 4, 800, 3e-3, "cuda"

    def train(build):
        torch.manual_seed(0)
        m = build().to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
        rng = np.random.default_rng(0)
        for s in range(steps):
            i = rng.integers(0, len(tr) - T - 1, size=B)
            b = torch.as_tensor(np.stack([tr[j:j + T + 1] for j in i])).long().to(dev)
            loss = F.cross_entropy(m(b[:, :-1]).reshape(-1, V), b[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sch.step()
        return m

    ev = torch.as_tensor(np.stack([va[i:i + 33] for i in range(0, 66, 33)])).long().cuda()

    print("  === 训练三个模型并诊断 ===")
    m0 = train(lambda: SingleStreamLM(V, d=128, n_blocks=L, n_head=4, ctx=T))
    diag(m0, ev, V, "单流基线")
    m1 = train(lambda: SparseWidthToy(V, d=128, S=4, n_blocks=L, n_head=4, ctx=T, token_attn=False))
    diag(m1, ev, V, "稀疏宽度（无 token 注意力）")
    m2 = train(lambda: SparseWidthToy(V, d=128, S=4, n_blocks=L, n_head=4, ctx=T, token_attn=True))
    diag(m2, ev, V, "稀疏宽度（+ token 内注意力）")
