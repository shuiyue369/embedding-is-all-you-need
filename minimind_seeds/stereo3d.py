# -*- coding: utf-8 -*-
"""立体 Transformer（3D）小实验

每个环节多一维：
  状态      (B,T,d)  →  (B,T,r,d)          语义矩阵
  注意力    单图      →  r² 张多维注意力图
  MLP       d→4d→d    →  3D 算子：**按输出通道**做行混合 + 通道投影
                          （现有 Bp 是按输入通道混行，二者不同）
  读出      残差读出   →  每行各自与词表求内积，再平均（无门控）

只验证一件事：能不能收敛。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


class RMS(nn.Module):
    def __init__(self, shape, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(*shape))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


class MultiDimAttn(nn.Module):
    """r² 张图：查询行 i × 键行 j，softmax 沿 token 轴，对 j 求和 ÷r。"""

    def __init__(self, d, r, n_head=4):
        super().__init__()
        self.d, self.r, self.h, self.hd = d, r, n_head, d // n_head
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.wo.weight)
        self.bq = nn.Parameter(torch.zeros(r, d))
        self.bk = nn.Parameter(torch.zeros(r, d))
        self.bv = nn.Parameter(torch.zeros(r, d))

    def forward(self, x):
        B, T, r, d = x.shape
        H, hd = self.h, self.hd
        q = (self.wq(x) + self.bq).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
        k = (self.wk(x) + self.bk).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
        v = (self.wv(x) + self.bv).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
        kf = k.reshape(B * H, r, T, hd)
        vf = v.reshape(B * H, r, T, hd)
        outs = []
        for i in range(r):
            qi = q[:, :, i].reshape(B * H, 1, T, hd).expand(B * H, r, T, hd).contiguous()
            oi = F.scaled_dot_product_attention(qi, kf, vf, is_causal=True, scale=hd ** -0.5)
            outs.append(oi.sum(1).reshape(B, H, T, hd))
        o = torch.stack(outs, 2).permute(0, 3, 2, 1, 4).reshape(B, T, r, d)
        return self.wo(o / r)


class MLP3D(nn.Module):
    """3D 算子：按输出通道做行混合，再逐行投影通道。

        h[b,t,i,e] = Σ_j A[e,i,j] · y[b,t,j,e_in?]
    这里 A 的索引是 **(输出通道 e, 行 i, 行 j)** —— 每个输出通道有自己的 r×r 混合矩阵。
    现有 Bp 的形状是 (行 i, 行 j, 输入通道 d)，两者是不同的参数化。
    """

    def __init__(self, d, r, inter_mult=4):
        super().__init__()
        self.d, self.r = d, r
        inter = d * inter_mult
        self.A = nn.Parameter(torch.zeros(inter, r, r))
        with torch.no_grad():
            for i in range(r):
                self.A[:, i, i] = 1.0
        self.w1 = nn.Linear(d, inter, bias=False)
        self.b1 = nn.Parameter(torch.zeros(r, inter))
        self.w2 = nn.Linear(inter, d, bias=False)
        self.b2 = nn.Parameter(torch.zeros(r, d))
        nn.init.zeros_(self.w2.weight)

    def forward(self, x):
        # 1) 通道投影（行共享）：(B,T,r,d) → (B,T,r,inter)
        u = self.w1(x) + self.b1
        # 2) 按输出通道混行：h[b,t,i,e] = Σ_j A[e,i,j] · u[b,t,j,e]
        y = torch.einsum("btje,eij->btie", u, self.A)
        # 3) 激活 + 投影回 d
        return self.w2(F.silu(y)) + self.b2


class Block3D(nn.Module):
    def __init__(self, d, r, n_head=4):
        super().__init__()
        self.n1 = RMS((r, d))
        self.attn = MultiDimAttn(d, r, n_head)
        self.n2 = RMS((r, d))
        self.mlp = MLP3D(d, r)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


class StereoLM(nn.Module):
    def __init__(self, vocab, d=128, r=4, n_blocks=4, n_head=4, ctx=128):
        super().__init__()
        self.vocab, self.d, self.r = vocab, d, r
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        self.row = nn.Parameter(torch.randn(r, d) * 0.02)
        self.wpe = nn.Embedding(ctx, d)
        nn.init.normal_(self.wpe.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([Block3D(d, r, n_head) for _ in range(n_blocks)])
        self.nf = RMS((r, d))

    def forward(self, ids):
        B, T = ids.shape
        h = self.tok(ids) + self.wpe(torch.arange(T, device=ids.device))[None]
        x = h[:, :, None, :] + self.row[None, None]        # (B,T,r,d)
        for b in self.blocks:
            x = b(x)
        s = self.nf(x)                                     # (B,T,r,d)
        E = self.tok.weight                                # (V,d)
        lg = torch.einsum("btrd,vd->btrv", s, E)           # 每行各自内积
        return lg.mean(2)                                  # 直接平均，无残差读出

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
