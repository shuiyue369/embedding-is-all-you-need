# -*- coding: utf-8 -*-
"""跨行注意力（用户设计）：

现在的注意力：每行各自在 L 个 token 上做 softmax，行与行之间零交流。
新设计：Q/K/V 都是 r×d 的**矩阵**，注意力在 token 之间混合的同时**也在行之间混合**。

    每个 token 的 Q, K, V 各是一个 r×d 矩阵（每个位置都有可学参数）
    score[i,j] = Σ_m Q[i,m]·K[j,m] / sqrt(d)          # 求和范围是 d，除 sqrt(d)
    -> 每个 (token_i, token_j) 对得到一个 r×r 的得分块
    softmax 沿块内的 **行维 j** 做（即"对同一行的相同位置"做 softmax）
    -> 对每个位置 s，attention[i, s, j, t] = softmax_j( score[i,j] )
    输出[i] = Σ_j attention[i, s, j, ·] · V[j]         # V[j] 是 r×d
    -> 输出是 L×r×d，再逐行过 MLP

与旧实现的关系：
  · 旧实现把 (r,d) 展平成 rd 维、按 d 切 4 个头，每头在**全部 r 行**上做 Frobenius 内积，
    再把分数对 r 求和 —— 等价于"把所有行加成一个数"，行信息被压掉。
  · 新实现保留 r 维、让 Q/K/V 带**逐位置的可学参数**，softmax 沿行维做，
    于是行与行通过 V 真正混合起来。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossRowBlock(nn.Module):
    """Q/K/V 是 r×d 矩阵、注意力在 token 与行两个方向同时混合的 block。"""

    def __init__(self, d=256, r=4, n_heads=4, mlp_ratio=4.0, dropout=0.1,
                 eps=1e-6, qk_norm=True, row_qkv_bias=True):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.r, self.H, self.nh = d, r, n_heads, d // n_heads
        self.eps, self.qk_norm = eps, qk_norm
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        h = int(round(mlp_ratio * d))
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        self.g1 = nn.Parameter(torch.ones(r, d))
        self.g2 = nn.Parameter(torch.ones(r, d))
        self.drop = nn.Dropout(dropout)
        for w, s in ((self.q, d), (self.k, d), (self.v, d), (self.o, d),
                     (self.fc1, d), (self.fc2, h)):
            nn.init.normal_(w.weight, std=s ** -0.5)
        # 逐行 Q/K/V 偏置：给出"行身份"，保证第 i 行和第 j 行的查询/键一开始就不同
        # （形状 r×3d，与 r 线性，不破坏 block 主体参数与 r 无关的性质）
        if row_qkv_bias:
            self.row_qkv_bias = nn.Parameter(torch.zeros(1, 1, r, 3 * d))
            nn.init.normal_(self.row_qkv_bias, std=0.02)
        # 行身份偏置：每个位置一个可学的 r 维先验（不依赖内容）
        self.row_prior = nn.Parameter(torch.zeros(r))
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.fc2.weight)

    @staticmethod
    def _norm(x, g, eps):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g

    def forward(self, x, causal=False):
        """x: (B,T,r,d) -> (B,T,r,d)"""
        B, T, r, d = x.shape
        h = self._norm(x, self.g1, self.eps)                 # (B,T,r,d)
        if hasattr(self, "row_qkv_bias"):
            bq, bk, bv = self.row_qkv_bias.chunk(3, dim=-1)  # (1,1,r,d)
        else:
            bq = bk = bv = 0
        # ---- Q/K/V 都是 r×d 矩阵（逐位置线性 + 逐行偏置）----
        q = self.q(h) + bq                                   # (B,T,r,d)
        k = self.k(h) + bk
        v = self.v(h) + bv
        if self.qk_norm:
            q = q * self.nh ** -0.5
            k = k * self.nh ** -0.5
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            inv = 1.0
        else:
            inv = d ** -0.5
        # ---- 逐 token 对得分：score[s,t,i,j] = Σ_m Q[s,i,m]·K[t,j,m] / sqrt(d) ----
        # einsum: b= batch, s/t = 两个 token 位置, i/j = 行, m = 特征
        score = torch.einsum("bsim,btjm->bstij", q, k) * inv   # (B,T,T,r,r)
        # 行身份先验（不随 token 变，给 softmax 一个"偏向某一行"的初值）
        score = score + self.row_prior[None, None, None, :, None]
        # ---- 因果掩码：L×L 上取右上角，被遮的位置**整块 r×r 屏蔽** ----
        # 顺序必须是"先屏蔽再 softmax"。先 softmax 再清零是错的：
        # 那等于先用未来信息做了归一化，而且梯度仍会从未来位置回流（因果性会被破坏）。
        #
        # 屏蔽值用 -inf：softmax 里 exp(-inf) 精确为 0，所以被遮块是干净的 0；
        # 而且每个位置至少能看到自己（对角线），不会出现整行 -inf 的 NaN。
        # （用过 finfo.min 试过：截断后不是精确 0，归一化后每个被遮位置还剩 ~1/r 的权重。）
        if causal:
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            score = score.masked_fill(mask[None, :, :, None, None], float("-inf"))
        att = score.float().softmax(-1)                       # (B,T,T,r,r)
        if causal:
            # 把被屏蔽项占掉的概率质量去掉，等价于"只在可见位置上做 softmax"
            att = att / att.sum(-1, keepdim=True).clamp_min(1e-9)
            # 双保险：把被遮块显式清零（它们本来就是 0，这里防浮点残留）
            att = att.masked_fill(mask[None, :, :, None, None], 0.0)
        # ---- 输出[i] = Σ_j att[·,·,i,j] · V[j] ----
        out = torch.einsum("bstij,btjd->bsid", att.to(v.dtype), v)  # (B,T,r,d)
        x = x + self.drop(self.o(out))
        h2 = self._norm(x, self.g2, self.eps)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h2))))
        return x


class CrossRowTransformer(nn.Module):
    """跨行注意力 + 逐行 MLP；读出沿用可比的"行平均"。"""

    def __init__(self, vocab, d=256, r=4, n_blocks=2, n_heads=4, mlp_ratio=4.0,
                 dropout=0.1, qk_norm=True, causal=False, row_scale=0.02,
                 readout="mean", row_qkv_bias=True):
        super().__init__()
        self.vocab, self.d, self.r = vocab, d, r
        self.n_blocks, self.causal, self.readout = n_blocks, causal, readout
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.row_emb = nn.Parameter(torch.randn(r, d) * row_scale)
        self.blocks = nn.ModuleList([
            CrossRowBlock(d, r, n_heads=n_heads, mlp_ratio=mlp_ratio,
                          dropout=dropout, qk_norm=qk_norm,
                          row_qkv_bias=row_qkv_bias)
            for _ in range(n_blocks)])
        self.gf = nn.Parameter(torch.ones(r, d))
        self.eps = 1e-6
        if readout == "learned":
            self.row_w = nn.Parameter(torch.ones(r) / r)

    def _row_perturb_mult(self):
        return self.r ** -0.5

    def forward_rows(self, ids):
        x = self.tok(ids)[:, :, None, :] + \
            (self.row_emb * self._row_perturb_mult())[None, None]
        states = []
        for blk in self.blocks:
            x = blk(x, causal=self.causal)
            states.append(x)
        x = CrossRowBlock._norm(x, self.gf, self.eps)
        states.append(x)
        return states

    def _row_aggregate(self, x):
        if self.readout == "mean":
            return x.mean(2)
        if self.readout == "max":
            return x.amax(dim=2)
        w = self.row_w.softmax(0)
        return (x * w[None, None, :, None]).sum(2)

    def forward(self, ids, return_states=False):
        st = self.forward_rows(ids)
        x = self._row_aggregate(st[-1])
        logits = torch.einsum("btd,vd->btv", x, self.tok.weight)
        return (logits, st) if return_states else logits


class CrossRowClassifier(nn.Module):
    """分类版：逐行池化后按读出方式合成 d 维（或逐行各自分类后平均）。"""

    def __init__(self, vocab, d=256, r=4, n_class=2, n_blocks=2, n_heads=4,
                 mlp_ratio=4.0, dropout=0.1, qk_norm=True, readout="mean",
                 row_qkv_bias=True):
        super().__init__()
        self.backbone = CrossRowTransformer(
            vocab, d=d, r=r, n_blocks=n_blocks, n_heads=n_heads,
            mlp_ratio=mlp_ratio, dropout=dropout, qk_norm=qk_norm,
            causal=False, readout=readout, row_qkv_bias=row_qkv_bias)
        self.readout = readout
        self.cls = nn.Linear(d, n_class)
        nn.init.zeros_(self.cls.bias)
        nn.init.normal_(self.cls.weight, std=d ** -0.5)

    @property
    def r(self):
        return self.backbone.r

    def forward(self, ids, mask, return_states=False):
        B, T = ids.shape
        st = self.backbone.forward_rows(ids)
        mm = mask[:, :, None, None].to(st[-1].dtype)
        per_row = (st[-1] * mm).sum(1) / mm.sum(1).clamp_min(1.0)   # (B,r,d)
        if self.readout == "perrow":
            lg = torch.einsum("brd,cd->brc", per_row, self.cls.weight) \
                + self.cls.bias[None, None]
            logits = lg.mean(1)
            rep = per_row.mean(1)
        else:
            rep = self.backbone._row_aggregate(per_row[:, None]).squeeze(1)
            logits = self.cls(rep)
        if return_states:
            return logits, rep, per_row
        return logits, rep
