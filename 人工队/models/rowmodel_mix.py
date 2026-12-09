# -*- coding: utf-8 -*-
"""给"行与行之间"加交流算子（row mixing）的模型。

动机（来自实测）：现在每个 block 里，Q/K/V/O 与 MLP 都是**逐行独立、行间共享权重**，
没有任何算子把 r 维当维度用。结果 4 block 下第 0 层的行有效秩就已经是 1.02（上限 4），
整个网络退化成一个 d 维模型，r 行白白占着激活。

严格说，行混合算子 M: (B,T,r,d)->(B,T,r,d) 写成 x'[i] = Σ_j m[i,j]·x[j]：
  · m 对角        -> 逐行独立（现状），行不交流
  · m 全同        -> 所有行变成同一个向量（最强塌缩）
  · m 依赖 (i,j) 且非对角 -> 行真的交流   <- 我们需要的

本文件实现四种（都用"加回残差"的形式，保证不破坏原有通路）：

  none     : 不做任何混合（基线）
  linear   : x' = x + M·x，M 是 r×r 可学矩阵            (r² 参数/层)
  lowrank  : x' = x + (x·U)·V，U:(r→k) V:(k→r)          (2·r·k 参数/层)
  hyper    : 先跨行平均得 d 维 -> MLP(d→h→r) -> 得到 r 个"行修正系数"
             -> x'[i] = x[i] + a[i]·g，g 是同一 MLP 产出的 d 维向量
             (d·h + h·r + h·d 参数/层，与 r 近似线性)
             —— 这是"非线性的行间变换"：行 i 拿到的修正量取决于**所有行**的平均，
                而它加回哪一行由 i 自己决定。

注意：`linear`/`lowrank`/`hyper` 都**不改变**"每个 block 的主体参数与 r 无关"这个性质，
它们只额外加 O(r²) 或 O(r·d) 量级的参数（相对 12d² 的 block 是零头）。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rowmodel import RowBlock
from rowmodel_pg import RowTransformerPG


class RowMix(nn.Module):
    """行混合算子。输入输出都是 (B,T,r,d)。"""

    def __init__(self, kind, r, d, rank=2, hidden=64):
        super().__init__()
        self.kind, self.r, self.d = kind, r, d
        if kind == "none":
            return
        if kind == "linear":
            # 一个 r×r 矩阵，作用于"行"这个维度（共享同一个矩阵给所有 token）
            self.M = nn.Parameter(torch.zeros(r, r))
            nn.init.normal_(self.M, std=0.02)
        elif kind == "lowrank":
            self.U = nn.Linear(r, rank, bias=False)
            self.V = nn.Linear(rank, r, bias=False)
            nn.init.normal_(self.U.weight, std=r ** -0.5)
            nn.init.zeros_(self.V.weight)
        elif kind == "hyper":
            self.pool = nn.Linear(d, hidden)
            self.to_vec = nn.Linear(hidden, d, bias=False)
            self.to_coef = nn.Linear(hidden, r, bias=False)
            nn.init.normal_(self.pool.weight, std=d ** -0.5)
            nn.init.zeros_(self.pool.bias)
            nn.init.zeros_(self.to_vec.weight)
            nn.init.zeros_(self.to_coef.weight)
        elif kind == "rowmix3d":
            # 一个"三维参数张量" B: (r, r, d)，直接把一片 r×d 语义矩阵线性变换成另一片：
            #     y[i,m] = Σ_j B[i,j,m] · x[j,m]
            # 注意 B[i,j,m] 允许随 m（特征维）变化，所以它比线性版 A（B 沿 m 恒定，只有 r² 个参数）
            # 表达力强得多 —— 它同时是"跨行混合"和"逐通道混合"。
            # 但**如果只有这一层线性（不加激活）**，它对 m 是逐点独立的，
            # 于是仍然等价于"先跨行聚合、再过一层逐点线性"，mean-pool 依旧能吸收掉。
            # 所以这个算子后面必须跟激活 -> 见下。
            self.B = nn.Parameter(torch.zeros(r, r, d))
            nn.init.normal_(self.B, std=0.02)
            self.act = nn.GELU()
        elif kind == "rowmix3d_linear":
            # 同上，但**不加激活**（用于证明：只加线性三维变换不算数）
            self.B = nn.Parameter(torch.zeros(r, r, d))
            nn.init.normal_(self.B, std=0.02)
        elif kind == "bn3d":
            # 三维张量的退化版：B[i,j,m] = b[i,m]·δ_ij
            # 即"逐行逐通道的一次仿射 + 激活"，r·d 个参数（最便宜的、能打破行对称的写法）。
            # 它作为对照回答"到底是跨行混合有用，还是只要有个非线性的逐行变换就够了"。
            self.b = nn.Parameter(torch.zeros(r, d))
            self.act = nn.GELU()
        else:
            raise ValueError(kind)

    def forward(self, x):
        """x: (B,T,r,d) -> (B,T,r,d)"""
        if self.kind == "none":
            return x
        if self.kind == "linear":
            # (B,T,r,d) x (r,r) -> 对行做线性组合
            return x + torch.einsum("ij,btjd->btid", self.M, x)
        if self.kind == "lowrank":
            # 先把行压到 k 维，再升回 r 维（k<r 时是低秩混合）
            z = self.U(x.transpose(-1, -2)).transpose(-1, -2)      # (B,T,k,d)?
            # 注意：U 作用在 r 维上，所以要把 r 放到最后一维
            z = self.U(x.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)  # (B,T,k,d)
            z = self.V(z.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)  # (B,T,r,d)
            return x + z
        if self.kind == "rowmix3d":
            # y[i,m] = act( Σ_j B[i,j,m]·x[j,m] )
            y = torch.einsum("btjd,ijd->btid", x, self.B)
            return x + self.act(y)
        if self.kind == "rowmix3d_linear":
            y = torch.einsum("btjd,ijd->btid", x, self.B)
            return x + y
        if self.kind == "bn3d":
            return x + self.act(self.b[None, None])
        if self.kind == "hyper":
            # 跨行平均 -> d 维 -> 同时产出 (a) 一个 d 维修正向量 (b) r 个行系数
            m = x.mean(2)                                   # (B,T,d)
            h = F.gelu(self.pool(m))
            g = self.to_vec(h)                              # (B,T,d)
            a = self.to_coef(h)                             # (B,T,r)
            return x + a[..., None] * g[:, :, None, :]
        raise ValueError(self.kind)


class RowTransformerMix(RowTransformerPG):
    """在每两个 block 之间插入一个行混合算子。"""

    def __init__(self, *a, row_mix="none", mix_rank=2, mix_hidden=64, **kw):
        super().__init__(*a, **kw)
        self.row_mix = row_mix
        if row_mix != "none":
            # 每个 block 之后一个（最后一个 block 之后也要，因为读出前需要）
            self.mixers = nn.ModuleList([
                RowMix(row_mix, self.r, self.d, rank=mix_rank, hidden=mix_hidden)
                for _ in range(self.n_blocks)])

    def forward_rows(self, ids):
        x = self.tok(ids)[:, :, None, :] + \
            (self.row_emb * self._row_perturb_mult())[None, None]
        states = []
        for bi, blk in enumerate(self.blocks):
            # ---- 原来的 block（逐行独立）----
            B, T, r, d = x.shape
            if self.per_row_gain:
                h = self._norm(x, blk.g1)
            else:
                h = RowBlock._rms(x, blk.g1, blk.eps)
            bq, bk, bv = blk.row_qkv_bias.chunk(3, dim=-1)
            sh = (B, T, r, blk.H, blk.nh)
            q = (blk.q(h) + bq).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
            k = (blk.k(h) + bk).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
            v = (blk.v(h) + bv).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
            if blk.qk_norm:
                q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            att = torch.matmul(q, k.transpose(-1, -2)) * blk.nh ** -0.5
            if self.causal:
                m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ids.device), 1)
                att = att.masked_fill(m, float("-inf"))
            att = att.float().softmax(-1)
            ctx = torch.matmul(att.to(v.dtype), v)
            ctx = ctx.reshape(B, r, blk.H, T, blk.nh).permute(0, 3, 1, 2, 4).reshape(B, T, r, d)
            x = x + blk.drop(blk.o(ctx))
            if self.per_row_gain:
                h2 = self._norm(x, blk.g2)
            else:
                h2 = RowBlock._rms(x, blk.g2, blk.eps)
            x = x + blk.drop(blk.fc2(F.gelu(blk.fc1(h2))))
            # ---- 新增：行与行交流 ----
            if self.row_mix != "none":
                x = x + self.mixers[bi](x)
            states.append(x)
        x = self._norm(x, self.gf) if self.per_row_gain else \
            RowBlock._rms(x, self.gf, self.eps)
        states.append(x)
        return states
