# -*- coding: utf-8 -*-
"""按用户最终澄清的口径实现跨行注意力：

  一行 L 个 r×r 的矩阵（每个 token 对一个 r×r 块）
  对每个块的 (i,j) 位置，把这 **L 个得分**做 softmax（沿 t/L 维）
  -> 出来还是 r×r 矩阵（每个位置一条长度 L 的分布）
  再乘 V（r×d）-> L×r×d

与"在 j 维上 softmax"的区别：
  · j 维 softmax：每个 (s,t,i) 一条长度 r 的分布，和=1；对 t 不归一化
  · L 维 softmax（本文件）：每个 (s,i,j) 一条长度 L 的分布，和=1；沿 t 归一化
  后者在 r=1 时**严格退化成标准注意力**（j 维只有 1 个位置，i 也只有 1 个）。
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_v2 import make_norm  # noqa


class BlockL(nn.Module):
    """跨行注意力（L 维 softmax）+ 逐行 MLP + 残差 + 逐行归一化。"""

    def __init__(self, d=256, r=4, n_heads=4, mlp_ratio=4.0, dropout=0.1,
                 eps=1e-6, qk_norm=False, mlp="base", norm="row"):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.r, self.H, self.nh = d, r, n_heads, d // n_heads
        self.eps, self.qk_norm = eps, qk_norm
        self.mlp_kind = mlp
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        for w in (self.q, self.k, self.v, self.o):
            nn.init.normal_(w.weight, std=d ** -0.5)
        nn.init.zeros_(self.o.weight)
        # 逐行 QKV 偏置：给每一行自己的身份（形状 r×3d，与 r 线性）
        self.row_qkv_bias = nn.Parameter(torch.zeros(1, r, 3 * d))
        nn.init.normal_(self.row_qkv_bias, std=0.02)
        h = int(round(mlp_ratio * d))
        if mlp in ("3d", "3dlin"):
            self.B = nn.Parameter(torch.zeros(r, r, d))
            nn.init.normal_(self.B, std=0.02)
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        nn.init.normal_(self.fc1.weight, std=d ** -0.5)
        nn.init.zeros_(self.fc2.weight)
        self.n1, self.n1p = make_norm(norm, r, d, eps)
        self.n2, self.n2p = make_norm(norm, r, d, eps)
        self.drop = nn.Dropout(dropout)

    def _attn(self, x, causal):
        B, T, r, d = x.shape
        H, nh = self.H, self.nh
        h = self.n1(x)
        bq, bk, bv = self.row_qkv_bias.chunk(3, dim=-1)      # (1,r,d)
        q = self.q(h) + bq
        k = self.k(h) + bk
        v = self.v(h) + bv
        sh = (B, T, r, H, nh)
        qh = q.view(sh)                                      # (B,T,r,H,nh)
        kh = k.view(sh)
        vh = v.view(sh)                                      # vh 下标 = (b,t,j,h,m)
        if self.qk_norm:
            qh = qh / qh.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kh = kh / kh.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = d ** -0.5
        # score[b,s,t,i,j,h] = Σ_m q[b,s,i,h,m]·k[b,t,j,h,m] * scale
        score = torch.einsum("bsihm,btjhm->bstijh", qh, kh) * scale
        if causal:
            # L 维 softmax 之前，把未来位置置 -inf（对每个 (i,j,h) 位置都成立；
            # 因为 softmax 沿 t，被屏蔽的 t 在分母里天然被排除）
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            score = score.masked_fill(mask[None, :, :, None, None, None], float("-inf"))
        # score 形状 (b, s, t, i, j, h)
        #   dim0=b, dim1=s(查询位), dim2=t(键位/L), dim3=i(输出行), dim4=j(输入行), dim5=h
        # **softmax 必须沿 dim=2（t / L 维）**。
        # 之前我写成 softmax(1)，那是沿 s（查询位）归一化 —— 完全错了，
        # 而且这也是 r=1 时与标准注意力不等价的原因。
        att = score.float().softmax(2)                       # 沿 t（L 维）
        # out[b,s,i,h,m] = Σ_t Σ_j att[b,s,t,i,j,h]·v[b,t,j,h,m]
        ctx = torch.einsum("bstijh,btjhm->bsihm", att.to(vh.dtype), vh)
        return ctx.permute(0, 1, 3, 2, 4)                    # (B,T,r,H,nh) -> 头在中间

    def _attn_out(self, x, causal):
        ctx = self._attn(x, causal)                          # (B,T,r,H,nh)
        B, T, r, H, nh = ctx.shape
        return self.o(ctx.reshape(B, T, r, H * nh))

    def _mlp(self, x):
        h = self.n2(x)
        if self.mlp_kind == "base":
            return self.fc2(F.gelu(self.fc1(h)))
        if self.mlp_kind == "3d":
            y = F.gelu(torch.einsum("btjd,ijd->btid", h, self.B))
            return self.fc2(F.gelu(self.fc1(y)))
        if self.mlp_kind == "3dlin":
            y = torch.einsum("btjd,ijd->btid", h, self.B)
            return self.fc2(F.gelu(self.fc1(y)))
        raise ValueError(self.mlp_kind)

    def forward(self, x, causal=False):
        x = x + self.drop(self._attn_out(x, causal))
        x = x + self.drop(self._mlp(x))
        return x


class BlockRowL(nn.Module):
    """对照：每行各自标准注意力（行间零交流），其余完全一致。"""

    def __init__(self, d=256, r=4, n_heads=4, mlp_ratio=4.0, dropout=0.1,
                 eps=1e-6, qk_norm=False, mlp="base", norm="row"):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.r, self.H, self.nh = d, r, n_heads, d // n_heads
        self.eps, self.qk_norm = eps, qk_norm
        self.mlp_kind = mlp
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        for w in (self.q, self.k, self.v, self.o):
            nn.init.normal_(w.weight, std=d ** -0.5)
        nn.init.zeros_(self.o.weight)
        self.row_qkv_bias = nn.Parameter(torch.zeros(1, r, 3 * d))
        nn.init.normal_(self.row_qkv_bias, std=0.02)
        h = int(round(mlp_ratio * d))
        if mlp in ("3d", "3dlin"):
            self.B = nn.Parameter(torch.zeros(r, r, d))
            nn.init.normal_(self.B, std=0.02)
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        nn.init.normal_(self.fc1.weight, std=d ** -0.5)
        nn.init.zeros_(self.fc2.weight)
        self.n1, self.n1p = make_norm(norm, r, d, eps)
        self.n2, self.n2p = make_norm(norm, r, d, eps)
        self.drop = nn.Dropout(dropout)

    def _attn(self, x, causal):
        B, T, r, d = x.shape
        H, nh = self.H, self.nh
        h = self.n1(x)
        bq, bk, bv = self.row_qkv_bias.chunk(3, dim=-1)
        q = self.q(h) + bq
        k = self.k(h) + bk
        v = self.v(h) + bv
        sh = (B, T, r, H, nh)
        qh = q.view(sh).permute(0, 3, 2, 1, 4).reshape(B * H * r, T, nh)
        kh = k.view(sh).permute(0, 3, 2, 1, 4).reshape(B * H * r, T, nh)
        vh = v.view(sh).permute(0, 3, 2, 1, 4).reshape(B * H * r, T, nh)
        if self.qk_norm:
            qh = qh / qh.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            kh = kh / kh.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        att = torch.matmul(qh, kh.transpose(-1, -2)) * d ** -0.5
        if causal:
            m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            att = att.masked_fill(m, float("-inf"))
        att = att.float().softmax(-1)
        ctx = torch.matmul(att.to(vh.dtype), vh)             # (B*H*r, T, nh)
        ctx = ctx.reshape(B, H, r, T, nh).permute(0, 3, 2, 1, 4)
        return ctx                                           # (B,T,r,H,nh)

    def _attn_out(self, x, causal):
        ctx = self._attn(x, causal)
        B, T, r, H, nh = ctx.shape
        return self.o(ctx.reshape(B, T, r, H * nh))

    def _mlp(self, x):
        h = self.n2(x)
        if self.mlp_kind == "base":
            return self.fc2(F.gelu(self.fc1(h)))
        if self.mlp_kind == "3d":
            y = F.gelu(torch.einsum("btjd,ijd->btid", h, self.B))
            return self.fc2(F.gelu(self.fc1(y)))
        if self.mlp_kind == "3dlin":
            y = torch.einsum("btjd,ijd->btid", h, self.B)
            return self.fc2(F.gelu(self.fc1(y)))
        raise ValueError(self.mlp_kind)

    def forward(self, x, causal=False):
        x = x + self.drop(self._attn_out(x, causal))
        x = x + self.drop(self._mlp(x))
        return x


class TransformerL(nn.Module):
    def __init__(self, vocab, d=256, r=4, n_blocks=2, n_heads=4, mlp_ratio=4.0,
                 dropout=0.1, qk_norm=False, attn="cross", mlp="base",
                 norm="row", causal=False, row_scale=0.02):
        super().__init__()
        self.vocab, self.d, self.r = vocab, d, r
        self.n_blocks, self.causal = n_blocks, causal
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.row_emb = nn.Parameter(torch.randn(r, d) * row_scale)
        blk = BlockL if attn == "cross" else BlockRowL
        self.blocks = nn.ModuleList([
            blk(d, r, n_heads=n_heads, mlp_ratio=mlp_ratio, dropout=dropout,
                qk_norm=qk_norm, mlp=mlp, norm=norm) for _ in range(n_blocks)])
        self.nf, self.nfp = make_norm(norm, r, d)

    def forward_rows(self, ids):
        x = self.tok(ids)[:, :, None, :] + \
            (self.row_emb * self.r ** -0.5)[None, None]
        st = []
        for b in self.blocks:
            x = b(x, causal=self.causal)
            st.append(x)
        st.append(self.nf(x))
        return st

    def forward(self, ids, return_states=False):
        st = self.forward_rows(ids)
        x = st[-1].mean(2)
        logits = torch.einsum("btd,vd->btv", x, self.tok.weight)
        return (logits, st) if return_states else logits
