# -*- coding: utf-8 -*-
"""带 RoPE 的对照模型：普通 transformer block  vs  r×d 矩阵 block。

位置编码：**RoPE，按 r 维的每一行各自加** ——
每个 d 维向量内部自己在相邻二维上旋转，行与行之间不共享位置相位、
也不产生任何行间耦合。r=1 时就是普通的（单头）RoPE 注意力。

  普通 block  : x:(B,T,d)      -> 单头注意力（RoPE 在 d 轴）+ 标准 MLP + 残差 + LayerNorm
  矩阵 block  : x:(B,T,r,d)    -> 跨行注意力（Q/K 逐行 RoPE；softmax 沿 L 维）
                                + 多维 MLP（三维张量 B(r,r,d)+GELU）
                                + 残差 + 逐行 RMSNorm（每个 d 维向量内部归一化，共 r 次）

**硬性要求：r=1 时两者逐元素完全相同。** 见 assert_rope_equal.py。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_tables(T, dh, device, dtype):
    """相邻二维配对的 RoPE 表。dh 必须为偶数。"""
    assert dh % 2 == 0, "RoPE 需要偶数维"
    half = dh // 2
    pos = torch.arange(T, device=device, dtype=torch.float32)
    inv = torch.exp(-math.log(10000.0) * torch.arange(half, device=device,
                                                      dtype=torch.float32) / half)
    ang = pos[:, None] * inv[None, :]                  # (T, half)
    return ang.cos().to(dtype), ang.sin().to(dtype)     # 各 (T, half)


def apply_rope(x, cos, sin, T=None, n_row_dims=0):
    """在最后一维的**相邻二维**上做 RoPE。

    x 的布局必须是 (..., T, [r 个行维...], dh)，其中：
      · n_row_dims=0 —— (B, T, dh)，用于普通单头注意力
      · n_row_dims=1 —— (B, T, r, dh)，用于矩阵版（每个 d 维向量各自旋转）

    cos/sin 是 (T, half)。按 n_row_dims 精确插入维度，避免广播对错位置。
    """
    if T is None:
        T = x.shape[-2]
    else:
        assert x.shape[-2 - n_row_dims] == T, \
            f"时间轴位置不对：x.shape={tuple(x.shape)}, n_row_dims={n_row_dims}, T={T}"
    dh = x.shape[-1]
    half = dh // 2
    c = cos[:T].reshape((T,) + (1,) * n_row_dims + (half,))   # (T, 1..., half)
    s = sin[:T].reshape((T,) + (1,) * n_row_dims + (half,))
    xr = x.reshape(*x.shape[:-1], half, 2)
    x0, x1 = xr[..., 0], xr[..., 1]
    o0 = x0 * c - x1 * s
    o1 = x0 * s + x1 * c
    return torch.stack([o0, o1], dim=-1).reshape(*x.shape[:-1], dh)


def _cr(x, g, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g


# ---------------------------------------------------------------- 普通 block
class StdBlock(nn.Module):
    def __init__(self, d=256, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.d = d
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        h = int(round(mlp_ratio * d))
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        for w in (self.q, self.k, self.v, self.o):
            nn.init.normal_(w.weight, std=d ** -0.5)
        nn.init.normal_(self.fc1.weight, std=d ** -0.5)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.o.weight)

    def forward(self, x, causal=False):
        B, T, d = x.shape
        h = self.ln1(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        cos, sin = rope_tables(T, d, x.device, q.dtype)
        q = apply_rope(q, cos, sin, T=T, n_row_dims=0)  # RoPE 在 d 轴（单头=整个 d）
        k = apply_rope(k, cos, sin, T=T, n_row_dims=0)
        score = torch.matmul(q, k.transpose(-1, -2)) * d ** -0.5
        if causal:
            m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            score = score.masked_fill(m, float("-inf"))
        att = score.float().softmax(-1)
        ctx = torch.matmul(att.to(v.dtype), v)
        x = x + self.drop(self.o(ctx))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


# ---------------------------------------------------------------- 矩阵 block
class MatrixBlockWide(nn.Module):
    def __init__(self, d=256, r=4, mlp_ratio=4.0, dropout=0.1, eps=1e-6,
                 mlp="3d"):
        super().__init__()
        self.d, self.r, self.eps = d, r, eps
        self.mlp_kind = mlp
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        for w in (self.q, self.k, self.v, self.o):
            nn.init.normal_(w.weight, std=d ** -0.5)
        nn.init.zeros_(self.o.weight)
        # 逐行 QKV 偏置（给每行身份）
        self.row_qkv_bias = nn.Parameter(torch.zeros(1, r, 3 * d))
        nn.init.normal_(self.row_qkv_bias, std=d ** -0.5)
        h = int(round(mlp_ratio * d))
        if mlp in ("3d", "3dlin"):
            self.B = nn.Parameter(torch.zeros(r, r, d))
            nn.init.normal_(self.B, std=0.02)
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        nn.init.normal_(self.fc1.weight, std=d ** -0.5)
        nn.init.zeros_(self.fc2.weight)
        self.g1 = nn.Parameter(torch.ones(r, d))       # 逐行 RMSNorm
        self.g2 = nn.Parameter(torch.ones(r, d))
        self.drop = nn.Dropout(dropout)

    def _rms(self, x, g):
        return _cr(x, g, self.eps)

    def _attn(self, x, causal):
        """跨行注意力；Q/K 逐行 RoPE；softmax 沿 t（L 维）。"""
        B, T, r, d = x.shape
        h = self._rms(x, self.g1)
        bq, bk, bv = self.row_qkv_bias.chunk(3, dim=-1)
        q = self.q(h) + bq                              # (B,T,r,d)
        k = self.k(h) + bk
        v = self.v(h) + bv
        # ---- RoPE：对每一行各自的 d 维向量旋转（行间不共享相位）----
        # 把 r 折进 batch 维，直接套用同一个 apply_rope
        cos, sin = rope_tables(T, d, x.device, q.dtype)
        q = apply_rope(q, cos, sin, T=T, n_row_dims=1)   # (B,T,r,d)，逐行独立
        k = apply_rope(k, cos, sin, T=T, n_row_dims=1)
        # score[b,s,t,i,j] = Σ_m q[b,s,i,m]·k[b,t,j,m] / √d
        score = torch.einsum("bsim,btjm->bstij", q, k) * d ** -0.5
        if causal:
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            score = score.masked_fill(mask[None, :, :, None, None], float("-inf"))
        att = score.float().softmax(2)                  # 沿 t（L 维）
        return torch.einsum("bstij,btjm->bsim", att.to(v.dtype), v)

    def _mlp(self, x):
        h = self._rms(x, self.g2)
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
        x = x + self.drop(self.o(self._attn(x, causal)))
        x = x + self.drop(self._mlp(x))
        return x


# ---------------------------------------------------------------- 模型
class StdTransformer(nn.Module):
    def __init__(self, vocab, d=256, n_blocks=3, mlp_ratio=4.0, dropout=0.1,
                 causal=True):
        super().__init__()
        self.vocab, self.d, self.r = vocab, d, 1
        self.causal = causal
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.blocks = nn.ModuleList([StdBlock(d, mlp_ratio=mlp_ratio,
                                              dropout=dropout)
                                     for _ in range(n_blocks)])
        self.lnf = nn.LayerNorm(d)

    def forward_rows(self, ids):
        x = self.tok(ids)
        st = []
        for b in self.blocks:
            x = b(x, causal=self.causal)
            st.append(x[:, :, None, :])
        st.append(self.lnf(x)[:, :, None, :])
        return st

    def forward(self, ids, return_states=False):
        st = self.forward_rows(ids)
        logits = torch.einsum("btd,vd->btv", st[-1].mean(2), self.tok.weight)
        return (logits, st) if return_states else logits


class MatrixTransformerWide(nn.Module):
    def __init__(self, vocab, d=256, r=4, n_blocks=3, mlp_ratio=4.0, dropout=0.1,
                 mlp="3d", causal=True, row_scale=0.02):
        super().__init__()
        self.vocab, self.d, self.r = vocab, d, r
        self.causal = causal
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.row_emb = nn.Parameter(torch.randn(r, d) * row_scale)
        self.blocks = nn.ModuleList([
            MatrixBlockWide(d, r, mlp_ratio=mlp_ratio, dropout=dropout, mlp=mlp)
            for _ in range(n_blocks)])
        self.gf = nn.Parameter(torch.ones(r, d))
        self.eps = 1e-6

    def forward_rows(self, ids):
        x = self.tok(ids)[:, :, None, :] + \
            (self.row_emb * self.r ** -0.5)[None, None]
        st = []
        for b in self.blocks:
            x = b(x, causal=self.causal)
            st.append(x)
        st.append(self._normf(x))
        return st

    def _normf(self, x):
        return _cr(x, self.gf, self.eps)

    def forward(self, ids, return_states=False):
        st = self.forward_rows(ids)
        logits = torch.einsum("btd,vd->btv", st[-1].mean(2), self.tok.weight)
        return (logits, st) if return_states else logits
