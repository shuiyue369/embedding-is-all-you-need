# -*- coding: utf-8 -*-
"""稀疏宽度模型（Sparse Width, S 段）

一个 token 的表示宽度是 S·d，但**每一次注意力计算只碰 d 维**。

结构（按用户定稿）：
  · 词表 → S·d，切成 S 段
  · 每段有**自己的** Q/K/V/O 投影（不影响核心架构：每段仍是标准 d 宽 block）
  · 归一化一律对整个 S·d 做（残差不加归一化，pre-LN）
  · 跨 token：每段只和自己那一段做因果注意力
  · token 内：S 段互相做长度 S 的注意力（无因果），**门控零初始化**
  · MLP 四段共享
  · 输出：拼回 S·d，整 S·d 归一化后与 (V, S·d) 词表内积

工程修正（不影响架构）：
  · SDPA 用 4D 张量，避免退回 math 内核（实测慢 8.5 倍）
  · logit 尺度默认 1/S（1/√S 无法压住"当前 token 自身 logit"）
  · token 内注意力带零初始化门控，起点严格等于无通信版本
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from smallmodel import apply_rope, rope_tables


class RMS4D(nn.Module):
    """对整个 S×d 求 RMS（四段共享同一尺度），gain 形状 (S,d)。"""

    def __init__(self, S, d, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(S, d))
        self.eps = eps

    def forward(self, x):                       # x: (B,S,T,d)
        r = x.pow(2).mean(dim=(1, 3), keepdim=True)
        return x * torch.rsqrt(r + self.eps) * self.g[None, :, None, :]


class SparseBlock(nn.Module):
    def __init__(self, d=512, S=4, n_heads=8, n_kv=2, hd=64, inter=1408,
                 token_attn=True):
        super().__init__()
        assert n_heads * hd == d
        self.d, self.S, self.H, self.G, self.hd = d, S, n_heads, n_kv, hd
        self.token_attn = token_attn
        self.n1, self.n2 = RMS4D(S, d), RMS4D(S, d)
        # 每段独立的投影
        self.wq = nn.ModuleList([nn.Linear(d, n_heads * hd, bias=False) for _ in range(S)])
        self.wk = nn.ModuleList([nn.Linear(d, n_kv * hd, bias=False) for _ in range(S)])
        self.wv = nn.ModuleList([nn.Linear(d, n_kv * hd, bias=False) for _ in range(S)])
        self.wo = nn.ModuleList([nn.Linear(n_heads * hd, d, bias=False) for _ in range(S)])
        for m in self.wo:
            nn.init.zeros_(m.weight)
        # MLP 四段共享
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)
        nn.init.zeros_(self.down_proj.weight)
        rep = torch.arange(n_heads) // (n_heads // n_kv)
        self.register_buffer("kv_idx", rep, persistent=False)
        # token 内注意力门控：0 初始化 → 起点严格等价于无通信版本
        self.intra_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, S, T, d = x.shape
        H, G, hd = self.H, self.G, self.hd
        h = self.n1(x)

        # 把四段权重叠成一个张量，用一次 einsum 算完（等价于四个独立投影，但走 batched matmul）
        wq = torch.stack([m.weight for m in self.wq])                 # (S,d,d)
        wk = torch.stack([m.weight for m in self.wk])                 # (S,G*hd,d)
        wv = torch.stack([m.weight for m in self.wv])
        q = torch.einsum("bstd,sed->bste", h, wq)                     # (B,S,T,d)
        k = torch.einsum("bstd,sed->bste", h, wk)                     # (B,S,T,G*hd)
        v = torch.einsum("bstd,sed->bste", h, wv)

        q = q.view(B, S, T, H, hd)
        k = k.view(B, S, T, G, hd)
        v = v.view(B, S, T, G, hd)
        cos, sin = rope_tables(T, hd, x.device, q.dtype)
        # apply_rope 期望 (B,L,r,H,hd)：借用 S 当 r，转完换回
        q = apply_rope(q.permute(0, 2, 1, 3, 4), cos, sin, T).permute(0, 2, 1, 3, 4)
        k = apply_rope(k.permute(0, 2, 1, 3, 4), cos, sin, T).permute(0, 2, 1, 3, 4)
        k = k.index_select(3, self.kv_idx)
        v = v.index_select(3, self.kv_idx)

        # ① 跨 token（每段独立、因果）—— 4D 张量以启用 Flash 内核
        qt = q.permute(0, 1, 3, 2, 4).reshape(B * S, H, T, hd)
        kt = k.permute(0, 1, 3, 2, 4).reshape(B * S, H, T, hd)
        vt = v.permute(0, 1, 3, 2, 4).reshape(B * S, H, T, hd)
        ot = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True,
                                            scale=hd ** -0.5)
        ot = ot.view(B, S, H, T, hd).permute(0, 1, 3, 2, 4)          # (B,S,T,H,hd)

        # ② token 内（S 段互相看，无因果）
        if self.token_attn:
            qs = q.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
            ks = k.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
            vs = v.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
            os_ = F.scaled_dot_product_attention(qs.unsqueeze(1), ks.unsqueeze(1),
                                                 vs.unsqueeze(1), is_causal=False,
                                                 scale=hd ** -0.5).squeeze(1)
            os_ = os_.view(B, T, H, S, hd).permute(0, 3, 1, 2, 4)
            mix = ot + self.intra_gate * os_
        else:
            mix = ot
        mix = mix.reshape(B, S, T, d)
        wo = torch.stack([m.weight for m in self.wo])                 # (S,d,d)
        x = x + torch.einsum("bstd,sed->bste", mix, wo)

        y = self.n2(x)
        g = F.silu(self.gate_proj(y)) * self.up_proj(y)
        x = x + self.down_proj(g)
        return x


class SparseWidthLM(nn.Module):
    def __init__(self, vocab=6400, d=512, n_stream=4, n_blocks=8, n_heads=8,
                 n_kv=2, hd=64, inter=1408, token_attn=True, logit_scale=None):
        super().__init__()
        self.vocab, self.d, self.S = vocab, d, n_stream
        self.tok = nn.Embedding(vocab, n_stream * d)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            SparseBlock(d, n_stream, n_heads, n_kv, hd, inter, token_attn)
            for _ in range(n_blocks)])
        self.nf = RMS4D(n_stream, d)
        # 1/S：把"当前 token 自身 logit"压回基线水平（1/√S 压不住）
        self.logit_scale = (1.0 / n_stream) if logit_scale is None else logit_scale

    def forward(self, ids):
        B, T = ids.shape
        x = self.tok(ids).view(B, T, self.S, self.d).permute(0, 2, 1, 3)  # (B,S,T,d)
        for b in self.blocks:
            x = b(x)
        flat = self.nf(x).permute(0, 2, 1, 3).reshape(B, T, self.S * self.d)
        lg = torch.einsum("btd,vd->btv", flat, self.tok.weight)
        return lg * self.logit_scale

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
