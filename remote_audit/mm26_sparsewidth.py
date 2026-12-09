# -*- coding: utf-8 -*-
"""稀疏宽度模型（Sparse Width Model）

一个 token 的表示宽度是 S·d，但**任何一次计算只碰 d 维**：
  · 词表 → S·d，切成 S 段
  · 每段走同一个 MiniMind block（RoPE、GQA 8/2、SwiGLU 1408、RMS）
  · 段与段之间不通信（段内因果注意力）
  · 输出把 S 段拼回 S·d，与同一张 S·d 词表做内积

与 MiniMind 的差别只有两处：
  1. 词表宽度 d → S·d（参数量大头在这里）
  2. 注意力/MLP 在 S 条并行流上**共享同一套权重**，各自只看自己那一段
block 形状、inter、head 数、RoPE、RMS eps 全部与 smallmodel 一致。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from smallmodel import RMS, apply_rope, rope_tables


class SparseBlock(nn.Module):
    """对 (B,S,T,d) 应用与 MiniMind Block 同形的计算，S 条流共享权重"""

    def __init__(self, d=512, n_heads=8, n_kv=2, hd=64, inter=1408):
        super().__init__()
        assert n_heads * hd == d
        self.d, self.h, self.hd, self.nk = d, n_heads, hd, n_kv
        self.n1, self.n2 = RMS((d,)), RMS((d,))
        self.Wq = nn.Linear(d, n_heads * hd, bias=False)
        self.Wk = nn.Linear(d, n_kv * hd, bias=False)
        self.Wv = nn.Linear(d, n_kv * hd, bias=False)
        self.Wo = nn.Linear(n_heads * hd, d, bias=False)
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)
        for m in (self.Wo, self.down_proj):
            nn.init.zeros_(m.weight)
        rep = torch.arange(n_heads) // (n_heads // n_kv)
        self.register_buffer("kv_idx", rep, persistent=False)

    def forward(self, x):
        B, S, T, d = x.shape
        H, G, hd = self.h, self.nk, self.hd
        h = self.n1(x)
        q = self.Wq(h).view(B, S, T, H, hd)
        k = self.Wk(h).view(B, S, T, G, hd)
        v = self.Wv(h).view(B, S, T, G, hd)
        cos, sin = rope_tables(T, hd, x.device, q.dtype)
        # apply_rope 期望 (B,L,r,H,hd)：把流维 S 换到第 2 位（当作 r），转完再换回
        q = apply_rope(q.permute(0, 2, 1, 3, 4), cos, sin, T).permute(0, 2, 1, 3, 4)
        k = apply_rope(k.permute(0, 2, 1, 3, 4), cos, sin, T).permute(0, 2, 1, 3, 4)
        k = k.index_select(3, self.kv_idx).permute(0, 1, 3, 2, 4)   # (B,S,H,T,hd)
        v = v.index_select(3, self.kv_idx).permute(0, 1, 3, 2, 4)
        q = q.permute(0, 1, 3, 2, 4)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=hd ** -0.5)
        o = o.permute(0, 1, 3, 2, 4).reshape(B, S, T, H * hd)
        x = x + self.Wo(o)
        y = self.n2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))
        return x


class SparseWidthLM(nn.Module):
    def __init__(self, vocab=6400, d=512, n_stream=4, n_blocks=8, n_heads=8,
                 n_kv=2, hd=64, inter=1408, logit_scale=None):
        super().__init__()
        self.vocab, self.d, self.S = vocab, d, n_stream
        self.tok = nn.Embedding(vocab, n_stream * d)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([SparseBlock(d, n_heads, n_kv, hd, inter)
                                     for _ in range(n_blocks)])
        self.nf = RMS((n_stream * d,))
        # 输出宽度是 S 倍，点积方差也大 S 倍 → 默认除以 sqrt(S) 把尺度拉回
        self.logit_scale = (1.0 / math.sqrt(n_stream)) if logit_scale is None else logit_scale

    def forward(self, ids):
        B, T = ids.shape
        x = self.tok(ids).view(B, T, self.S, self.d).permute(0, 2, 1, 3)   # (B,S,T,d)
        for b in self.blocks:
            x = b(x)
        y = x.permute(0, 2, 1, 3).reshape(B, T, self.S * self.d)           # 拼回 S·d
        lg = torch.einsum("btd,vd->btv", self.nf(y), self.tok.weight)
        return lg * self.logit_scale

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
