# -*- coding: utf-8 -*-
"""稠密标准 Transformer 基线（总宽度 2d = 1024）

与稀疏宽度模型唯一的差别：不做任何分解。
  · 词表 → 1024，**一个整体向量**
  · QKV：一次 1024→1024 / 1024→256 的稠密投影，注意力在 1024 维上整体做
  · MLP：1024 → 2816 → 1024，**整体一次处理**
  · 无段间/段内之分，无 token 内注意力

其余（RMSNorm eps=1e-5、RoPE theta=1e6、GQA 16/4、hd=64、pre-LN、
Wo/down_proj 零初始化、权重绑定、序列长度 340）与稀疏模型完全一致。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from smallmodel import RMS, apply_rope, rope_tables


class DenseBlock(nn.Module):
    def __init__(self, d=1024, n_heads=16, n_kv=4, hd=64, inter=2816):
        super().__init__()
        assert n_heads * hd == d, f"{n_heads}×{hd} != {d}"
        self.d, self.h, self.g, self.hd = d, n_heads, n_kv, hd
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
        B, T, d = x.shape
        H, G, hd = self.h, self.g, self.hd
        h = self.n1(x)
        q = self.Wq(h).view(B, T, H, hd)
        k = self.Wk(h).view(B, T, G, hd)
        v = self.Wv(h).view(B, T, G, hd)
        cos, sin = rope_tables(T, hd, x.device, q.dtype)
        q = apply_rope(q.unsqueeze(2), cos, sin, T).squeeze(2)      # 借用第 2 维当 r
        k = apply_rope(k.unsqueeze(2), cos, sin, T).squeeze(2)
        k = k.index_select(2, self.kv_idx).permute(0, 2, 1, 3)      # (B,H,T,hd)
        v = v.index_select(2, self.kv_idx).permute(0, 2, 1, 3)
        q = q.permute(0, 2, 1, 3)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=hd ** -0.5)
        x = x + self.Wo(o.permute(0, 2, 1, 3).reshape(B, T, H * hd))
        y = self.n2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))
        return x


class DenseLM(nn.Module):
    def __init__(self, vocab=6400, d=1024, n_blocks=8, n_heads=16, n_kv=4,
                 hd=64, inter=2816, emb_std=None):
        super().__init__()
        self.vocab, self.d = vocab, d
        self.tok = nn.Embedding(vocab, d)
        # 嵌入初始化按 512/d 缩放：使绑定词表的"自身 token logit"（≈ d·σ）
        # 与 d=512 基线一致（≈10），避免宽模型初始 CE 飙到 20
        if emb_std is None:
            emb_std = 0.02 * (512.0 / d)
        self.emb_std = emb_std
        nn.init.normal_(self.tok.weight, mean=0.0, std=emb_std)
        self.blocks = nn.ModuleList([DenseBlock(d, n_heads, n_kv, hd, inter)
                                     for _ in range(n_blocks)])
        self.nf = RMS((d,))

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks:
            x = b(x)
        return torch.einsum("btd,vd->btv", self.nf(x), self.tok.weight)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
