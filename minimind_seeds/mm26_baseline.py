# -*- coding: utf-8 -*-
"""严格 r=1 标准 MiniMind 基线（独立类，不复用矩阵语义的 Block）

与 smallmodel.SmallLM 的唯一区别：
  · 不创建 row_emb / bq / bk / bv / B / bg / bu / bd
  · RMSNorm 增益是 (d,)，不是 (r,d)
  · 无残差读出门控，logits 直接取唯一一行
其余（RoPE theta=1e6、GQA 8/2、SwiGLU 1408、权重绑定）与 smallmodel 完全一致。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from smallmodel import RMS, apply_rope, rope_tables


class AttnStd(nn.Module):
    def __init__(self, d=512, n_heads=8, n_kv=2, hd=64):
        super().__init__()
        self.n_heads, self.n_kv, self.hd = n_heads, n_kv, hd
        self.Wq = nn.Linear(d, n_heads * hd, bias=False)
        self.Wk = nn.Linear(d, n_kv * hd, bias=False)
        self.Wv = nn.Linear(d, n_kv * hd, bias=False)
        self.Wo = nn.Linear(n_heads * hd, d, bias=False)
        rep = torch.arange(n_heads) // (n_heads // n_kv)
        self.register_buffer("kv_idx", rep, persistent=False)
        nn.init.zeros_(self.Wo.weight)

    def forward(self, x, n1, causal=True):
        B, L, d = x.shape
        H, G, hd = self.n_heads, self.n_kv, self.hd
        h = n1(x)
        q = self.Wq(h).view(B, L, H, hd)
        k = self.Wk(h).view(B, L, G, hd)
        v = self.Wv(h).view(B, L, G, hd)
        cos, sin = rope_tables(L, hd, x.device, q.dtype)
        q = apply_rope(q.unsqueeze(2), cos, sin, L).squeeze(2)
        k = apply_rope(k.unsqueeze(2), cos, sin, L).squeeze(2)
        k = k.index_select(2, self.kv_idx).permute(0, 2, 1, 3)
        v = v.index_select(2, self.kv_idx).permute(0, 2, 1, 3)
        q = q.permute(0, 2, 1, 3)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=hd ** -0.5)
        return self.Wo(o.permute(0, 2, 1, 3).reshape(B, L, d))


class BlockStd(nn.Module):
    def __init__(self, d=512, n_heads=8, n_kv=2, hd=64, inter=1408):
        super().__init__()
        self.n1 = RMS((d,))
        self.n2 = RMS((d,))
        self.attn = AttnStd(d, n_heads, n_kv, hd)
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x, causal=True):
        x = x + self.attn(x, self.n1, causal)
        h = self.n2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return x


class StdMiniMind(nn.Module):
    """纯标准 MiniMind2-Small 参考实现（无任何行专用参数）。"""

    def __init__(self, vocab=6400, d=512, n_blocks=8, n_heads=8, n_kv=2,
                 hd=64, inter=1408):
        super().__init__()
        self.vocab, self.d = vocab, d
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.blocks = nn.ModuleList([BlockStd(d, n_heads, n_kv, hd, inter)
                                     for _ in range(n_blocks)])
        self.nf = RMS((d,))

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.blocks:
            x = b(x)
        return torch.einsum("bld,vd->blv", self.nf(x), self.tok.weight)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
