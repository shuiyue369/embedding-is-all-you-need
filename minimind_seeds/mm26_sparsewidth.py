# -*- coding: utf-8 -*-
"""稀疏宽度模型（Sparse Width, S 段）· 标准双子层版

一个 token 的表示宽度是 S·d，但每一次注意力只碰 d 维。

结构（按用户定稿）：
  · 词表 → S·d，切成 S 段，每段 d
  · 每段有**自己的** Q/K/V/O 投影
  · 归一化对整个 S·d（pre-LN，残差之后不归一化）
  · **先** token 内注意力（同一 token 的 S 段互相看，长度 S，无因果）
  · **再** 上下文注意力（每段只看自己那一段，因果）
  · 两个子层各自归一化、各自算 QKV、各自残差 —— 没有门控
  · MLP 四段共享
  · 输出：拼回 S·d，整 S·d 归一化后与 (V, S·d) 词表内积，logit 乘 1/S
"""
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


class Proj(nn.Module):
    """每段一套独立投影：输入 (B,S,T,d) → (B,S,T,H,hd)"""

    def __init__(self, d, S, n_heads, n_kv, hd):
        super().__init__()
        self.S = S
        self.h, self.g, self.hd = n_heads, n_kv, hd
        self.wq = nn.ModuleList([nn.Linear(d, n_heads * hd, bias=False) for _ in range(S)])
        self.wk = nn.ModuleList([nn.Linear(d, n_kv * hd, bias=False) for _ in range(S)])
        self.wv = nn.ModuleList([nn.Linear(d, n_kv * hd, bias=False) for _ in range(S)])
        self.wo = nn.ModuleList([nn.Linear(n_heads * hd, d, bias=False) for _ in range(S)])
        for m in self.wo:
            nn.init.zeros_(m.weight)
        rep = torch.arange(n_heads) // (n_heads // n_kv)
        self.register_buffer("kv_idx", rep, persistent=False)

    def qkv(self, h):
        S = self.S
        wq = torch.stack([m.weight for m in self.wq])
        wk = torch.stack([m.weight for m in self.wk])
        wv = torch.stack([m.weight for m in self.wv])
        B, _, T, _ = h.shape
        q = torch.einsum("bstd,sed->bste", h, wq).view(B, S, T, self.h, self.hd)
        k = torch.einsum("bstd,sed->bste", h, wk).view(B, S, T, self.g, self.hd)
        v = torch.einsum("bstd,sed->bste", h, wv).view(B, S, T, self.g, self.hd)
        return q, k, v

    def out(self, o):
        wo = torch.stack([m.weight for m in self.wo])
        return torch.einsum("bstd,sed->bste", o, wo)


class SparseBlock(nn.Module):
    def __init__(self, d=512, S=4, n_heads=8, n_kv=2, hd=64, inter=1408):
        super().__init__()
        assert n_heads * hd == d
        self.d, self.S, self.H, self.G, self.hd = d, S, n_heads, n_kv, hd
        self.n_in = RMS4D(S, d)
        self.proj_in = Proj(d, S, n_heads, n_kv, hd)      # token 内注意力的投影
        self.n_ctx = RMS4D(S, d)
        self.proj_ctx = Proj(d, S, n_heads, n_kv, hd)     # 上下文注意力的投影
        self.n_mlp = RMS4D(S, d)
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def _rope(self, q, k, T):
        cos, sin = rope_tables(T, self.hd, q.device, q.dtype)
        q = apply_rope(q.permute(0, 2, 1, 3, 4), cos, sin, T).permute(0, 2, 1, 3, 4)
        k = apply_rope(k.permute(0, 2, 1, 3, 4), cos, sin, T).permute(0, 2, 1, 3, 4)
        return q, k

    def forward(self, x):
        B, S, T, d = x.shape
        H, G, hd = self.H, self.G, self.hd

        # ① token 内注意力：同一 token 的 S 段互相看，长度 S，无因果
        h = self.n_in(x)
        q, k, v = self.proj_in.qkv(h)
        kk = k.index_select(3, self.proj_in.kv_idx)
        vv = v.index_select(3, self.proj_in.kv_idx)
        qs = q.permute(0, 2, 3, 1, 4)                    # (B,T,H,S,hd)
        ks = kk.permute(0, 2, 3, 1, 4)
        vs = vv.permute(0, 2, 3, 1, 4)
        sc = torch.einsum("bthid,bthjd->bthij", qs, ks) * (hd ** -0.5)
        o1 = torch.einsum("bthij,bthjd->bthid", sc.softmax(-1), vs)
        o1 = o1.permute(0, 3, 1, 2, 4)                   # (B,S,T,H,hd)
        x = x + self.proj_in.out(o1.reshape(B, S, T, H * hd))

        # ② 上下文注意力：每段因果注意力
        h = self.n_ctx(x)
        q, k, v = self.proj_ctx.qkv(h)
        q, k = self._rope(q, k, T)
        kk = k.index_select(3, self.proj_ctx.kv_idx)
        vv = v.index_select(3, self.proj_ctx.kv_idx)
        qt = q.permute(0, 1, 3, 2, 4).reshape(B * S, H, T, hd)
        kt = kk.permute(0, 1, 3, 2, 4).reshape(B * S, H, T, hd)
        vt = vv.permute(0, 1, 3, 2, 4).reshape(B * S, H, T, hd)
        o2 = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=hd ** -0.5)
        o2 = o2.view(B, S, H, T, hd).permute(0, 1, 3, 2, 4)
        x = x + self.proj_ctx.out(o2.reshape(B, S, T, H * hd))

        # ③ MLP（四段共享）
        y = self.n_mlp(x)
        x = x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))
        return x


class SparseWidthLM(nn.Module):
    def __init__(self, vocab=6400, d=512, n_stream=4, n_blocks=8, n_heads=8,
                 n_kv=2, hd=64, inter=1408, logit_scale=None):
        super().__init__()
        self.vocab, self.d, self.S = vocab, d, n_stream
        self.tok = nn.Embedding(vocab, n_stream * d)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            SparseBlock(d, n_stream, n_heads, n_kv, hd, inter) for _ in range(n_blocks)])
        self.nf = RMS4D(n_stream, d)
        self.logit_scale = (1.0 / n_stream) if logit_scale is None else logit_scale

    def forward(self, ids):
        B, T = ids.shape
        x = self.tok(ids).view(B, T, self.S, self.d).permute(0, 2, 1, 3)
        for b in self.blocks:
            x = b(x)
        flat = self.nf(x).permute(0, 2, 1, 3).reshape(B, T, self.S * self.d)
        return torch.einsum("btd,vd->btv", flat, self.tok.weight) * self.logit_scale

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
