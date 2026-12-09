# -*- coding: utf-8 -*-
"""稀疏宽度玩具（B 方案）：四段独立投影 + 整 4d 归一化 + token 内注意力

按用户确认的规格：
  · 四段各 d 维，每段有**自己的** QKV/输出投影（B 方案，不共享投影）
  · 归一化一律对**整个 4d**（跨段共享同一个尺度），残差之后不归一化（pre-LN）
  · 跨 token：每段只和自己那一段做因果注意力
  · token 内：四段互相做长度 4 的注意力（无因果）
  · MLP 四段共享
  · 输出：四段拼回 4d，整 4d 归一化后与 (V, S*d) 词表内积
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMS4D(nn.Module):
    """对 (B,S,T,d) 的整个 S×d 求 RMS（四段共享同一尺度），gain 形状 (S,d)。"""

    def __init__(self, S, d, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(S, d))
        self.eps = eps

    def forward(self, x):
        r = x.pow(2).mean(dim=(1, 3), keepdim=True)
        return x * torch.rsqrt(r + self.eps) * self.g[None, :, None, :]


class SparseBlock(nn.Module):
    def __init__(self, S, d, n_head=4, token_attn=True):
        super().__init__()
        self.S, self.d, self.H, self.hd = S, d, n_head, d // n_head
        self.token_attn = token_attn
        self.n1 = RMS4D(S, d)
        # 每段独立的投影（B 方案）
        self.wq = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(S)])
        self.wk = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(S)])
        self.wv = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(S)])
        self.wo = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(S)])
        for m in self.wo:
            nn.init.zeros_(m.weight)
        self.n2 = RMS4D(S, d)
        # MLP 四段共享
        self.gate_proj = nn.Linear(d, 4 * d, bias=False)
        self.up_proj = nn.Linear(d, 4 * d, bias=False)
        self.down_proj = nn.Linear(4 * d, d, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x):
        B, S, T, d = x.shape
        H, hd = self.H, self.hd
        h = self.n1(x)
        q = torch.stack([self.wq[s](h[:, s]) for s in range(S)], 1)   # (B,S,T,d)
        k = torch.stack([self.wk[s](h[:, s]) for s in range(S)], 1)
        v = torch.stack([self.wv[s](h[:, s]) for s in range(S)], 1)
        q = q.view(B, S, T, H, hd)
        k = k.view(B, S, T, H, hd)
        v = v.view(B, S, T, H, hd)

        # ① 跨 token：每段独立、因果
        qt = q.permute(0, 1, 3, 2, 4).reshape(B * S * H, T, hd)
        kt = k.permute(0, 1, 3, 2, 4).reshape(B * S * H, T, hd)
        vt = v.permute(0, 1, 3, 2, 4).reshape(B * S * H, T, hd)
        ot = F.scaled_dot_product_attention(qt.unsqueeze(1), kt.unsqueeze(1),
                                            vt.unsqueeze(1), is_causal=True,
                                            scale=hd ** -0.5).squeeze(1)
        ot = ot.view(B, S, H, T, hd).permute(0, 1, 3, 2, 4)          # (B,S,T,H,hd)

        # ② token 内：四段互相看（长度 S，无因果）
        if self.token_attn:
            qs = q.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
            ks = k.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
            vs = v.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
            os_ = F.scaled_dot_product_attention(qs.unsqueeze(1), ks.unsqueeze(1),
                                                 vs.unsqueeze(1), is_causal=False,
                                                 scale=hd ** -0.5).squeeze(1)
            os_ = os_.view(B, T, H, S, hd).permute(0, 3, 1, 2, 4)
            mix = ot + os_
        else:
            mix = ot
        mix = mix.reshape(B, S, T, d)
        x = x + torch.stack([self.wo[s](mix[:, s]) for s in range(S)], 1)

        y = self.n2(x)
        g = F.silu(self.gate_proj(y)) * self.up_proj(y)
        x = x + self.down_proj(g)
        return x


class SparseWidthToy(nn.Module):
    def __init__(self, vocab, d=128, S=4, n_blocks=4, n_head=4, ctx=128, token_attn=True):
        super().__init__()
        self.vocab, self.d, self.S = vocab, d, S
        self.tok = nn.Embedding(vocab, S * d)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        self.wpe = nn.Embedding(ctx, S * d)
        nn.init.normal_(self.wpe.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([SparseBlock(S, d, n_head, token_attn)
                                     for _ in range(n_blocks)])
        self.nf = RMS4D(S, d)

    def forward(self, ids):
        B, T = ids.shape
        x = self.tok(ids) + self.wpe(torch.arange(T, device=ids.device))[None]
        x = x.view(B, T, self.S, self.d).permute(0, 2, 1, 3)
        for b in self.blocks:
            x = b(x)
        xn = self.nf(x)                                   # 整 4d 归一化
        flat = xn.permute(0, 2, 1, 3).reshape(B, T, self.S * self.d)
        return torch.einsum("btd,vd->btv", flat, self.tok.weight) / math.sqrt(self.S)
