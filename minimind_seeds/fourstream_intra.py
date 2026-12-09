# -*- coding: utf-8 -*-
"""四流 + token 内段间注意力（小型玩具版）

在 FourStreamLM 的每个 block 里增加一路"段间注意力"：
  · 复用同一套 Q/K/V 投影（参数增量 0）
  · attn 沿 S 轴做（同一 token 的 4 段互相看），不需要因果掩码
  · 输出与时间轴注意力相加，共用同一个 Wo
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from fourstream import RMS


class IntraStreamBlock(nn.Module):
    def __init__(self, d, n_head=4):
        super().__init__()
        self.d, self.h, self.hd = d, n_head, d // n_head
        self.n1 = RMS(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.wo.weight)
        self.n2 = RMS(d)
        self.gate_proj = nn.Linear(d, 4 * d, bias=False)
        self.up_proj = nn.Linear(d, 4 * d, bias=False)
        self.down_proj = nn.Linear(4 * d, d, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x):
        B, S, T, d = x.shape
        H, hd = self.h, self.hd
        h = self.n1(x)
        q = self.wq(h).view(B, S, T, H, hd)
        k = self.wk(h).view(B, S, T, H, hd)
        v = self.wv(h).view(B, S, T, H, hd)

        # ① 时间轴（段内因果）
        qt = q.permute(0, 1, 3, 2, 4).reshape(B * S * H, T, hd)
        kt = k.permute(0, 1, 3, 2, 4).reshape(B * S * H, T, hd)
        vt = v.permute(0, 1, 3, 2, 4).reshape(B * S * H, T, hd)
        ot = F.scaled_dot_product_attention(qt.unsqueeze(1), kt.unsqueeze(1),
                                            vt.unsqueeze(1), is_causal=True,
                                            scale=hd ** -0.5).squeeze(1)
        ot = ot.view(B, S, H, T, hd).permute(0, 1, 3, 2, 4)

        # ② 段间（同一 token 的 S 段互相看，无因果）
        qs = q.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
        ks = k.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
        vs = v.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
        os_ = F.scaled_dot_product_attention(qs.unsqueeze(1), ks.unsqueeze(1),
                                             vs.unsqueeze(1), is_causal=False,
                                             scale=hd ** -0.5).squeeze(1)
        os_ = os_.view(B, T, H, S, hd).permute(0, 3, 1, 2, 4)

        x = x + self.wo((ot + os_).reshape(B, S, T, d))
        y = self.n2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))
        return x


class IntraStreamLM(nn.Module):
    def __init__(self, vocab, d=128, n_stream=4, n_blocks=4, n_head=4, ctx=128):
        super().__init__()
        self.vocab, self.d, self.S = vocab, d, n_stream
        self.tok = nn.Embedding(vocab, n_stream * d)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        self.wpe = nn.Embedding(ctx, n_stream * d)
        nn.init.normal_(self.wpe.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([IntraStreamBlock(d, n_head) for _ in range(n_blocks)])
        self.nf = RMS(n_stream * d)

    def forward(self, ids):
        B, T = ids.shape
        x = self.tok(ids) + self.wpe(torch.arange(T, device=ids.device))[None]
        x = x.view(B, T, self.S, self.d).permute(0, 2, 1, 3)
        for b in self.blocks:
            x = b(x)
        y = x.permute(0, 2, 1, 3).reshape(B, T, self.S * self.d)
        return torch.einsum("btd,vd->btv", self.nf(y), self.tok.weight)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
