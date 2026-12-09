# -*- coding: utf-8 -*-
"""四流并行玩具模型（不是矩阵语义）

规则（按用户描述）：
  · 词表直接给 4d，切成 4 段（每段 d）
  · 每段各自做**段内**因果自注意力（跨段不通信）
  · MLP 四段共享同一套权重
  · 输出把四段拼回 4d，与（同样的 4d）词表做内积得到 logits
  · 没有 r² 跨行注意力、没有混行矩阵、没有残差读出
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMS(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


class StreamBlock(nn.Module):
    """对 (B, S, T, d) 的 S 个流应用同一套权重"""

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
        q = self.wq(h).view(B, S, T, H, hd).permute(0, 1, 3, 2, 4).reshape(B * S * H, T, hd)
        k = self.wk(h).view(B, S, T, H, hd).permute(0, 1, 3, 2, 4).reshape(B * S * H, T, hd)
        v = self.wv(h).view(B, S, T, H, hd).permute(0, 1, 3, 2, 4).reshape(B * S * H, T, hd)
        o = F.scaled_dot_product_attention(
            q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1),
            is_causal=True, scale=hd ** -0.5).squeeze(1)
        o = o.view(B, S, H, T, hd).permute(0, 1, 3, 2, 4).reshape(B, S, T, d)
        x = x + self.wo(o)
        y = self.n2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))
        return x


class FourStreamLM(nn.Module):
    def __init__(self, vocab, d=128, n_stream=4, n_blocks=4, n_head=4, ctx=128):
        super().__init__()
        self.vocab, self.d, self.S = vocab, d, n_stream
        self.tok = nn.Embedding(vocab, n_stream * d)          # 直接 4d
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        self.wpe = nn.Embedding(ctx, n_stream * d)
        nn.init.normal_(self.wpe.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([StreamBlock(d, n_head) for _ in range(n_blocks)])
        self.nf = RMS(n_stream * d)

    def forward(self, ids):
        B, T = ids.shape
        x = self.tok(ids) + self.wpe(torch.arange(T, device=ids.device))[None]
        x = x.view(B, T, self.S, self.d).permute(0, 2, 1, 3)     # (B,S,T,d)
        for b in self.blocks:
            x = b(x)
        y = x.permute(0, 2, 1, 3).reshape(B, T, self.S * self.d)  # 拼回 4d
        return torch.einsum("btd,vd->btv", self.nf(y), self.tok.weight)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
