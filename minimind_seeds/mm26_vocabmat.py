# -*- coding: utf-8 -*-
"""变体：词表直接映射为 r×d（去掉 row_emb，嵌入表本身给每行一套向量）

与 SmallLM 的唯一差别：
  · self.tok = nn.Embedding(vocab, r*d)     而不是 (vocab, d) + row_emb
  · 前向：x = tok(ids).view(B,T,r,d)         而不是 tok(ids)[:,None,:] + row_emb
  · 输出：每行各自投影回词表，再按读出权重合并（权重绑定到同一张表的对应行）

Block（r² 注意力、B 混行、逐行 RMS/MLP 偏置）完全复用 smallmodel.Block，未改一行。
"""
import math

import torch
import torch.nn as nn

from smallmodel import Block, RMS


class SmallLMVocabMat(nn.Module):
    def __init__(self, vocab=6400, d=512, r=4, n_blocks=8, n_heads=8,
                 n_kv=2, hd=64, inter=1408, readout="res", j_mode="div_r",
                 mlp_bias=True):
        super().__init__()
        self.vocab, self.d, self.r, self.readout = vocab, d, r, readout
        # ★ 唯一的结构改变：词表直接给 r*d 维
        self.tok = nn.Embedding(vocab, r * d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.blocks = nn.ModuleList([
            Block(d, r, n_heads, n_kv, hd, inter, j_mode, mlp_bias)
            for _ in range(n_blocks)])
        self.nf = RMS((d,))
        if readout == "res" and r > 1:
            self.gate = nn.Parameter(torch.zeros(r - 1))

    def forward(self, ids):
        B, T = ids.shape
        r, d = self.r, self.d
        x = self.tok(ids).view(B, T, r, d)          # (B,T,r,d)
        for b in self.blocks:
            x = b(x)
        s = self.nf(x)                               # (B,T,r,d)
        E = self.tok.weight.view(self.vocab, r, d)   # (V,r,d)
        lg = torch.einsum("btrd,vrd->btrv", s, E)    # (B,T,r,V)
        if self.readout == "mean" or r == 1:
            return lg.mean(2)
        base = lg.mean(2)
        diff = lg[:, :, 1:, :] - lg[:, :, :-1, :]
        return base + torch.einsum("blrv,r->blv", diff, self.gate)

    def weights(self):
        r = self.r
        if self.readout == "mean" or r == 1:
            return [1.0 / r] * r
        t = self.gate.detach().flatten().tolist()
        tt = [0.0] + t + [0.0]
        return [1.0 / r + tt[i] - tt[i + 1] for i in range(r)]

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
