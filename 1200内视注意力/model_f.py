# -*- coding: utf-8 -*-
"""内视注意力 · 因式分解版（C+）模型"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from scorer_rp import RPScorer as FactScorer, N_SCALAR
from torch.utils.checkpoint import checkpoint

EPS = 1e-6


def gelu_new(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


class IntroAttentionF(nn.Module):
    def __init__(self, d=768, n_head=12, ctx=1024, chunk=128, scorer_on=True):
        super().__init__()
        self.d, self.n_head, self.hd, self.ctx = d, n_head, d // n_head, ctx
        self.chunk, self.scorer_on = chunk, scorer_on
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)
        self.rel_bias = nn.Parameter(torch.zeros(n_head, ctx))
        self.scorer = FactScorer(hd=self.hd, n_head=n_head)

    def forward(self, x, mask, prev, r_cur, r_prev, layer0):
        B, T, _ = x.shape
        H, hd = self.n_head, self.hd
        qkv = self.c_attn(x).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dot = (q @ k.transpose(-2, -1)) * (hd ** -0.5)
        idx = torch.arange(T, device=x.device)
        dist = (idx[:, None] - idx[None, :]).clamp_min(0)
        S = dot + self.rel_bias[:, dist][None]

        if self.scorer_on:
            S = S + self._intro(q, k, v, prev, r_cur, r_prev, layer0, dist)

        S = S.float().masked_fill(mask, float("-inf"))
        A = F.softmax(S, dim=-1).to(x.dtype)
        O = (A @ v).transpose(1, 2).reshape(B, T, self.d)
        return self.c_proj(O), A

    def _intro(self, q, k, v, prev, r_cur, r_prev, layer0, dist):
        B, H, T, hd = q.shape
        BH = B * H
        C = self.chunk
        qf = q.reshape(BH, T, hd)
        kf = k.reshape(BH, T, hd)
        vf = v.reshape(BH, T, hd)
        pq, pk, uq, wk = self.scorer.precompute(qf, kf)      # 每 token 一次
        hb = self.scorer.head_bias(layer0).repeat(B, 1)

        if prev is not None:
            rn = r_cur.norm(dim=-1)
            dr = r_cur - r_prev
            nrt = dr.norm(dim=-1) / (rn + EPS)
            nct = F.cosine_similarity(dr, r_cur, dim=-1, eps=EPS)
        add = torch.empty(B, H, T, T, device=q.device, dtype=q.dtype)
        for t0 in range(0, T, C):
            t1 = min(T, t0 + C)
            for j0 in range(0, t1, C):
                j1 = min(T, j0 + C)
                sc = self._scalars(prev, q, k, v, t0, t1, j0, j1, layer0,
                                   None if prev is None else nrt,
                                   None if prev is None else nct, dist)
                out = self.scorer.forward_chunk(
                    pq[:, t0:t1], pk[:, j0:j1],
                    None if uq is None else uq[:, t0:t1],
                    None if wk is None else wk[:, j0:j1], sc, hb)
                add[:, :, t0:t1, j0:j1] = out.view(B, H, t1 - t0, j1 - j0)
        return add

    def _scalars(self, prev, q, k, v, t0, t1, j0, j1, layer0, nrt, nct, dist):
        B, H, T, _ = q.shape
        Bq, Bk = t1 - t0, j1 - j0
        dev = q.device
        z = lambda: torch.zeros(B, H, Bq, Bk, device=dev, dtype=q.dtype)
        f = []
        if prev is None:
            f += [z() for _ in range(11)]
        else:
            A = prev["A"][:, :, t0:t1, j0:j1].to(q.dtype)
            f.append(A)
            f.append(A.mean(1, keepdim=True).expand(-1, H, -1, -1))
            f.append(A.var(1, keepdim=True).expand(-1, H, -1, -1))
            f.append(prev["ent_t"][:, :, t0:t1, None].expand(-1, -1, -1, Bk))
            f.append(prev["ent_t"][:, :, None, j0:j1].expand(-1, -1, Bq, -1))
            f.append(prev["max_t"][:, :, t0:t1, None].expand(-1, -1, -1, Bk))
            f.append(prev["max_t"][:, :, None, j0:j1].expand(-1, -1, Bq, -1))
            f.append(nrt[:, None, t0:t1, None].expand(-1, H, -1, Bk))
            f.append(nrt[:, None, None, j0:j1].expand(-1, H, Bq, -1))
            f.append(nct[:, None, t0:t1, None].expand(-1, H, -1, Bk))
            f.append(nct[:, None, None, j0:j1].expand(-1, H, Bq, -1))
        qc, kc, vc = q[:, :, t0:t1], k[:, :, j0:j1], v[:, :, j0:j1]
        f.append(torch.einsum("bhqd,bhkd->bhqk", qc, vc))                       # q·v
        f.append(F.cosine_similarity(qc[..., None, :], vc[:, :, None], dim=-1, eps=EPS))
        f.append(vc.norm(dim=-1)[:, :, None, :].expand(-1, -1, Bq, -1))          # |v|
        d = dist[t0:t1, j0:j1].to(q.dtype)
        f.append((d / 1024.0).expand(B, H, -1, -1))
        f.append((torch.log1p(d) / math.log(1025.0)).expand(B, H, -1, -1))
        f.append(z())                                                            # flag 占位
        # 5 个额外标量：全部在 8 维投影空间里算（不在 64 维原空间）
        q8 = qc @ self.scorer.P.t()                                                # (B,H,Bq,8)
        k8 = kc @ self.scorer.P.t()
        d8 = q8[..., None, :] - k8[:, :, None, :]                                # (B,H,Bq,Bk,8)
        f.append(d8.abs().mean(-1))                                              # L1
        f.append(d8.pow(2).sum(-1).clamp_min(0).sqrt())                          # L2
        f.append(F.cosine_similarity(q8[..., None, :], k8[:, :, None, :], dim=-1, eps=EPS))
        f.append((F.normalize(q8, dim=-1, eps=EPS)[..., None, :]
                  - F.normalize(k8, dim=-1, eps=EPS)[:, :, None, :]).abs().mean(-1))   # 归一 L1
        f.append(k8.norm(dim=-1)[:, :, None, :].expand(-1, -1, Bq, -1))          # |k|
        return torch.stack(f, dim=-1).reshape(B * H, Bq, Bk, N_SCALAR).detach()


class BlockF(nn.Module):
    def __init__(self, d=768, n_head=12, ctx=1024, chunk=128, scorer_on=True):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d, eps=1e-5)
        self.attn = IntroAttentionF(d, n_head, ctx, chunk, scorer_on)
        self.ln_2 = nn.LayerNorm(d, eps=1e-5)
        self.c_fc = nn.Linear(d, 4 * d)
        self.c_pr = nn.Linear(4 * d, d)


class GPT2IntroF(nn.Module):
    def __init__(self, vocab=50257, n_pos=1024, d=768, n_layer=12, n_head=12,
                 chunk=128, scorer_on=True):
        super().__init__()
        self.vocab, self.n_pos, self.d, self.n_layer = vocab, n_pos, d, n_layer
        self.ckpt = False
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(n_pos, d)
        self.blocks = nn.ModuleList([BlockF(d, n_head, n_pos, chunk, scorer_on)
                                     for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.apply(self._init)
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.scorer.w2.weight)
            nn.init.zeros_(blk.attn.scorer.w2.bias)
        for n, p in self.named_parameters():
            if n.endswith("c_pr.weight") or n.endswith("c_proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, idx, mask=None):
        B, T = idx.shape
        dev = idx.device
        if mask is None:
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=1)
        x = self.wte(idx) + self.wpe(torch.arange(T, device=dev))[None]
        prev, r_prev = None, None
        for l, blk in enumerate(self.blocks):
            r_cur = x
            if self.ckpt:
                out, A = checkpoint(blk.attn, blk.ln_1(x), mask, prev, r_cur, r_prev,
                                    l == 0, use_reentrant=False)
            else:
                out, A = blk.attn(blk.ln_1(x), mask, prev, r_cur, r_prev, l == 0)
            x = x + out
            x = x + blk.c_pr(gelu_new(blk.c_fc(blk.ln_2(x))))
            prev = self._stats(A.detach())
            r_prev = r_cur
        return self.ln_f(x) @ self.wte.weight.t()

    @staticmethod
    @torch.no_grad()
    def _stats(A):
        Af = A.float()
        return {"A": Af,
                "ent_t": -(Af.clamp_min(1e-9).log() * Af).sum(-1),
                "max_t": Af.max(-1).values}

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
