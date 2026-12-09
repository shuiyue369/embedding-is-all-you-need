"""MiniMind pretrain: dot-product attention vs pairwise-feature scorer."""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

DATA = 'C:/Users/34318/Desktop/embedding is all you need/10.16/实验/minimind/data'


class Cfg:
    vocab = 6400
    block = 128
    d_model = 256
    n_layer = 4
    n_head = 8
    d_head = 32
    ffn = 1024
    scorer_hidden = 48
    head_emb = 8


FEAT_DIM = 11 * 32 + 5 * 32 + 12 + 2 + 8   # 534


def pair_features(q, k, ctx, head_emb, q_off=0, k_off=0, eps=1e-6):
    """q:[B,H,Q,d] k:[B,H,K,d] -> [B,H,Q,K,F]"""
    B, H, Q, d = q.shape
    K = k.shape[2]
    qe = q.unsqueeze(-2)                      # [B,H,Q,1,d]
    ke = k.unsqueeze(-3)                      # [B,H,1,K,d]
    qx = qe.expand(B, H, Q, K, d)
    kx = ke.expand(B, H, Q, K, d)
    qn = qx / (qx.norm(dim=-1, keepdim=True) + eps)
    kn = kx / (kx.norm(dim=-1, keepdim=True) + eps)
    diff = qx - kx
    adiff = diff.abs()
    dd = diff * diff
    parts = [qx, kx, qx + kx, diff, adiff, dd, qx * kx, qx * qx, kx * kx,
             torch.maximum(qx, kx), torch.minimum(qx, kx),
             qn, kn, qn * kn, (qn - kn).abs(), (qn - kn) ** 2]
    nq = qx.norm(dim=-1, keepdim=True)
    nk = kx.norm(dim=-1, keepdim=True)
    nd = adiff.norm(dim=-1, keepdim=True)
    np_ = (qx + kx).norm(dim=-1, keepdim=True)
    dot = (qx * kx).sum(-1, keepdim=True) / math.sqrt(d)
    cos = dot * math.sqrt(d) / (nq * nk + eps)
    mabs = adiff.mean(-1, keepdim=True)
    xabs = adiff.amax(-1, keepdim=True)
    mq = qx.mean(-1, keepdim=True)
    sq = qx.std(-1, keepdim=True)
    mk = kx.mean(-1, keepdim=True)
    sk = kx.std(-1, keepdim=True)
    parts += [dot, nq, nk, nd, mabs, xabs, cos, np_, mq, sq, mk, sk]
    # position scalars
    idx = torch.arange(Q, device=q.device) + q_off
    jdx = torch.arange(K, device=q.device) + k_off
    dist = (idx[:, None] - jdx[None, :]).float()          # [Q,K]
    rel = (dist / ctx).unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    logrel = (torch.log1p(dist.abs()) / math.log1p(ctx)).unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    parts += [rel.expand(B, H, Q, K, 1), logrel.expand(B, H, Q, K, 1)]
    he = head_emb.view(1, H, 1, 1, -1).expand(B, H, Q, K, head_emb.shape[-1])
    parts.append(he)
    return torch.cat(parts, dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg, mode):
        super().__init__()
        self.mode = mode
        self.h, self.dh = cfg.n_head, cfg.d_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.g1 = nn.Linear(FEAT_DIM, cfg.scorer_hidden, bias=True)
        self.g2 = nn.Linear(cfg.scorer_hidden, 1, bias=True)
        self.rel_bias = nn.Parameter(torch.zeros(cfg.n_head, 2 * cfg.block - 1))
        self.head_emb = nn.Parameter(torch.zeros(cfg.n_head, cfg.head_emb))
        with torch.random.fork_rng():
            torch.manual_seed(999)
            nn.init.normal_(self.g1.weight, std=0.02)
            nn.init.zeros_(self.g1.bias)
            nn.init.zeros_(self.g2.weight)
            nn.init.zeros_(self.g2.bias)
            nn.init.normal_(self.head_emb, std=0.02)
        if mode == 'dot':
            for p in (self.g1.weight, self.g1.bias, self.g2.weight, self.g2.bias,
                      self.rel_bias, self.head_emb):
                p.requires_grad_(False)
        self.chunk_q = 64
        self.chunk_k = 128
        self.use_ckpt = True

    def _corr(self, q, k, ctx):
        """Equivalent to MLP(cat(features)) without materialising the 534-d tensor."""
        B, H, T, d = q.shape
        W = self.g1.weight.float()
        bias = self.g1.bias.float()
        qi = torch.arange(T, device=q.device)
        kj = torch.arange(T, device=q.device)
        qn = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        kn = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        sep = None
        for s0, s1, tv in ((0, 32, q), (64, 96, q), (96, 128, q), (224, 256, q * q), (352, 384, qn)):
            part = (tv.float() @ W[:, s0:s1].t())[:, :, :, None, :]
            sep = part if sep is None else sep + part
        ksep = None
        for s0, s1, tv in ((32, 64, k), (64, 96, k), (96, 128, -k), (256, 288, k * k), (384, 416, kn)):
            part = (tv.float() @ W[:, s0:s1].t())[:, :, None, :, :]
            ksep = part if ksep is None else ksep + part
        out = (sep + ksep).expand(B, H, T, T, -1).clone()
        Wp = torch.cat([W[:, 128:224], W[:, 288:352], W[:, 416:512]], dim=1).t().contiguous()
        Ws = W[:, 512:526].t().contiguous()
        for q0 in range(0, T, self.chunk_q):
            q1 = min(T, q0 + self.chunk_q)
            for k0 in range(0, q1, self.chunk_k):
                k1 = min(q1, k0 + self.chunk_k)
                qs = q[:, :, q0:q1].float()
                ks = k[:, :, k0:k1].float()
                qe = qs.unsqueeze(-2)
                ke = ks.unsqueeze(-3)
                df = qe - ke
                ad = df.abs()
                qsn = qe / (qe.norm(dim=-1, keepdim=True) + 1e-6)
                ksn = ke / (ke.norm(dim=-1, keepdim=True) + 1e-6)
                dfn = qsn - ksn
                feats = torch.cat([ad, df * df, qe * ke, torch.maximum(qe, ke),
                                   torch.minimum(qe, ke), qsn * ksn, dfn.abs(),
                                   dfn * dfn], dim=-1)
                nq = qe.norm(dim=-1, keepdim=True)
                nk = ke.norm(dim=-1, keepdim=True)
                dot = (qe * ke).sum(-1, keepdim=True)
                dist = (qi[q0:q1, None] - kj[None, k0:k1]).float()
                sh = (B, H, q1 - q0, k1 - k0, 1)
                scal = torch.cat([
                    dot, nq.expand(*sh), nk.expand(*sh),
                    ad.norm(dim=-1, keepdim=True), ad.mean(-1, keepdim=True),
                    ad.amax(-1, keepdim=True), dot / (nq * nk + 1e-6),
                    (qe + ke).norm(dim=-1, keepdim=True),
                    qe.mean(-1, keepdim=True).expand(*sh),
                    qe.std(-1, keepdim=True).expand(*sh),
                    ke.mean(-1, keepdim=True).expand(*sh),
                    ke.std(-1, keepdim=True).expand(*sh),
                    (dist / ctx).unsqueeze(0).unsqueeze(0).unsqueeze(-1).expand(*sh),
                    (torch.log1p(dist.abs()) / math.log1p(ctx)).unsqueeze(0)
                    .unsqueeze(0).unsqueeze(-1).expand(*sh)], dim=-1)
                contrib = (feats.bfloat16() @ Wp.bfloat16()
                           + scal.bfloat16() @ Ws.bfloat16())
                out[:, :, q0:q1, k0:k1] += contrib.float()
        he = self.head_emb.float() @ W[:, 526:534].t()
        out = out + he[None, :, None, None, :]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            c = self.g2(F.gelu(out + bias)).squeeze(-1)
        return c.float()

    def forward(self, x, stats=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(x.shape[-1], dim=2)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        score = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        if self.mode != 'dot':
            if self.use_ckpt and torch.is_grad_enabled():
                corr = _ckpt(self._corr, q, k, T, use_reentrant=False)
            else:
                corr = self._corr(q, k, T)
            score = score + corr
            idx = torch.arange(T, device=x.device)
            rel = (idx[:, None] - idx[None, :]) + T - 1
            score = score + self.rel_bias[:, rel].unsqueeze(0)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        score = score.masked_fill(mask, float('-inf'))
        att = torch.softmax(score, dim=-1)
        if stats is not None:
            with torch.no_grad():
                ent = (-(att.clamp_min(1e-12).log() * att).sum(-1)).mean((0, 2))
                corr = score + 0.0
                stats.append({'ent': ent.detach().cpu(), 'T': T})
        o = (att @ v).transpose(1, 2).reshape(B, T, self.h * self.dh)
        return self.proj(o)


class Block(nn.Module):
    def __init__(self, cfg, mode):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg, mode)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.ffn)
        self.fc2 = nn.Linear(cfg.ffn, cfg.d_model)

    def forward(self, x, stats=None):
        x = x + self.attn(self.ln1(x), stats)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, cfg, mode):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos = nn.Embedding(cfg.block, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, mode) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith('proj.weight') or n.endswith('fc2.weight'):
                nn.init.normal_(p, std=0.02 / math.sqrt(2))
        # apply() re-initialises Linear layers, so zero the scorer output afterwards
        with torch.no_grad():
            for b in self.blocks:
                b.attn.g2.weight.zero_()
                b.attn.g2.bias.zero_()
                b.attn.rel_bias.zero_()

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, stats=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        for b in self.blocks:
            x = b(x, stats)
        return self.ln_f(x) @ self.tok.weight.t()


class Loader:
    def __init__(self, path, block):
        self.a = np.load(path, mmap_mode='r')
        self.block = block

    def batch(self, gen, n):
        T = self.block
        hi = len(self.a) - T - 2
        ix = torch.randint(0, hi, (n,), generator=gen).tolist()
        x = np.stack([np.asarray(self.a[i:i + T]) for i in ix]).astype(np.int64)
        y = np.stack([np.asarray(self.a[i + 1:i + 1 + T]) for i in ix]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


def seed_all(s):
    torch.manual_seed(s)
    np.random.seed(s)


def build(cfg, mode, seed):
    seed_all(seed)
    return GPT(cfg, mode)
