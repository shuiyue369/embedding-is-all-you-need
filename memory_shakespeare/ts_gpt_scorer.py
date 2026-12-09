"""Standard pre-LN transformer on TinyShakespeare with a pluggable pairwise scorer."""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Cfg:
    vocab = 65
    block = 64
    d_model = 128
    n_head = 4
    n_layer = 4
    mlp_mult = 4


class Attn(nn.Module):
    def __init__(self, cfg, mode='dot', hidden=48, drop=''):
        super().__init__()
        self.mode = mode
        self.drop = set(drop.split(',')) if drop else set()
        self.h, self.d = cfg.n_head, cfg.d_model
        self.hd = self.d // self.h
        self.qkv = nn.Linear(self.d, 3 * self.d, bias=False)
        self.proj = nn.Linear(self.d, self.d, bias=False)
        # feature set: q, k, q*k, (q-k)^2, |q-k|, |q|, |k|
        feat = 2 * self.hd
        if 'prod' not in self.drop:
            feat += self.hd
        if 'diff2' not in self.drop:
            feat += self.hd
        if 'absdiff' not in self.drop:
            feat += self.hd
        if 'norm' not in self.drop:
            feat += 2
        self.feat_dim = feat
        self.g1 = nn.Linear(feat, hidden, bias=True)
        self.g2 = nn.Linear(hidden, 1, bias=True)
        # learned relative-position bias, one row per head
        self.rel_bias = nn.Parameter(torch.zeros(self.h, 2 * cfg.block - 1))
        with torch.random.fork_rng():
            torch.manual_seed(998)
            nn.init.normal_(self.g1.weight, std=0.02); nn.init.zeros_(self.g1.bias)
            if mode == 'mlp':
                nn.init.normal_(self.g2.weight, std=0.02)
            else:
                nn.init.zeros_(self.g2.weight)
            nn.init.zeros_(self.g2.bias)
        if mode == 'dot':
            for p in (self.g1.weight, self.g1.bias, self.g2.weight, self.g2.bias,
                      self.rel_bias):
                p.requires_grad_(False)

    def forward(self, x, return_stats=False):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q = q.view(B, T, self.h, self.hd).transpose(1, 2)
        k = k.view(B, T, self.h, self.hd).transpose(1, 2)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        dot = q @ k.transpose(-2, -1) / math.sqrt(self.hd)
        corr = None
        if self.mode != 'dot':
            qq = q.unsqueeze(-2).expand(B, self.h, T, T, self.hd)
            kk = k.unsqueeze(-3).expand(B, self.h, T, T, self.hd)
            if self.mode == 'all':
                parts = [qq, kk]
                diff = qq - kk
                if 'prod' not in self.drop:
                    parts.append(qq * kk)
                if 'diff2' not in self.drop:
                    parts.append(diff * diff)
                if 'absdiff' not in self.drop:
                    parts.append(diff.abs())
                if 'norm' not in self.drop:
                    parts.append(qq.norm(dim=-1, keepdim=True))
                    parts.append(kk.norm(dim=-1, keepdim=True))
                feats = torch.cat(parts, -1)
            else:
                feats = torch.cat([qq, kk], -1)
            corr = self.g2(F.gelu(self.g1(feats))).squeeze(-1)
            score = corr if self.mode == 'mlp' else dot + corr
            if self.mode == 'all' and 'relpos' not in self.drop:
                idx = torch.arange(T, device=x.device)
                rel = (idx[:, None] - idx[None, :]) + T - 1
                score = score + self.rel_bias[:, rel].unsqueeze(0)
        else:
            score = dot
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        att = torch.softmax(score.masked_fill(mask, float('-inf')), dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, self.d)
        out = self.proj(o)
        if return_stats:
            with torch.no_grad():
                ent = float((-(att.clamp_min(1e-12).log() * att).sum(-1)).mean())
                dz = float(dot.std())
                cz = float(corr.std()) if corr is not None else 0.0
            return out, {'ent': ent, 'dot_std': dz, 'corr_std': cz}
        return out


class Block(nn.Module):
    def __init__(self, cfg, mode, drop=''):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attn(cfg, mode, drop=drop)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.mlp_mult * cfg.d_model)
        self.fc2 = nn.Linear(cfg.mlp_mult * cfg.d_model, cfg.d_model)

    def forward(self, x, return_stats=False):
        if return_stats:
            a, st = self.attn(self.ln1(x), return_stats=True)
            x = x + a
            x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
            return x, st
        x = x + self.attn(self.ln1(x))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, cfg, mode='dot', drop=''):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos = nn.Embedding(cfg.block, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, mode, drop) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)

    def forward(self, idx, return_stats=False):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        if return_stats:
            sts = []
            for b in self.blocks:
                x, st = b(x, return_stats=True)
                sts.append(st)
            return self.ln_f(x) @ self.tok.weight.t(), sts
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x) @ self.tok.weight.t()
