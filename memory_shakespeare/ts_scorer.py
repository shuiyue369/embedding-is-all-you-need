"""Pairwise neural scorer for attention: dot / mlp / residual."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ts_patch import Cfg, Mem


class ScorerAttn(nn.Module):
    def __init__(self, cfg, mode='dot', hidden=32):
        super().__init__()
        self.mode = mode
        self.h = cfg.n_head
        self.d = cfg.d_attn
        self.hd = self.d // self.h
        self.qkv = nn.Linear(cfg.N, 3 * cfg.d_attn, bias=False)
        self.proj = nn.Linear(cfg.d_attn, cfg.N, bias=False)
        # pairwise scorer: [q, k] -> hidden -> 1
        self.g1 = nn.Linear(2 * self.hd, hidden, bias=True)
        self.g2 = nn.Linear(hidden, 1, bias=True)
        with torch.random.fork_rng():
            torch.manual_seed(998)
            nn.init.normal_(self.g1.weight, std=0.02)
            nn.init.zeros_(self.g1.bias)
            if mode == 'mlp':
                nn.init.normal_(self.g2.weight, std=0.02)
            else:
                nn.init.zeros_(self.g2.weight)
            nn.init.zeros_(self.g2.bias)
        if mode == 'dot':
            for p in (self.g1.weight, self.g1.bias, self.g2.weight, self.g2.bias):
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
            pair = torch.cat([qq, kk], dim=-1)
            corr = self.g2(F.gelu(self.g1(pair))).squeeze(-1)
            score = corr if self.mode == 'mlp' else dot + corr
        else:
            score = dot
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        score = score.masked_fill(mask, float('-inf'))
        att = torch.softmax(score, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, self.d)
        out = self.proj(o)
        if return_stats:
            with torch.no_grad():
                ent = (-(att.clamp_min(1e-12).log() * att).sum(-1)).mean()
                dz = float(dot.std())
                cz = float(corr.std()) if corr is not None else 0.0
            return out, {'ent': float(ent), 'dot_std': dz, 'corr_std': cz}
        return out


class Model(nn.Module):
    def __init__(self, cfg, mode='dot', with_scorer=True):
        super().__init__()
        self.mode = mode
        self.tok = nn.Embedding(cfg.vocab, cfg.N)
        self.pos = nn.Embedding(cfg.block, cfg.N)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)
        self.ln_attn = nn.LayerNorm(cfg.N)
        self.ln_attn.bias = None
        self.attn = ScorerAttn(cfg, mode)
        self.ln_mem = nn.LayerNorm(cfg.N)
        self.ln_mem.bias = None
        self.mem = Mem(cfg)
        self.ln_f = nn.LayerNorm(cfg.N)
        self.ln_f.bias = None
        self.eta_attn = nn.Parameter(torch.tensor(1.0))
        self.eta_mem = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, idx, return_stats=False):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        if return_stats:
            a, st = self.attn(self.ln_attn(x), return_stats=True)
            u = x + self.eta_attn * a
            r = self.mem(self.ln_mem(u), None, 'off')
            x = u + self.eta_mem * self.gamma * r
            return self.ln_f(x) @ self.tok.weight.t(), st
        u = x + self.eta_attn * self.attn(self.ln_attn(x))
        r = self.mem(self.ln_mem(u), None, 'off')
        x = u + self.eta_mem * self.gamma * r
        return self.ln_f(x) @ self.tok.weight.t()
