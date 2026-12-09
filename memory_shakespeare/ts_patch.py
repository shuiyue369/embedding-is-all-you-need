"""TinyShakespeare: causal token attention + within-token patch self-attention."""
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
    n = 13
    N = 169
    C = 5
    m = 221
    stride = 13
    d_attn = 170
    n_head = 5
    patch_dim = 48
    patch_heads = 2
    patch_size = 16
    qk_init = 0.02
    qk_center = False

    @property
    def s(self):
        return (self.m - self.n) // self.stride + 1


def wln(d):
    m = nn.LayerNorm(d)
    m.bias = None
    return m


class Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.qkv = nn.Linear(cfg.N, 3 * cfg.d_attn, bias=False)
        self.proj = nn.Linear(cfg.d_attn, cfg.N, bias=False)
        self.h = cfg.n_head
        self.d = cfg.d_attn

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q = q.view(B, T, self.h, -1).transpose(1, 2)
        k = k.view(B, T, self.h, -1).transpose(1, 2)
        v = v.view(B, T, self.h, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, self.d)
        return self.proj(a)


class PatchBranch(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dp, nh = cfg.patch_dim, cfg.patch_heads
        self.mix = nn.Conv2d(cfg.C, dp, 1, bias=True)
        self.emb = nn.Parameter(torch.empty(cfg.patch_size, dp))
        self.ln1 = wln(dp)
        self.qkv = nn.Linear(dp, 3 * dp, bias=True)
        self.proj = nn.Linear(dp, dp, bias=True)
        self.ln2 = wln(dp)
        self.out = nn.Linear(dp, cfg.C, bias=True)
        self.h = nh
        self.hd = dp // nh

    def init_patch(self, qk_init=0.02):
        with torch.random.fork_rng():
            torch.manual_seed(999)
            nn.init.normal_(self.mix.weight, std=0.02)
            nn.init.zeros_(self.mix.bias)
            nn.init.normal_(self.emb, std=0.02)
            nn.init.normal_(self.qkv.weight, std=0.02)
            nn.init.zeros_(self.qkv.bias)
            nn.init.normal_(self.proj.weight, std=0.02)
            nn.init.zeros_(self.proj.bias)
            nn.init.ones_(self.ln1.weight)
            nn.init.ones_(self.ln2.weight)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            if qk_init != 0.02:
                dp = self.qkv.weight.shape[0] // 3
                nn.init.normal_(self.qkv.weight[:dp], std=qk_init)
                nn.init.normal_(self.qkv.weight[dp:2 * dp], std=qk_init)

    def forward(self, h0, return_attn=False):
        S, C, s, _ = h0.shape
        x = F.gelu(self.mix(h0))                       # [S,48,17,17]
        x = F.adaptive_avg_pool2d(x, (4, 4))           # [S,48,4,4]
        z = x.flatten(2).transpose(1, 2)               # [S,16,48] row-major
        z = z + self.emb[None]
        zn = self.ln1(z)
        if getattr(self, 'qk_center', False):
            znc = zn - zn.mean(dim=1, keepdim=True)
            znc = F.normalize(znc, dim=-1) * math.sqrt(self.cfg.patch_dim)
            qk_vec = self.qkv(znc)[..., :2 * self.h * self.hd]
            v_vec = self.qkv(zn)[..., 2 * self.h * self.hd:]
            qkv = torch.cat([qk_vec, v_vec], dim=-1)
        else:
            qkv = self.qkv(zn)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(S, -1, self.h, self.hd).transpose(1, 2)
        k = k.view(S, -1, self.h, self.hd).transpose(1, 2)
        v = v.view(S, -1, self.h, self.hd).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.hd), dim=-1)
        o = (att @ v).transpose(1, 2).reshape(S, -1, self.h * self.hd)
        z1 = z + self.proj(o)
        y = self.out(self.ln2(z1))                      # [S,16,5]
        y = y.transpose(1, 2).reshape(S, C, 4, 4)
        delta = F.interpolate(y, size=(s, s), mode='bilinear', align_corners=False)
        if return_attn:
            return delta, att
        return delta


class Mem(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.C, self.n, self.m, self.st = cfg.C, cfg.n, cfg.m, cfg.stride
        self.s = cfg.s
        self.M1 = nn.Parameter(torch.randn(cfg.C, cfg.m, cfg.m) / cfg.n)
        self.M2 = nn.Parameter(torch.randn(cfg.C, cfg.m, cfg.m) / self.s)
        self.temp1 = nn.Parameter(torch.full((cfg.C,), float(cfg.n)))
        self.temp2 = nn.Parameter(torch.full((cfg.C,), float(self.s)))
        self.w1 = nn.Linear(self.s * self.s, self.s * self.s, bias=True)
        self.w2 = nn.Linear(self.s * self.s, self.s * self.s, bias=True)
        nn.init.normal_(self.w1.weight, std=1.0 / self.s)
        nn.init.normal_(self.w2.weight, std=1.0 / self.s)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.bias)

    def forward(self, z, patch=None, mode='off', return_attn=False):
        B, T, _ = z.shape
        S = B * T
        C, n, s, st = self.C, self.n, self.s, self.st
        A = F.normalize(z.reshape(S, n * n), dim=1)
        p1 = F.unfold(self.M1.unsqueeze(1), kernel_size=n, stride=st)
        m1n = p1.pow(2).sum(1).sqrt().clamp_min(1e-8)
        f = torch.einsum('sk,ckp->scp', A, p1) / m1n[None] * self.temp1[None, :, None]
        h0 = F.gelu(f)
        att = None
        if mode == 'on':
            hmap = h0.reshape(S, C, s, s)
            if return_attn:
                delta, att = patch(hmap, return_attn=True)
            else:
                delta = patch(hmap)
            h0 = h0 + delta.reshape(S, C, s * s)
        h = F.gelu(self.w1(h0))
        h = self.w2(h)
        hn = h.pow(2).sum(2).sqrt().clamp_min(1e-8)
        p2 = F.unfold(self.M2.unsqueeze(1), kernel_size=s, stride=s)
        m2n = p2.pow(2).sum(1).sqrt().clamp_min(1e-8)
        y = torch.einsum('scp,cpo->sco', h, p2) / (hn[:, :, None] * m2n[None])
        y = y * self.temp2[None, :, None]
        out = y.sum(1) / math.sqrt(C)
        out = out.reshape(B, T, n * n)
        return (out, att) if return_attn else out


class Model(nn.Module):
    def __init__(self, cfg, mode='off', with_patch=True):
        super().__init__()
        self.mode = mode
        self.tok = nn.Embedding(cfg.vocab, cfg.N)
        self.pos = nn.Embedding(cfg.block, cfg.N)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)
        self.ln_attn = wln(cfg.N)
        self.attn = Attn(cfg)
        self.ln_mem = wln(cfg.N)
        self.mem = Mem(cfg)
        self.ln_f = wln(cfg.N)
        self.eta_attn = nn.Parameter(torch.tensor(1.0))
        self.eta_mem = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(0.1))
        self.patch = None
        if with_patch:
            self.patch = PatchBranch(cfg)
            self.patch.qk_center = bool(getattr(cfg, 'qk_center', False))
            self.patch.init_patch(getattr(cfg, 'qk_init', 0.02))
            if mode == 'off':
                for p in self.patch.parameters():
                    p.requires_grad_(False)

    def forward(self, idx, return_attn=False):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        u = x + self.eta_attn * self.attn(self.ln_attn(x))
        if return_attn:
            r, att = self.mem(self.ln_mem(u), self.patch, self.mode, return_attn=True)
        else:
            r = self.mem(self.ln_mem(u), self.patch, self.mode)
            att = None
        x = u + self.eta_mem * self.gamma * r
        x = self.ln_f(x)
        logits = x @ self.tok.weight.t()
        return (logits, att) if return_attn else logits
