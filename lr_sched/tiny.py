"""Tiny GPT + an online reward-trained LR scheduler (TinyShakespeare)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Cfg:
    vocab = 65
    block = 64
    d = 64
    n_layer = 2
    n_head = 4
    ffn = 256


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.d = c.n_head, c.d
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.proj = nn.Linear(c.d, c.d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d, 2)
        q = q.view(B, T, self.h, -1).transpose(1, 2)
        k = k.view(B, T, self.h, -1).transpose(1, 2)
        v = v.view(B, T, self.h, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(a.transpose(1, 2).reshape(B, T, self.d))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d)
        self.attn = Attn(c)
        self.ln2 = nn.LayerNorm(c.d)
        self.fc1 = nn.Linear(c.d, c.ffn)
        self.fc2 = nn.Linear(c.ffn, c.d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.tok = nn.Embedding(c.vocab, c.d)
        self.pos = nn.Embedding(c.block, c.d)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith('proj.weight') or n.endswith('fc2.weight'):
                nn.init.normal_(p, std=0.02 / math.sqrt(2))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x) @ self.tok.weight.t()


def layer_stats(model, grads, prev_update, prev_grads):
    """7 numbers per layer: grad/param/update RMS, two cosines, ratios."""
    out = []
    g_all = math.sqrt(sum(float(g.pow(2).sum()) for g in grads.values()) /
                      sum(g.numel() for g in grads.values()) + 1e-12)
    for li in range(model.cfg.n_layer):
        names = [n for n, _ in model.named_parameters() if n.startswith('blocks.%d.' % li)]
        g = [grads[n] for n in names if n in grads]
        p = [dict(model.named_parameters())[n] for n in names]
        gr = math.sqrt(sum(float(x.pow(2).sum()) for x in g) / sum(x.numel() for x in g) + 1e-12)
        pr = math.sqrt(sum(float(x.pow(2).sum()) for x in p) / sum(x.numel() for x in p) + 1e-12)
        u = [prev_update[n] for n in names if n in prev_update]
        ur = math.sqrt(sum(float(x.pow(2).sum()) for x in u) / sum(x.numel() for x in u) + 1e-12) if u else 0.0
        pg = [prev_grads[n] for n in names if n in prev_grads]
        cos = 0.0
        if pg:
            a = torch.cat([x.reshape(-1) for x in g])
            b = torch.cat([x.reshape(-1) for x in pg])
            cos = float(F.cosine_similarity(a, b, dim=0))
        out += [math.log(gr + 1e-12), math.log(pr + 1e-12), math.log(ur + 1e-12),
                cos, ur / (pr + 1e-12), math.log((gr + 1e-12) / (g_all + 1e-12)), li / model.cfg.n_layer]
    return out


class Scheduler(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s):
        return self.net(s).squeeze(-1)
