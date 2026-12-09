# -*- coding: utf-8 -*-
"""TinyShakespeare experiment: attention over the *nonlinear response maps*.

Block:
    z   = LN(x)
    F   = corr(M1, A)            A = z reshaped, per-token kernel
    H   = GELU(F) + MLP(.)       response maps, C x s x s per token
    W   = softmax(q(z) k(z)^T)   causal
    Mix = W @ H                  attention blends feature maps, not codes
    Y   = corr(M2, Mix)          readout back to n x n
    x   = x + gamma * Y
"""
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Cfg:
    vocab = 65
    block = 64
    n = 14
    N = 196
    m = 87
    stride1 = 1
    stride2 = 1
    C = 6
    L = 7
    qk = 49
    latent_hidden = 24

    @property
    def s(self):
        return (self.m - self.n) // self.stride1 + 1

    def check(self):
        assert (self.m - self.n) % self.stride1 == 0
        assert (self.m - self.s) % self.stride2 == 0
        assert (self.m - self.s) // self.stride2 + 1 == self.n


class LN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.layer_norm(x, self.w.shape, self.w, None, 1e-5)


class MemAttnBlock(nn.Module):
    def __init__(self, cfg, mode='mem'):
        super().__init__()
        self.cfg = cfg
        self.mode = mode
        self.ln = LN(cfg.N)
        self.M1 = nn.Parameter(torch.empty(cfg.C, cfg.m, cfg.m))
        self.M2 = nn.Parameter(torch.empty(cfg.C, cfg.m, cfg.m))
        nn.init.normal_(self.M1, 0.0, 1.0 / math.sqrt(cfg.N))
        nn.init.normal_(self.M2, 0.0, 1.0 / math.sqrt(cfg.s * cfg.s))
        self.q = nn.Linear(cfg.N, cfg.qk, bias=False)
        self.k = nn.Linear(cfg.N, cfg.qk, bias=False)
        if mode == 'std':
            self.v = nn.Linear(cfg.N, cfg.qk, bias=False)
            self.out = nn.Linear(cfg.qk, cfg.N, bias=False)
            self.ln2 = LN(cfg.N)
        self.lat_in = nn.Conv2d(cfg.C, cfg.latent_hidden, 1)
        self.lat_out = nn.Conv2d(cfg.latent_hidden, cfg.C, 1)
        nn.init.zeros_(self.lat_out.weight)
        nn.init.zeros_(self.lat_out.bias)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, T, N = x.shape
        cfg = self.cfg
        if self.mode == 'std':
            z0 = self.ln(x)
            q = self.q(z0)
            k = self.k(z0)
            v = self.v(z0)
            mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
            s = (q @ k.transpose(1, 2) / math.sqrt(cfg.qk)).masked_fill(~mask, float('-inf'))
            w = torch.softmax(s, dim=-1)
            x = x + self.out(w @ v)
        z = self.ln2(x) if self.mode == 'std' else self.ln(x)
        codes = z.reshape(B * T, N)
        p1 = F.unfold(self.M1.unsqueeze(0), kernel_size=cfg.n, stride=cfg.stride1)
        p1 = p1.reshape(cfg.C, cfg.n * cfg.n, cfg.s * cfg.s)
        p2 = F.unfold(self.M2.unsqueeze(0), kernel_size=cfg.s, stride=cfg.stride2)
        p2 = p2.reshape(cfg.C, cfg.s * cfg.s, cfg.n * cfg.n)
        f = torch.einsum('sn,cno->sco', codes, p1).reshape(B * T, cfg.C, cfg.s, cfg.s)
        h0 = F.gelu(f)
        h = h0 + self.lat_out(F.gelu(self.lat_in(h0)))
        h = h.reshape(B, T, cfg.C, cfg.s, cfg.s)
        q = self.q(z)
        k = self.k(z)
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        s = (q @ k.transpose(1, 2) / math.sqrt(cfg.qk)).masked_fill(~mask, float('-inf'))
        w = torch.softmax(s, dim=-1)
        mixed = torch.einsum('bij,bjcxy->bicxy', w, h)
        y = torch.einsum('scn,cno->sco', mixed.reshape(B * T, cfg.C, cfg.s * cfg.s), p2)
        y = y.sum(1) / math.sqrt(cfg.C)
        return x + self.gamma * y.reshape(B, T, N)


class MemAttnGPT(nn.Module):
    def __init__(self, cfg, seed=1337):
        super().__init__()
        cfg.check()
        self.cfg = cfg
        torch.manual_seed(seed)
        self.tok = nn.Embedding(cfg.vocab, cfg.N)
        self.pos = nn.Embedding(cfg.block, cfg.N)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)
        self.mode = os.environ.get('MODE', 'mem')
        self.blocks = nn.ModuleList([MemAttnBlock(cfg, self.mode) for _ in range(cfg.L)])
        self.ln_f = LN(cfg.N)
        for p in self.parameters():
            pass

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x) @ self.tok.weight.t()


def load_data(path, block):
    text = open(path, encoding='utf-8').read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], block


def get_batch(data, block, batch, gen, device):
    ix = torch.randint(len(data) - block - 1, (batch,), generator=gen)
    x = torch.stack([data[i:i + block] for i in ix]).to(device)
    y = torch.stack([data[i + 1:i + 1 + block] for i in ix]).to(device)
    return x, y


def evaluate(model, data, block, batch, iters, gen, device):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for _ in range(iters):
            x, y = get_batch(data, block, batch, gen, device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
            tot += F.cross_entropy(logits.float().reshape(-1, model.cfg.vocab), y.reshape(-1)).item()
    model.train()
    return tot / iters


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    lr = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
    device = 'cuda'
    cfg = Cfg()
    cfg.check()
    model = MemAttnGPT(cfg).to(device)
    npar = sum(p.numel() for p in model.parameters())
    mem = sum(p.numel() for blk in model.blocks for p in (blk.M1, blk.M2))
    att = sum(p.numel() for blk in model.blocks for p in (blk.q.weight, blk.k.weight))
    print('params %d | memory %d (%.1f%% of mem+attn) | s=%d stride=(%d,%d)'
          % (npar, mem, 100.0 * mem / (mem + att), cfg.s, cfg.stride1, cfg.stride2), flush=True)
    tr, va, block = load_data('/root/convmem/data/tinyshakespeare/input.txt', cfg.block)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    gen = torch.Generator().manual_seed(0)
    warmup = 100
    t0 = time.time()
    for step in range(steps):
        if step < warmup:
            cur_lr = lr * (step + 1) / warmup
        else:
            p = (step - warmup) / max(1, steps - warmup)
            cur_lr = 1e-4 + 0.5 * (lr - 1e-4) * (1 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g['lr'] = cur_lr
        x, y = get_batch(tr, block, 12, gen, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0 or step == steps - 1:
            print('step %d | loss %.4f | %.1fs' % (step, loss.item(), time.time() - t0), flush=True)
    val = evaluate(model, va, block, 12, 20, gen, device)
    print('FINAL step %d | val %.4f | ppl %.2f | %.1fs' % (steps, val, math.exp(val), time.time() - t0))


if __name__ == '__main__':
    main()
