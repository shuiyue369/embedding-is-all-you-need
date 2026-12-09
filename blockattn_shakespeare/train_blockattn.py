# -*- coding: utf-8 -*-
"""块间注意力（Block Attn）快速实验 · TinyShakespeare

思路：同一个 token，把每个 block 的最终结果（残差加过、归一化之后）存起来；
      第 l 个 block 的输入可以对这些历史 block 结果做一次注意力，
      因果限制：只能用 block 0..l-1 的结果，看不到后面。

对比两臂：base（标准 GPT） vs blk（加块间注意力）。
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)

DATA = os.path.join(os.path.dirname(__file__), "..", "matrix_param_study",
                    "data", "tinyshakespeare", "input.txt")
CTX = 128
D = 128
L = int(os.environ.get("BAL", "12"))
H = 4
STEPS = 800
BS = 16
LR = 1e-3


def load():
    txt = open(DATA, encoding="utf-8").read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in txt], dtype=np.int64)
    n = int(len(ids) * 0.9)
    return ids[:n], ids[n:], len(chars)


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q = q.view(B, T, self.h, self.hd).transpose(1, 2)
        k = k.view(B, T, self.h, self.hd).transpose(1, 2)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(o.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, h)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class BlockMix(nn.Module):
    """块间因果注意力：query=上一个 block 的归一化结果，key/value=历史 block 结果。"""

    def __init__(self, d, h=4):
        super().__init__()
        self.h, self.hd = h, d // h
        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.proj = nn.Linear(d, d)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, q_in, hist):
        """q_in:(B,T,d)  hist:(B,T,n,d) 仅用前 n 个 block"""
        B, T, d = q_in.shape
        n = hist.shape[2]
        q = self.wq(q_in).view(B, T, self.h, self.hd).permute(0, 2, 1, 3)
        k = self.wk(hist).view(B, T, n, self.h, self.hd).permute(0, 3, 1, 4, 2)
        v = self.wv(hist).view(B, T, n, self.h, self.hd).permute(0, 3, 1, 4, 2)
        # k,v: (B,H,T,hd,n) → 注意力在 n 轴上，全部可见（块间因果已由 hist 只含 l-1 保证）
        att = (q.unsqueeze(-1) * k).sum(3) / math.sqrt(self.hd)      # (B,H,T,n)
        att = att.softmax(-1)
        o = (att.unsqueeze(3) * v).sum(-1)                            # (B,H,T,hd)
        o = o.permute(0, 2, 1, 3).reshape(B, T, d)
        return self.alpha * self.proj(o)


class GPT(nn.Module):
    def __init__(self, vocab, use_blk=False):
        super().__init__()
        self.use_blk = use_blk
        self.wte = nn.Embedding(vocab, D)
        self.wpe = nn.Embedding(CTX, D)
        self.blocks = nn.ModuleList([Block(D, H) for _ in range(L)])
        self.lns = nn.ModuleList([nn.LayerNorm(D) for _ in range(L)])
        # 单个 BlockMix 跨层共享，缩小参数量差距
        self.mix = BlockMix(D, 4) if use_blk else None
        self.lnf = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))[None]
        hist = []
        for l, blk in enumerate(self.blocks):
            if self.use_blk and l > 0:
                h = torch.stack(hist, dim=2)                  # (B,T,l,d)
                x = x + self.mix(self.lns[l - 1](x), h)
            x = blk(x)
            if self.use_blk:
                hist.append(self.lns[l](x))                   # 该 block 的归一化结果
        return self.head(self.lnf(x))


def run(use_blk, seed=1337, steps=STEPS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, V = load()
    m = GPT(V, use_blk)
    npar = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps,
                                                pct_start=0.05)
    tag = "blk" if use_blk else "base"
    print(f"  [{tag}] 参数 {npar:,}", flush=True)
    va_x = torch.tensor(va[:CTX * 40].reshape(40, CTX))
    t0 = time.time()
    for step in range(steps):
        i = np.random.randint(0, len(tr) - CTX - 1, size=BS)
        xb = torch.tensor(np.stack([tr[j:j + CTX] for j in i]))
        yb = torch.tensor(np.stack([tr[j + 1:j + CTX + 1] for j in i]))
        logits = m(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            m.eval()
            with torch.no_grad():
                vl = 0
                for k in range(0, 40, 8):
                    lb = m(va_x[k:k + 8])
                    vl += F.cross_entropy(lb[:, :-1].reshape(-1, lb.size(-1)),
                                          va_x[k:k + 8, 1:].reshape(-1)).item()
                vl /= 5
            m.train()
            print(f"  [{tag}] step {step:>4}  train {loss.item():.4f}  val {vl:.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)
    return vl


if __name__ == "__main__":
    t = time.time()
    print("=== base ===")
    vb = run(False)
    print("=== blk ===")
    vk = run(True)
    print(f"\n  base val {vb:.4f}   blk val {vk:.4f}   差(blk-base) {vk-vb:+.4f}")
    print(f"  总耗时 {time.time()-t:.0f} 秒")
