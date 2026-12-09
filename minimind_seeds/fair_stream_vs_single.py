# -*- coding: utf-8 -*-
"""四流 vs 单流：MLP/注意力的结构**逐层同构**，唯一差别是词表宽度

基线    : 词表 d=128，单流，L=4 个 StreamBlock
四流    : 词表 4d=512，切 4 段各 d=128，每段过同一个 StreamBlock，最后拼回 512

因为 blocks 复用同一个 StreamBlock 实现，所以两边**每个 block 的参数完全相同**，
总参数差 = tok + wpe + nf，也就是用户说的"词表变四倍"那部分。
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fourstream import FourStreamLM, StreamBlock          # noqa: E402

DATA = r"C:\Users\34318\Desktop\embedding is all you need\matrix_param_study\data\tinyshakespeare\input.txt"


class SingleStreamLM(nn.Module):
    """单流基线：与 FourStreamLM 唯一差别是流数=1、词表宽=d"""

    def __init__(self, vocab, d=128, n_blocks=4, n_head=4, ctx=128):
        super().__init__()
        self.vocab, self.d = vocab, d
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        self.wpe = nn.Embedding(ctx, d)
        nn.init.normal_(self.wpe.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([StreamBlock(d, n_head) for _ in range(n_blocks)])
        from fourstream import RMS
        self.nf = RMS(d)

    def forward(self, ids):
        B, T = ids.shape
        x = self.tok(ids) + self.wpe(torch.arange(T, device=ids.device))[None]
        x = x[:, None]                                   # (B,1,T,d)
        for b in self.blocks:
            x = b(x)
        y = x[:, 0]                                      # (B,T,d)
        return torch.einsum("btd,vd->btv", self.nf(y), self.tok.weight)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def param_report(a, b):
    def grp(m):
        g = {}
        for n, p in m.named_parameters():
            k = "tok" if n.startswith("tok") else ("wpe" if n.startswith("wpe")
                                                   else ("blocks" if n.startswith("blocks") else "nf"))
            g[k] = g.get(k, 0) + p.numel()
        return g
    ga, gb = grp(a), grp(b)
    print("  组        单流 d=128      四流 4x128        差")
    for k in ("tok", "wpe", "blocks", "nf"):
        print(f"  {k:<9} {ga.get(k,0):>11,} {gb.get(k,0):>13,} {gb.get(k,0)-ga.get(k,0):>+11,}")
    print(f"  {'合计':<9} {sum(ga.values()):>11,} {sum(gb.values()):>13,} "
          f"{sum(gb.values())-sum(ga.values()):>+11,}")
    ok = ga["blocks"] == gb["blocks"]
    print(f"  逐块同构检查: blocks 参数 {'SAME' if ok else 'DIFFERENT'}")
    return ok


def run(tag, build, tr, va, V, T, B, steps, lr, dev):
    torch.manual_seed(0)
    m = build().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0)
    t0 = time.time()
    first = None
    for s in range(steps):
        idx = rng.integers(0, len(tr) - T - 1, size=B)
        b = torch.as_tensor(np.stack([tr[i:i + T + 1] for i in idx])).long().to(dev)
        lg = m(b[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, V), b[:, 1:].reshape(-1))
        if s == 0:
            first = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
    m.eval()
    tot = 0.0
    with torch.no_grad():
        rng2 = np.random.default_rng(1)
        for _ in range(20):
            i = rng2.integers(0, len(va) - T - 2)
            b = torch.as_tensor(va[i:i + T + 1]).long().to(dev)[None]
            lg = m(b[:, :-1])
            tot += F.cross_entropy(lg.reshape(-1, V), b[:, 1:].reshape(-1)).item()
    v = tot / 20
    print(f"  {tag:<22} 参数 {m.n_params():>9,}  初始loss {first:5.2f}  "
          f"val {v:.4f}  ppl {math.exp(v):6.2f}  {time.time()-t0:>4.0f}s", flush=True)
    return v


if __name__ == "__main__":
    steps, T, B, L, lr, dev = 800, 128, 16, 4, 3e-3, "cuda"
    txt = open(DATA, encoding="utf-8").read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in txt], dtype=np.int64)
    n = int(len(ids) * 0.9)
    tr, va, V = ids[:n], ids[n:], len(chars)

    single = SingleStreamLM(V, d=128, n_blocks=L, n_head=4, ctx=T)
    four = FourStreamLM(V, d=128, n_stream=4, n_blocks=L, n_head=4, ctx=T)
    print(f"  === {steps} 步  TinyShakespeare  词表 {V}  深度 L={L}  单流宽 d=128 ===")
    if not param_report(single, four):
        sys.exit("  逐块参数不同，比较无效")

    a = run("单流基线 d=128", lambda: SingleStreamLM(V, d=128, n_blocks=L, n_head=4, ctx=T),
            tr, va, V, T, B, steps, lr, dev)
    b = run("四流 4x128", lambda: FourStreamLM(V, d=128, n_stream=4, n_blocks=L, n_head=4, ctx=T),
            tr, va, V, T, B, steps, lr, dev)
    print(f"\n  差（四流 − 单流） = {b-a:+.4f}   "
          f"{'四流更好' if b < a else '单流更好'}")
