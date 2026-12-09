# -*- coding: utf-8 -*-
"""补上缺失的基准：传统【单行 d 维向量】标准多头注意力 LM。

之前所有实验都是矩阵版（r×d），从没跑过单行基准，所以无法判断
"逐行注意力差"到底是相对谁差。

三种模型对照，**参数量尽量对齐**，同一数据/步数/seed/batch/block：
  A. 单行 1×d 标准 MHA        (d=64, H=4/8)     ← 真正的传统结构基准
  B. 单行 1×256 标准 MHA      (d=256, H=8)      ← 单行但语义维度等同 4×64
  C. 矩阵 16×64 标量注意力                      ← 原项目做法（已知最好）
"""
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_depth_collapse import load_poems, build_char_vocab, make_batches, DEV  # noqa
from exp_r_only import ROnlyLM, count_params  # noqa


class StdLM(nn.Module):
    """传统结构：单行 d 维向量语义 + 标准多头注意力。"""

    def __init__(self, vocab, d, n_blocks=2, p=200, p_out=256,
                 mlp_hidden=256, n_heads=8, max_len=256, dropout=0.1):
        super().__init__()
        self.vocab, self.d = vocab, d
        nh = d // n_heads
        self.H, self.nh = n_heads, nh
        # 嵌入：与矩阵版对齐（低秩瓶颈 p -> p_out -> d）
        self.tok = nn.Embedding(vocab, p)
        self.emb_up = nn.Linear(p, p_out, bias=False)
        self.emb_v = nn.Linear(p_out, d, bias=False)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float) *
                        (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.register_buffer("pos", pe, persistent=False)
        self.ln1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_blocks)])
        self.ln2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_blocks)])
        self.q_ = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_blocks)])
        self.k_ = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_blocks)])
        self.v_ = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_blocks)])
        self.o_ = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_blocks)])
        self.f1 = nn.ModuleList([nn.Linear(d, mlp_hidden) for _ in range(n_blocks)])
        self.f2 = nn.ModuleList([nn.Linear(mlp_hidden, d) for _ in range(n_blocks)])
        self.drop = nn.Dropout(dropout)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids, cm=None):
        B, T = ids.shape
        x = self.emb_v(self.emb_up(self.tok(ids))) + self.pos[:T][None]
        if cm is None:
            cm = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                       device=ids.device), 1)[None].expand(B, T, T)
        for i in range(len(self.ln1)):
            h = self.ln1[i](x)
            q = self.q_[i](h).view(B, T, self.H, self.nh).transpose(1, 2)
            k = self.k_[i](h).view(B, T, self.H, self.nh).transpose(1, 2)
            v = self.v_[i](h).view(B, T, self.H, self.nh).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.nh)
            att = att.masked_fill(cm[:, None], float("-inf")).softmax(-1)
            hh = (att @ v).transpose(1, 2).reshape(B, T, self.d)
            x = x + self.drop(self.o_[i](hh))
            x = x + self.drop(self.f2[i](F.gelu(self.f1[i](self.ln2[i](x)))))
        return self.head(self.ln_f(x))


def run(model, V, tr, va, stoi, steps, batch, block, lr=6e-4, seed=0):
    torch.manual_seed(seed)
    random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    warm = max(20, int(steps * 0.06))
    g = random.Random(seed + 1)
    gen = make_batches(tr, stoi, block, batch, g, steps)
    t0 = time.time()
    rl = 0.0
    for i, (x, y) in enumerate(gen):
        x, y = x.to(DEV), y.to(DEV)
        lr_now = lr * (i + 1) / warm if i < warm else \
            lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - warm) /
                                                  max(1, steps - warm))))
        for gg in opt.param_groups:
            gg["lr"] = lr_now
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        rl += loss.item()
    model.eval()
    vg = random.Random(999)
    tl = 0.0
    cor = n = k = 0
    with torch.no_grad():
        for vx, vy in make_batches(va, stoi, block, 16, vg, 8):
            vx, vy = vx.to(DEV), vy.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                o = model(vx)
                tl += F.cross_entropy(o.reshape(-1, V), vy.reshape(-1)).item()
            cor += (o.argmax(-1) == vy).sum().item()
            n += vy.numel()
            k += 1
    model.train()
    return {"params": count_params(model), "train_loss": round(rl / steps, 4),
            "val_loss": round(tl / k, 4), "val_ppl": round(math.exp(tl / k), 2),
            "val_acc": round(cor / n, 4), "secs": round(time.time() - t0, 1)}


poems = load_poems(380000)
stoi, itos = build_char_vocab(poems, max_vocab=2500)
V = len(itos)
tr, va = poems[:-300], poems[-300:]
STEPS, BATCH, BLOCK = 2019, 64, 128
print(f"vocab={V} steps={STEPS} batch={BATCH} block={BLOCK} "
      f"tokens={STEPS*BATCH*BLOCK/1e6:.1f}M")
print(f"{'模型':<34}{'参数':>11}{'train':>9}{'val':>9}{'ppl':>9}{'acc':>8}{'秒':>7}")
print("-" * 90)

# A. 单行基准
for d, H in ((64, 4), (64, 8), (256, 8)):
    m = StdLM(V, d, n_blocks=2, n_heads=H).to(DEV)
    r = run(m, V, tr, va, stoi, STEPS, BATCH, BLOCK)
    print(f"{f'A 单行 1x{d} std MHA (H={H},nh={d//H})':<34}{r['params']:>11,}"
          f"{r['train_loss']:>9.4f}{r['val_loss']:>9.4f}{r['val_ppl']:>9.2f}"
          f"{r['val_acc']*100:>7.2f}%{r['secs']:>7.0f}", flush=True)
    del m
    torch.cuda.empty_cache()

# C. 矩阵 + 标量注意力（原项目做法，已知最好）
for rr in (16,):
    m = ROnlyLM(V, rr, 64, n_blocks=2, p=200, p_out=256, mlp_hidden=256,
                n_heads=8, norm="row", row_attn=False).to(DEV)
    r = run(m, V, tr, va, stoi, STEPS, BATCH, BLOCK)
    print(f"{f'C 矩阵 {rr}x64 标量注意力 (H=8)':<34}{r['params']:>11,}"
          f"{r['train_loss']:>9.4f}{r['val_loss']:>9.4f}{r['val_ppl']:>9.2f}"
          f"{r['val_acc']*100:>7.2f}%{r['secs']:>7.0f}", flush=True)
    del m
    torch.cuda.empty_cache()
