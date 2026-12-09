# -*- coding: utf-8 -*-
"""按【原始 1×64 多头注意力】做基准，重新审视逐行注意力。

之前的诊断错误：拿"标量版"（r 行捆一起、头宽 r*nh）当基准。
正确基准应是 1×d：H 头、每头 nh=d/H —— 与 r 无关。

本脚本测三件事：
  A. 原始 std 注意力（1×d 向量，H 头，每头 nh）—— 真正的基准
  B. 逐行注意力（r×d，r*H 头，每头 nh）—— 与基准每头等宽
  C. 标量注意力（r×d，H 头，每头 r*nh 个元素求和）—— 原项目做法
在【同参数量、同 token 预算、同 seed、同数据】下比较。
"""
import json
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
from cls_understanding import BiStandardBlock  # noqa
from exp_depth_collapse import (load_poems, build_char_vocab,  # noqa
                                make_batches, DEV)
from exp_r_only import ROnlyLM, count_params  # noqa


class StdLM(nn.Module):
    """基准：标准 1×d 向量语义 + 标准多头注意力（cl_s_understanding 的 std block）。"""

    def __init__(self, vocab, d, n_blocks=2, p=200, p_out=256,
                 mlp_hidden=256, n_heads=8, max_len=256, dropout=0.1):
        super().__init__()
        self.vocab, self.d = vocab, d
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
        self.blocks = nn.ModuleList([
            BiStandardBlock(d, n_heads=n_heads, mlp_ratio=2.0, dropout=dropout)
            for _ in range(n_blocks)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids, cm=None):
        B, T = ids.shape
        x = self.emb_v(self.emb_up(self.tok(ids))) + self.pos[:T][None]
        if cm is None:
            cm = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                       device=ids.device), 1)[None].expand(B, T, T)
        for blk in self.blocks:
            x = _std_causal(blk, x, cm)
        x = self.ln_f(x)
        return self.head(x)


def _std_causal(blk, x, cm):
    """标准 block 的因果版（原 block 只吃 (B,T) padding mask）。"""
    B, T, d = x.shape
    h = blk.ln1(x)
    qkv = blk.qkv(h).view(B, T, 3, blk.H, blk.hd)
    q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
    att = (q @ k.transpose(-2, -1)) / math.sqrt(blk.hd)
    att = att.masked_fill(cm[:, None], float("-inf")).softmax(-1)
    h = (att @ v).transpose(1, 2).reshape(B, T, d)
    x = x + blk.drop(blk.proj(h))
    x = x + blk.drop(blk.fc2(F.gelu(blk.fc1(blk.ln2(x)))))
    return x


def run(model, V, tr, va, stoi, steps, batch, block, lr=6e-4, seed=0):
    torch.manual_seed(seed)
    random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    warm = max(20, int(steps * 0.06))
    g = random.Random(seed + 1)
    gen = make_batches(tr, stoi, block, batch, g, steps)
    t0 = time.time()
    run_loss = 0.0
    for i, (x, y) in enumerate(gen):
        x, y = x.to(DEV), y.to(DEV)
        p = i / max(1, steps)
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
        run_loss += loss.item()
    model.eval()
    vg = random.Random(999)
    tot = cor = n = 0
    tl = 0.0
    with torch.no_grad():
        for vx, vy in make_batches(va, stoi, block, 16, vg, 8):
            vx, vy = vx.to(DEV), vy.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                o = model(vx)
                tl += F.cross_entropy(o.reshape(-1, V), vy.reshape(-1)).item()
            cor += (o.argmax(-1) == vy).sum().item()
            n += vy.numel()
            tot += 1
    model.train()
    return {"params": count_params(model), "train_loss": round(run_loss / steps, 4),
            "val_loss": round(tl / tot, 4), "val_ppl": round(math.exp(tl / tot), 2),
            "val_acc": round(cor / n, 4), "secs": round(time.time() - t0, 1)}


def main():
    poems = load_poems(60000)
    stoi, itos = build_char_vocab(poems, max_vocab=2500)
    V = len(itos)
    tr, va = poems[:-300], poems[-300:]
    steps, batch, block = 800, 64, 128
    print(f"vocab={V} steps={steps} batch={batch} block={block} "
          f"tokens={steps*batch*block/1e6:.1f}M")
    print(f"{'模型':<26}{'参数':>10}{'train':>9}{'val':>9}{'ppl':>9}{'acc':>8}{'秒':>7}")

    # A. 基准：1×64 标准 MHA
    for d, H in ((64, 8), (256, 8)):
        m = StdLM(V, d, n_blocks=2, n_heads=H).to(DEV)
        r = run(m, V, tr, va, stoi, steps, batch, block)
        print(f"{f'A 基准 1x{d} std MHA(H={H})':<26}{r['params']:>10,}"
              f"{r['train_loss']:>9.4f}{r['val_loss']:>9.4f}{r['val_ppl']:>9.2f}"
              f"{r['val_acc']*100:>7.2f}%{r['secs']:>7.0f}")
        del m
        torch.cuda.empty_cache()

    # B. 逐行注意力 r×64，H=8（每头 nh=8，与基准等宽）
    for rr in (4, 8):
        m = ROnlyLM(V, rr, 64, n_blocks=2, p=200, p_out=256, mlp_hidden=256,
                    n_heads=8, norm="row", row_attn=True).to(DEV)
        r = run(m, V, tr, va, stoi, steps, batch, block)
        print(f"{f'B 逐行 {rr}x64 (r*H={rr*8}头,nh=8)':<26}{r['params']:>10,}"
              f"{r['train_loss']:>9.4f}{r['val_loss']:>9.4f}{r['val_ppl']:>9.2f}"
              f"{r['val_acc']*100:>7.2f}%{r['secs']:>7.0f}")
        del m
        torch.cuda.empty_cache()

    # C. 标量注意力 r×64，H=8（原项目做法）
    for rr in (4, 8):
        m = ROnlyLM(V, rr, 64, n_blocks=2, p=200, p_out=256, mlp_hidden=256,
                    n_heads=8, norm="row", row_attn=False).to(DEV)
        r = run(m, V, tr, va, stoi, steps, batch, block)
        print(f"{f'C 标量 {rr}x64 (H=8)':<26}{r['params']:>10,}"
              f"{r['train_loss']:>9.4f}{r['val_loss']:>9.4f}{r['val_ppl']:>9.2f}"
              f"{r['val_acc']*100:>7.2f}%{r['secs']:>7.0f}")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
