# -*- coding: utf-8 -*-
"""消融：r 行要怎么样才会被真的用上？

现状（logs/_check_init.txt、results/lm_sweep.jsonl）：
  训练后行有效秩 ≈ 1（r=2 时 1.0/2，r=4 时 1.0/4），即 r 行退化成同一行；
  加 r 只带来 ≈0.02 nats（r=1 -> r=2）的收益，再加大没有收益。

根因（结构性的，不是实现 bug）：
  ① 权重在行间共享（用户 [30] 的要求，也是"参数量与 r 无关"的来源）；
  ② 行间唯一的差异来源是加性扰动，而每一层 RMSNorm 会把这个扰动的
     尺度重新归一化掉；
  ③ 读出头是"行求和"（用户 [10] 的"输出拼起来"），
     于是任何"所有行共同的分量"都会成为主项，行间差异被平均掉。

这里试三种"让行有可能分化"的最小改动，全部仍是 O(r·d) 的额外参数
（不引入 O(r·d²)，不破坏"参数量与 r 无关"）：

  A. per_row_gain   : 每行有自己的 RMSNorm gain（r×d 个参数）
  B. strong_qkv_bias: 逐行 QKV bias 放大到 0.5（原来 0.02）
  C. both

对照：baseline（row_scale=0.02，QKV bias 0.02，共享 gain）。
指标：2000 步后的 val_loss、行有效秩、行间余弦、逐行 logits 之间的差异。
"""
import argparse
import json
import math
import os
import random
import sys
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel import RowBlock, RowTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class RowTransformerV(RowTransformer):
    """带 per-row gain 开关的版本（其余完全一致）。

    gain_init: 逐行 gain 的初始化尺度。
      · 0.02  → 把每一行整体缩小 50 倍（会毁掉数值尺度，实测更差）
      · 1.00  → 保持尺度不变，只给每行一个**乘性**自由度
                （乘性参数不破坏行间对称：梯度会按行分别回流，
                 各行的 gain 从此走不同的路）
    """

    def __init__(self, *a, per_row_gain=False, gain_init=1.0, **kw):
        super().__init__(*a, **kw)
        self.per_row_gain = per_row_gain
        if per_row_gain:
            r, d = self.r, self.d
            for b in self.blocks:
                b.g1 = nn.Parameter(torch.ones(r, d) * gain_init)
                b.g2 = nn.Parameter(torch.ones(r, d) * gain_init)
            self.gf = nn.Parameter(torch.ones(r, d) * gain_init)

    def forward(self, ids, return_states=False):
        if not self.per_row_gain:
            return super().forward(ids, return_states)
        B, T = ids.shape
        r, d = self.r, self.d
        x = self.tok(ids)[:, :, None, :] + (self.row_emb * r ** -0.5)[None, None]
        states = []
        for blk in self.blocks:
            h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + blk.eps) \
                * blk.g1[None, None]
            bq, bk, bv = blk.row_qkv_bias.chunk(3, dim=-1)
            sh = (B, T, r, blk.H, blk.nh)
            q = (blk.q(h) + bq).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
            k = (blk.k(h) + bk).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
            v = (blk.v(h) + bv).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
            if blk.qk_norm:
                q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            att = torch.matmul(q, k.transpose(-1, -2)) * blk.nh ** -0.5
            m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            att = att.masked_fill(m, float("-inf")).float().softmax(-1)
            ctx = torch.matmul(att.to(v.dtype), v)
            ctx = ctx.reshape(B, r, blk.H, T, blk.nh).permute(0, 3, 1, 2, 4).reshape(B, T, r, d)
            x = x + blk.drop(blk.o(ctx))
            h2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + blk.eps) \
                * blk.g2[None, None]
            x = x + blk.drop(blk.fc2(F.gelu(blk.fc1(h2))))
            if return_states:
                states.append(x)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) \
            * self.gf[None, None]
        x = x.sum(dim=2) / r
        logits = torch.einsum("btd,vd->btv", x, self.tok.weight)
        return (logits, states) if return_states else logits


def metrics(m, ids):
    with torch.no_grad():
        x = m.tok(ids)[:, :, None, :] + (m.row_emb * m.r ** -0.5)[None, None]
        for blk in m.blocks:
            x = blk(x, causal=m.causal)
        r, d = m.r, m.d
        z = x.reshape(-1, r, d).float()
        zc = z - z.mean(1, keepdim=True)
        zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
        cos = ((c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
               / (c.shape[0] * r * (r - 1))).item() if r > 1 else float("nan")
        pr = float("nan")
        if r > 1:
            sv = torch.linalg.svdvals(zc)
            lam = sv ** 2
            pr = ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean().item()
        # 逐行贡献差异：把 r 行分别投影回词表（权重绑定，与训练时同一读出头）
        per = torch.einsum("brd,vd->brv", z, m.tok.weight)
        spread = (per - per.mean(1, keepdim=True)).abs().mean().item()
        scale = per.abs().mean().item()
    return cos, pr, spread, scale


def run(r, per_row_gain, bias_scale, steps=2000, lr=1.5e-3, batch=32, block=128,
        vocab=1000, poems=6000, seed=0, gain_init=1.0):
    pl = corpora.load_poems(poems)
    tr_p, va_p = pl[:-200], pl[-200:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    torch.manual_seed(seed)
    random.seed(seed)
    m = RowTransformerV(len(itos), d=256, r=r, n_blocks=2, n_heads=4, causal=True,
                        per_row_gain=per_row_gain, gain_init=gain_init).to(DEV)
    for b in m.blocks:
        torch.nn.init.normal_(b.row_qkv_bias, std=bias_scale * 64 ** -0.5)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95))
    warm = max(20, int(steps * 0.06))
    g = corpora.make_lm_batches(tr, block, batch, steps, seed=seed + 1)
    m.train()
    t0 = time.time()
    runl = 0.0
    for i, (x, y) in enumerate(g):
        x, y = x.to(DEV), y.to(DEV)
        lr_now = lr * (i + 1) / warm if i < warm else \
            lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - warm) /
                                                  max(1, steps - warm))))
        for gg in opt.param_groups:
            gg["lr"] = lr_now
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(x)
            loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        runl += loss.item()
    m.eval()
    ids = torch.randint(0, len(itos), (16, block), device=DEV)
    cos, pr, spread, scale = metrics(m, ids)
    vl, n = 0.0, 0
    with torch.no_grad():
        for x, y in corpora.make_lm_batches(va, block, batch, 20, seed=7):
            x, y = x.to(DEV), y.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(x)
            vl += F.cross_entropy(o.float().reshape(-1, o.shape[-1]),
                                  y.reshape(-1), reduction="sum").item()
            n += y.numel()
    del m, opt
    torch.cuda.empty_cache()
    return {"train_loss": round(runl / steps, 4), "val_loss": round(vl / n, 4),
            "row_abs_cos": round(cos, 4), "row_eff_rank": round(pr, 3),
            "row_logit_spread": round(spread, 5),
            "row_logit_scale": round(scale, 4),
            "spread_ratio": round(spread / max(1e-9, scale), 4),
            "secs": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="8")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "row_use_ablation.jsonl"))
    args = ap.parse_args()
    cfgs = [("baseline", False, 0.02, 1.0),
            ("per_row_gain(init1)", True, 0.02, 1.0),
            ("per_row_gain(init0.2)", True, 0.02, 0.2),
            ("strong_qkv_bias", False, 0.5, 1.0),
            ("per_row_gain(init1)+strong_bias", True, 0.5, 1.0)]
    print(f"device={DEV} steps={args.steps} d=256 blocks=2", flush=True)
    print(f"{'r':>3}{'配置':>26}{'train':>9}{'val':>9}{'行余弦':>9}"
          f"{'行有效秩':>10}{'逐行logit差异比':>16}{'秒':>7}")
    for r in [int(z) for z in args.r_list.split(",")]:
        for name, prg, bs, gi in cfgs:
            res = run(r, prg, bs, steps=args.steps, gain_init=gi)
            res.update({"r": r, "config": name, "per_row_gain": prg,
                        "bias_scale": bs, "gain_init": gi, "steps": args.steps})
            print(f"{r:>3}{name:>26}{res['train_loss']:>9.4f}{res['val_loss']:>9.4f}"
                  f"{res['row_abs_cos']:>9.3f}{res['row_eff_rank']:>10.2f}"
                  f"{res['spread_ratio']:>16.4f}{res['secs']:>7.0f}", flush=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
