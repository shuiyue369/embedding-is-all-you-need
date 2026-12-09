# -*- coding: utf-8 -*-
"""行的对称破坏强度实验：row_emb 尺度 × 逐行 QKV bias 强度。

背景：r 行若退化成同一行，"加 r"就是白加。实测（logs/_check_rows.txt）
r=2 时行有效秩只有 1.0/2、行间余弦 1.0 —— 说明当前的行扰动太弱：
每行输入 = 词向量(0.02) + row_emb(0.02)，两步 RMSNorm 会把这个差异压掉，
残差流里又不断加回"所有行相同的"分量。

这里扫两个旋钮，找能让"行真的分化"的配置：
  --row-scale      输入端逐行扰动的尺度
  --row-bias-scale 归一化之后逐行 QKV bias 的尺度（不会被归一化消掉）
"""
import json
import math
import os
import sys
import time
import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel import RowBlock, RowTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def row_metrics(h):
    B, T, r, d = h.shape
    x = h.reshape(-1, r, d).float()
    x = x - x.mean(1, keepdim=True)
    nrm = x.norm(dim=-1)
    xn = x / nrm[..., None].clamp_min(1e-6)
    c = torch.matmul(xn, xn.transpose(-1, -2)).abs()
    off = (c.sum() - c.diagonal(dim1=-2, dim2=-1).sum()) / (c.shape[0] * r * (r - 1))
    sv = torch.linalg.svdvals(x)
    lam = sv ** 2
    pr = ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean()
    # 行间"贡献差"：每行单独投影回 vocab 的 logits 之间的差异（读出头能看到的差异）
    return off.item(), pr.item()


def run(r, row_scale, bias_scale, steps=400, lr=1.5e-3, batch=32, block=128,
        vocab=1000, poems=4000, seed=0):
    poems_l = corpora.load_poems(poems)
    tr_p, va_p = poems_l[:-200], poems_l[-200:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    torch.manual_seed(seed)
    m = RowTransformer(len(itos), d=256, r=r, n_blocks=2, n_heads=4,
                       causal=True, row_scale=row_scale).to(DEV)
    for b in m.blocks:
        torch.nn.init.normal_(b.row_qkv_bias, std=bias_scale * 64 ** -0.5)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95))
    warm = max(20, int(steps * 0.06))
    g = corpora.make_lm_batches(tr, block, batch, steps, seed=seed + 1)
    m.train()
    t0 = time.time()
    run_loss = 0.0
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
        run_loss += loss.item()
    m.eval()
    with torch.no_grad():
        ids = torch.randint(0, len(itos), (8, block), device=DEV)
        h = m.tok(ids)[:, :, None, :] + m.row_emb[None, None]
        for blk in m.blocks:
            h = blk(h, causal=True)
        cos, pr = row_metrics(h)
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
    return run_loss / steps, vl / n, cos, pr, time.time() - t0


if __name__ == "__main__":
    print(f"device={DEV} 每格 400 步 batch32 block128")
    print(f"{'r':>3}{'row_scale':>11}{'bias_scale':>11}{'train':>9}{'val':>9}"
          f"{'行间余弦':>10}{'行有效秩':>12}{'上限':>6}{'秒':>7}")
    recs = []
    for r in (4, 8):
        for row_scale, bias_scale in ((0.02, 0.02), (0.02, 0.2), (0.2, 0.02),
                                      (0.2, 0.2), (1.0, 0.2), (1.0, 0.02)):
            trl, vl, cos, pr, secs = run(r, row_scale, bias_scale)
            recs.append({"r": r, "row_scale": row_scale, "bias_scale": bias_scale,
                         "train_loss": round(trl, 4), "val_loss": round(vl, 4),
                         "row_abs_cos": round(cos, 4),
                         "row_eff_rank": round(pr, 3), "secs": round(secs, 1)})
            print(f"{r:>3}{row_scale:>11}{bias_scale:>11}{trl:>9.4f}{vl:>9.4f}"
                  f"{cos:>10.3f}{pr:>12.3f}{r:>6}{secs:>7.0f}", flush=True)
    with open(os.path.join(ROOT, "results", "row_symmetry.json"), "w",
              encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False, indent=1)
    print("saved results/row_symmetry.json")
