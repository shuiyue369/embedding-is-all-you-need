# -*- coding: utf-8 -*-
"""自检：行到底有没有真的分化？r 是否真的被用上？

1. 逐行注意力分布之间的 JS 散度（0 = 所有行共用一条分布，r 白加）
2. 行向量两两余弦相似度、行有效秩
3. 初始 logits 尺度是否与 r 无关（数值稳定的前提）
4. 真实语料上短训练的 train/val loss（验证不是"记忆随机标签"的假象）
"""
import math
import os
import sys
import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel import RowBlock, RowTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V = 1000


def row_stats(h):
    """h:(B,T,r,d) -> (行间平均|余弦|, 行有效秩)"""
    B, T, r, d = h.shape
    x = h.reshape(-1, r, d).float()
    x = x - x.mean(1, keepdim=True)
    nrm = x.norm(dim=-1)
    xn = x / nrm[..., None].clamp_min(1e-6)
    c = torch.matmul(xn, xn.transpose(-1, -2)).abs()
    off = (c.sum() - c.diagonal(dim1=-2, dim2=-1).sum()) / (c.shape[0] * r * (r - 1))
    if r == 1:
        return off.item(), float("nan")
    sv = torch.linalg.svdvals(x)
    lam = sv ** 2
    pr = ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean()
    return off.item(), pr.item()


@torch.no_grad()
def attn_row_js(model, ids):
    """逐行注意力分布之间的平均 JS 散度（bit）。"""
    B, T = ids.shape
    r = model.r
    h = model.tok(ids)[:, :, None, :] + model.row_emb[None, None]
    out = []
    for blk in model.blocks:
        hn = RowBlock._rms(h, blk.g1, blk.eps)
        bq, bk, bv = blk.row_qkv_bias.chunk(3, dim=-1)
        sh = (B, T, r, blk.H, blk.nh)
        q = (blk.q(hn) + bq).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
        k = (blk.k(hn) + bk).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
        if blk.qk_norm:
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        att = torch.matmul(q, k.transpose(-1, -2)) * blk.nh ** -0.5
        m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ids.device), 1)
        att = att.masked_fill(m, float("-inf")).float().softmax(-1)
        p = att.reshape(B, r, blk.H, T, T)[:, :, 0].clamp_min(1e-9)     # 取头 0
        js = []
        for i in range(r):
            for j in range(i + 1, r):
                mm = 0.5 * (p[:, i] + p[:, j])
                js.append(0.5 * ((p[:, i] * (p[:, i] / mm).log()).sum(-1).mean()
                                 + (p[:, j] * (p[:, j] / mm).log()).sum(-1).mean()).item())
        # 注意力熵（相对均匀分布 ln T 的比例）
        ent = -(p * p.log()).sum(-1).mean().item() / math.log(T)
        out.append({"block": len(out),
                    "attn_row_JS": round(sum(js) / len(js), 4) if js else None,
                    "attn_entropy_ratio": round(ent, 3),
                    "row_qkv_bias_std": round(bq.std().item(), 5)})
        h = blk(h, causal=True)
    return out


def main():
    stoi, itos = None, None
    poems = corpora.load_poems(4000)
    tr_p, va_p = poems[:-200], poems[-200:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=V)
    tr = corpora.encode_stream(tr_p, stoi)
    va = corpora.encode_stream(va_p, stoi)
    print(f"device={DEV} vocab={len(itos)} train_chars={len(tr)}", flush=True)

    print("\n== 1/2. 初始化时行是否分化（r=8, d=256）==")
    for qk in (True,):
        torch.manual_seed(0)
        m = RowTransformer(len(itos), d=256, r=8, n_blocks=2, n_heads=4,
                           qk_norm=qk, causal=True).to(DEV).eval()
        ids = torch.randint(0, len(itos), (4, 64), device=DEV)
        with torch.no_grad():
            js = attn_row_js(m, ids)
            h = m.tok(ids)[:, :, None, :] + m.row_emb[None, None]
            for blk in m.blocks:
                h = blk(h, causal=True)
            c, pr = row_stats(h)
        print(f"  初始: 行间余弦 {c:.4f} 行有效秩 {pr:.2f}/8")
        for z in js:
            print(f"    block{z['block']} 逐行注意力 JS={z['attn_row_JS']} bit  "
                  f"注意力熵/均匀={z['attn_entropy_ratio']}  row_qkv_bias_std={z['row_qkv_bias_std']}")

    print("\n== 3. 初始 logits 尺度与 r（用真实分布验证）==")
    for r in (1, 2, 4, 8, 16, 32, 64):
        torch.manual_seed(0)
        m = RowTransformer(len(itos), d=256, r=r, n_blocks=2, n_heads=4,
                           causal=True).to(DEV).eval()
        ids = torch.randint(0, len(itos), (8, 64), device=DEV)
        with torch.no_grad():
            o = m(ids).float()
        print(f"  r={r:>3} logits std {o.std().item():.4f}  "
              f"logits|mean| {o.mean().abs().item():.4f}")

    print("\n== 4. 真实语料短训练（600 步, batch 16）==")
    for r in (1, 4, 16):
        torch.manual_seed(0)
        m = RowTransformer(len(itos), d=256, r=r, n_blocks=2, n_heads=4,
                           causal=True).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95))
        g = corpora.make_lm_batches(tr, 128, 16, 600, seed=1)
        m.train()
        run = 0.0
        for s, (x, y) in enumerate(g):
            x, y = x.to(DEV), y.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(x)
                loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            run += loss.item()
        m.eval()
        vl, n = 0.0, 0
        with torch.no_grad():
            for x, y in corpora.make_lm_batches(va, 128, 16, 20, seed=7):
                x, y = x.to(DEV), y.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = m(x)
                vl += F.cross_entropy(o.float().reshape(-1, o.shape[-1]),
                                      y.reshape(-1), reduction="sum").item()
                n += y.numel()
        with torch.no_grad():
            ids = torch.randint(0, len(itos), (8, 64), device=DEV)
            js = attn_row_js(m, ids)
            h = m.tok(ids)[:, :, None, :] + m.row_emb[None, None]
            for blk in m.blocks:
                h = blk(h, causal=True)
            c, pr = row_stats(h)
        print(f"  r={r:>2} train {run/600:.4f} val {vl/n:.4f} | 行间余弦 {c:.3f} "
              f"行有效秩 {pr:.2f}/{r} | blk0 JS={js[0]['attn_row_JS']} "
              f"熵比={js[0]['attn_entropy_ratio']}", flush=True)
        del m, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
