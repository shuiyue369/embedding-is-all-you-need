# -*- coding: utf-8 -*-
"""训练完之后的诊断：r 行到底有没有被"用上"？

对每个检查点测：
  1. 行有效秩 / 行间余弦（表示层面是否退化）
  2. 逐行注意力分布的 JS 散度与熵（每行是否看向不同位置）
  3. **逐行贡献**：把读出头分别作用到每一行的池化向量上得到 logits，
     量这些逐行 logits 之间的差异（如果差异≈0，说明 r 行对输出没有贡献差）
  4. 读出头权重的行间差异（结构层面）
"""
import argparse
import json
import math
import os
import sys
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


def row_metrics(x):
    B, T, r, d = x.shape
    z = x.reshape(-1, r, d).float()
    z = z - z.mean(1, keepdim=True)
    nrm = z.norm(dim=-1)
    zn = z / nrm[..., None].clamp_min(1e-6)
    c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
    off = ((c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
           / (c.shape[0] * r * (r - 1))).item() if r > 1 else None
    if r == 1:
        return off, None
    sv = torch.linalg.svdvals(z)
    lam = sv ** 2
    pr = ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean().item()
    return off, pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--task", default="senti", choices=["senti", "lcqmc"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "row_use.jsonl"))
    args = ap.parse_args()

    if args.task == "senti":
        splits = corpora.split(corpora.load_senti(), seed=42, frac=(0.8, 0.1, 0.1))
    else:
        splits = corpora.split(corpora.load_lcqmc(), seed=42, frac=(0.7, 0.15, 0.15))
    _, va, _ = splits

    for c in args.ckpt:
        ck = torch.load(c, map_location="cpu", weights_only=False)
        a, stoi, rec = ck["args"], ck["stoi"], ck["rec"]
        m = RowTransformer(len(stoi), d=a["d"], r=a["r"], n_blocks=a["blocks"],
                           n_heads=a["heads"], mlp_ratio=a["mlp_ratio"],
                           dropout=0.0, qk_norm=a.get("qk_norm", True),
                           causal=False, row_scale=a.get("row_scale", 0.02),
                           readout_scale=a.get("readout_scale", "inv_r"))
        m.cls = torch.nn.Linear(a["d"], a["n_class"])
        m.load_state_dict(ck["model"])
        m.to(DEV).eval()
        r, d = m.r, m.d
        res = {"ckpt": os.path.basename(c), "task": args.task, "r": r,
               "params": rec["params"]}
        with torch.no_grad():
            # 1) 表示层面
            js_all, ent_all = [], []
            x, msk, y = next(corpora.make_cls_batches(va, stoi, a["block"],
                                                      args.batch, shuffle=False))
            x, msk, y = x.to(DEV), msk.to(DEV), y.to(DEV)
            h = m.tok(x)[:, :, None, :] + m.row_emb[None, None]
            mm = msk[:, :, None, None].to(h.dtype)
            per_row_logits = []
            for bi, blk in enumerate(m.blocks):
                hn = RowBlock._rms(h, blk.g1, blk.eps)
                bq, bk, bv = blk.row_qkv_bias.chunk(3, -1)
                B, T = x.shape
                sh = (B, T, r, blk.H, blk.nh)
                q = (blk.q(hn) + bq).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
                k = (blk.k(hn) + bk).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
                if blk.qk_norm:
                    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                att = (torch.matmul(q, k.transpose(-1, -2)) * blk.nh ** -0.5).float().softmax(-1)
                p = att.reshape(B, r, blk.H, T, T)[:, :, 0].clamp_min(1e-9)
                ent_all.append((-(p * p.log()).sum(-1).mean().item()) / math.log(T))
                if r > 1:
                    js = []
                    for i in range(min(r, 8)):
                        for j in range(i + 1, min(r, 8)):
                            mj = 0.5 * (p[:, i] + p[:, j])
                            js.append(0.5 * ((p[:, i] * (p[:, i] / mj).log()).sum(-1).mean()
                                             + (p[:, j] * (p[:, j] / mj).log()).sum(-1).mean()).item())
                    js_all.append(sum(js) / len(js))
                h = blk(h, causal=False)
            h = RowBlock._rms(h, m.gf, m.eps)
            rowvec = (h * mm).sum(1) / mm.sum(1).clamp_min(1.0)     # (B,r,d)
            cos, pr = row_metrics(h)
            res.update({"row_abs_cos": None if cos is None else round(cos, 4),
                        "row_eff_rank": None if pr is None else round(pr, 3),
                        "attn_row_JS": None if not js_all else round(sum(js_all) / len(js_all), 4),
                        "attn_entropy_ratio": round(sum(ent_all) / len(ent_all), 4)})
            # 3) 逐行贡献
            per = torch.einsum("brd,cd->brc", rowvec, m.cls.weight) + m.cls.bias[None, None]
            total = per.mean(1)
            res["row_logit_spread"] = round((per - total[:, None]).abs().mean().item(), 5)
            res["row_logit_total_absmean"] = round(total.abs().mean().item(), 4)
            res["row_ratio"] = round(res["row_logit_spread"] /
                                     max(1e-9, res["row_logit_total_absmean"]), 5)
            if r > 1:
                pc = per - per.mean(1, keepdim=True)
                res["row_logit_std_across_rows"] = round(pc.std(0).mean().item(), 5)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
        print(json.dumps(res, ensure_ascii=False), flush=True)
        del m
        if DEV == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
