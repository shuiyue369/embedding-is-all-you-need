# -*- coding: utf-8 -*-
"""注意力方差审计：改了 r 之后，Q/K 元素尺度与注意力分数是否仍被正确归一化？

原理（标准 transformer 为何除以 sqrt(d)）：
  若 q,k 各分量 ~ N(0,1) 且独立，则 q·k = Σ q_i k_i 的方差 = d，
  所以除以 sqrt(d) 才把分数拉回 N(0,1)，softmax 不饱和也不均匀。
  矩阵版把头内子矩阵当 r*nh 维向量做 Frobenius 内积，所以除 sqrt(r*nh)。
  但**这只有在 Q/K 元素方差 ≈1 时才成立**。r 变了，Q/K 的尺度会不会漂？

本脚本对每个 r：加载同构模型，钩住每个 block，统计
  · 每头 Q/K 元素的 std（关键：是否 ≈1）
  · 放缩前 / 放缩后 分数的 std（目标：放缩后 ≈1）
  · softmax 最大概率 vs 均匀值 1/T（选择性）
"""
import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cls_understanding import make_norm  # noqa
from exp_r_only import ROnlyLM  # noqa
from exp_depth_collapse import load_poems, build_char_vocab, DEV  # noqa


@torch.no_grad()
def audit(model, ids, n_heads):
    B, T = ids.shape
    m, n = model.r, model.d
    nh = n // n_heads
    stats = []
    cm = torch.triu(torch.ones(T, T, dtype=torch.bool,
                               device=ids.device), 1)[None].expand(B, T, T)
    # 复现 forward，但在注意力处打点
    u = model.emb_up(model.tok(ids))
    xm = torch.einsum("...i,ji->...j", u, model.emb_row.weight)
    xm = xm[..., None, :].expand(B, T, m, n)
    xm = xm * model.row_scale[None, None, :, None] + model.row_bias[None, None]
    x = xm.reshape(B, T, m * n) + model.pos[:T][None]
    xm = x.reshape(B, T, m, n)
    for blk in model.blocks:
        h = blk._norm(blk.ln1, xm)
        q, k, v = blk.q(h), blk.k(h), blk.v(h)

        def split(t):
            return t.reshape(B, T, m, blk.H, blk.nh).transpose(2, 3)
        qh, kh, _ = split(q), split(k), split(v)
        raw = torch.einsum("bthml,bshml->bhts", qh, kh)
        sc = raw / math.sqrt(m * blk.nh)
        sc = sc.masked_fill(cm[:, None], float("-inf"))
        att = sc.softmax(-1)
        fin = torch.isfinite(raw)
        stats.append({
            "q_std": q.std().item(), "k_std": k.std().item(),
            # 归一化后（attention 实际看到的）尺度：
            "h_std": h.std().item(),
            "raw_std": raw[fin].std().item(),
            "scaled_std": sc[torch.isfinite(sc)].std().item(),
            "maxprob": att.max(-1).values.mean().item(),
            "uniform": 1.0 / T,
            "scale_factor": 1.0 / math.sqrt(m * blk.nh),
            "elems_per_head": m * blk.nh,
        })
        # 继续前向（用原 block）
        xm = blk(xm, cm)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="4,8,16,32")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--p", type=int, default=200)
    ap.add_argument("--p-out", type=int, default=256)
    ap.add_argument("--mlp-hidden", type=int, default=256)
    ap.add_argument("--vocab-max", type=int, default=2500)
    ap.add_argument("--poems", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    poems = load_poems(args.poems)
    stoi, itos = build_char_vocab(poems, max_vocab=args.vocab_max)
    V = len(itos)
    torch.manual_seed(args.seed)
    ids = torch.randint(0, V, (8, 64)).to(DEV)

    print(f"d={args.d} heads={args.heads} 一个随机初始化模型，输入 (8,64)")
    print("=" * 100)
    print(f"{'r':>4}{'每头元素':>9}{'放缩1/√n':>10}{'Q std':>9}{'K std':>9}"
          f"{'norm后h std':>12}{'放缩前std':>11}{'放缩后std':>11}{'maxprob':>9}{'均匀1/T':>9}")
    for r in [int(x) for x in args.r_list.split(",")]:
        torch.manual_seed(args.seed)
        model = ROnlyLM(V, r, args.d, n_blocks=2, p=args.p, p_out=args.p_out,
                        mlp_hidden=args.mlp_hidden, n_heads=args.heads,
                        norm="row").to(DEV)
        model.eval()
        st = audit(model, ids, args.heads)
        for i, s in enumerate(st):
            tag = f"{r}" if i == 0 else ""
            print(f"{tag:>4}{s['elems_per_head']:>9}{s['scale_factor']:>10.4f}"
                  f"{s['q_std']:>9.3f}{s['k_std']:>9.3f}{s['h_std']:>12.3f}"
                  f"{s['raw_std']:>11.2f}{s['scaled_std']:>11.3f}"
                  f"{s['maxprob']:>9.4f}{s['uniform']:>9.4f}"
                  + (f"   <- block{i}" if i else ""))
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
