# -*- coding: utf-8 -*-
"""排查 CrossRowTransformer 的 NaN。"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_cross import CrossRowBlock, CrossRowTransformer  # noqa

DEV = "cuda"
V, d, T, B = 1000, 256, 128, 8


def main():
    for r in (1, 4):
        torch.manual_seed(0)
        m = CrossRowTransformer(V, d=d, r=r, n_blocks=2, n_heads=4,
                               causal=True).to(DEV).eval()
        ids = torch.randint(0, V, (B, T), device=DEV)
        with torch.no_grad():
            x = m.tok(ids)[:, :, None, :] + \
                (m.row_emb * m._row_perturb_mult())[None, None]
            print(f"r={r}: 输入 std={x.std():.4f} finite={torch.isfinite(x).all().item()}")
            for bi, blk in enumerate(m.blocks):
                x = blk(x, causal=True)
                print(f"   block{bi} 后: std={x.std():.4f} "
                      f"finite={torch.isfinite(x).all().item()} "
                      f"max={x.abs().max():.3e}")
            x = CrossRowBlock._norm(x, m.gf, m.eps)
            print(f"   末层 norm 后: std={x.std():.4f} "
                  f"finite={torch.isfinite(x).all().item()}")
            o = m(ids)
            print(f"   logits: finite={torch.isfinite(o).all().item()} "
                  f"std={o.std() if torch.isfinite(o).all() else float('nan')}")

    print("\n逐项查 block0 内部：")
    torch.manual_seed(0)
    blk = CrossRowBlock(d=d, r=4, n_heads=4).to(DEV).eval()
    x = torch.randn(B, T, 4, d, device=DEV)
    with torch.no_grad():
        h = blk._norm(x, blk.g1, blk.eps)
        bq, bk, bv = blk.row_qkv_bias.chunk(3, dim=-1)
        q, k, v = blk.q(h) + bq, blk.k(h) + bk, blk.v(h) + bv
        print(f"  q/k/v std: {q.std():.4f} {k.std():.4f} {v.std():.4f}")
        q2 = q * blk.nh ** -0.5
        k2 = k * blk.nh ** -0.5
        q2 = q2 / q2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k2 = k2 / k2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sc = torch.einsum("bsim,btjm->bstij", q2, k2)
        print(f"  score std={sc.std():.4f} max={sc.abs().max():.3f}")
        sc = sc + blk.row_prior[None, None, None, :, None]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=DEV), 1)
        sc = sc.masked_fill(mask[None, :, :, None, None], float("-inf"))
        att = sc.float().softmax(-1)
        print(f"  att finite={torch.isfinite(att).all().item()} "
              f"sum(每块行和)={att.sum(-1).mean():.6f} "
              f"全 -inf 的块数={int((~torch.isfinite(sc)).all(-1).sum())}")
        out = torch.einsum("bstij,btjd->bsid", att.to(v.dtype), v)
        print(f"  out std={out.std():.4f} finite={torch.isfinite(out).all().item()}")


if __name__ == "__main__":
    main()
