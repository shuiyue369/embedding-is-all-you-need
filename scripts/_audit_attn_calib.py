# -*- coding: utf-8 -*-
"""标定注意力放缩：随 r 变化时，q·k 分数的 std 该怎么缩才对？

理论（标准 transformer）：q,k 各分量 ~ N(0,1) 独立 → q·k = Σ q_i k_i 的
方差 = d，故除 sqrt(d) 后分数回到 N(0,1)。

矩阵版把每头子矩阵当 r*nh 维向量做 Frobenius 内积，于是除 sqrt(r*nh)。
但**行是由共享投影生成的**，行间高度相关 → 有效独立项数远小于 r*nh。

本脚本：对每个 r 生成同构模型（同 seed），实测
  · q,k 的逐元素 std
  · 放缩前分数的 std  S_raw
  · 有效独立项数  d_eff = (S_raw / (std_q * std_k))**2
然后判断 d_eff 是否随 r 变化，据此给出正确的放缩因子。
"""
import argparse
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE
                )
from exp_r_only import ROnlyLM  # noqa
from exp_depth_collapse import load_poems, build_char_vocab, DEV  # noqa


@torch.no_grad()
def measure(model, ids):
    """返回每个 block 的 (q_std, k_std, raw_score_std, elems_per_head)"""
    B, T = ids.shape
    m, n = model.r, model.d
    cm = torch.triu(torch.ones(T, T, dtype=torch.bool,
                               device=ids.device), 1)[None].expand(B, T, T)
    u = model.emb_up(model.tok(ids))
    xm = torch.einsum("...i,ji->...j", u, model.emb_row.weight)
    xm = xm[..., None, :].expand(B, T, m, n)
    xm = xm * model.row_scale[None, None, :, None] + model.row_bias[None, None]
    x = xm.reshape(B, T, m * n) + model.pos[:T][None]
    xm = x.reshape(B, T, m, n)
    out = []
    for blk in model.blocks:
        h = blk._norm(blk.ln1, xm)
        q, k = blk.q(h), blk.k(h)

        def split(t):
            return t.reshape(B, T, m, blk.H, blk.nh).transpose(2, 3)
        qh, kh = split(q), split(k)
        raw = torch.einsum("bthml,bshml->bhts", qh, kh)
        mask = ~cm[:, None].expand_as(raw)      # (B,H,T,T) 只保留因果可见位置
        r2 = raw[mask]
        out.append({"q_std": q.std().item(), "k_std": k.std().item(),
                    "h_std": h.std().item(),
                    "raw_std": r2.std().item(), "raw_mean": r2.mean().item(),
                    "elems": m * blk.nh})
        xm = blk(xm, cm)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="2,4,6,8,12,16,20,24,32")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--p", type=int, default=200)
    ap.add_argument("--p-out", type=int, default=256)
    ap.add_argument("--mlp-hidden", type=int, default=256)
    ap.add_argument("--vocab-max", type=int, default=2500)
    ap.add_argument("--poems", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    poems = load_poems(args.poems)
    stoi, itos = build_char_vocab(poems, max_vocab=args.vocab_max)
    V = len(itos)
    torch.manual_seed(args.seed)
    ids = torch.randint(0, V, (8, 64)).to(DEV)

    print(f"标定：d={args.d} heads={args.heads}（每头列数 nh={args.d // args.heads}）")
    print("=" * 104)
    print(f"{'r':>4}{'r*nh':>7}{'h std':>8}{'q std':>8}{'k std':>8}"
          f"{'raw std':>9}{'raw/√(r*nh)':>12}{'d_eff=有效项数':>15}"
          f"{'d_eff/r':>9}{'1/√r 修正后':>12}")
    rows = []
    for r in [int(x) for x in args.r_list.split(",")]:
        torch.manual_seed(args.seed)
        model = ROnlyLM(V, r, args.d, n_blocks=1, p=args.p, p_out=args.p_out,
                        mlp_hidden=args.mlp_hidden, n_heads=args.heads,
                        norm="row").to(DEV)
        model.eval()
        st = measure(model, ids)[0]          # 只用第一个 block，避免逐层漂移
        eff = (st["raw_std"] / (st["q_std"] * st["k_std"])) ** 2
        # 若正确放缩因子是 c，使 raw_std*c ≈ 1，则 c = 1/raw_std
        rows.append({"r": r, **st, "d_eff": eff})
        print(f"{r:>4}{st['elems']:>7}{st['h_std']:>8.3f}{st['q_std']:>8.3f}"
              f"{st['k_std']:>8.3f}{st['raw_std']:>9.2f}"
              f"{st['raw_std']/math.sqrt(st['elems']):>12.3f}"
              f"{eff:>15.1f}{eff/r:>9.2f}"
              f"{st['raw_std']/math.sqrt(r):>12.2f}")
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()

    # 拟合 raw_std = a * r^b
    import statistics as _st
    xs = [math.log(z["r"]) for z in rows]
    ys = [math.log(z["raw_std"]) for z in rows]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / \
        sum((x - mx) ** 2 for x in xs)
    a = math.exp(my - b * mx)
    print()
    print(f"拟合：raw_std ≈ {a:.2f} · r^{b:.3f}")
    print(f"  → 若 b≈0.5，说明有效项数 ∝ r，放缩应用 1/√(r·nh)  [[当前实现]]")
    print(f"  → 若 b≈1.0，说明有效项数恒定，放缩应用 1/(r·√nh)  [[需修正]]")
    print(f"  实测 b = {b:.3f}  →  推荐放缩因子 ∝ r^{b:.3f}")
    d_effs = [z["d_eff"] for z in rows]
    print(f"  d_eff 范围 {min(d_effs):.1f} .. {max(d_effs):.1f} "
          f"(均值 {_st.mean(d_effs):.1f})；d_eff/r 范围 "
          f"{min(z['d_eff']/z['r'] for z in rows):.2f} .. "
          f"{max(z['d_eff']/z['r'] for z in rows):.2f}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "fit": {"a": a, "b": b}}, f,
                      ensure_ascii=False, indent=1)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
