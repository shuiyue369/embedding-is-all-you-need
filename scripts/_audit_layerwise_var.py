# -*- coding: utf-8 -*-
"""逐层方差审计：从行归一化往上，每一步的统计量如何随 r 漂移。

目的：把"有效独立项数"换成一个精确、可推导的统计量，并定位
哪个归一化步骤没有把尺度缩回 N(0,1)。

核心量：**行间协方差谱的 stable rank**
  对每个 (token, head)，取该头的 r×nh 子矩阵，展平为 r 个 nh 维行向量，
  算行间协方差 C = (1/r) Σ_i (row_i - mean)(row_i - mean)^T 的特征值 λ。
  则  有效独立项数 = (Σλ)² / Σλ²  = stable rank
  这个量直接决定 Frobenius 内积的方差：
      Var(q·k) ≈ 有效项数 × (每项方差)²
  若 stable rank = 1  → 所有行同一个方向 → 有效项数 1（纯相关）
  若 stable rank = r  → 行彼此正交 → 有效项数 r（独立）

逐层测量 stage：
  L0  emb_v 输出（未归一化）
  L1  ln1 之后（行归一化）           <- 你指出的起点
  L2  q/k/v 之后
  L3  raw scores
  L4  softmax 之后（注意力权重）
  L5  注意力输出 o(ctx)
  L6  ln2 之后
  L7  MLP 输出 / block 输出
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_r_only import ROnlyLM  # noqa
from exp_depth_collapse import load_poems, build_char_vocab, DEV  # noqa


def row_stats(mat, heads):
    """mat: (B,T,r,nh) 该头子矩阵。返回行间协方差的有效项数与 top 特征值占比。

    对每个 (b,t) 把 r 行看成 r 个样本，算它们跨 nh 维的协方差谱。
    """
    B, T, r, nh = mat.shape
    x = mat.reshape(-1, r, nh).float()                 # (N, r, nh)
    xc = x - x.mean(dim=1, keepdim=True)
    # 协方差 = xc^T xc / r  -> 特征值即奇异值²/r
    sv = torch.linalg.svdvals(xc)                      # (N, min(r,nh))
    lam = sv ** 2 / r
    s1 = lam.sum(-1)
    s2 = (lam ** 2).sum(-1)
    eff = (s1 ** 2 / s2.clamp_min(1e-30))              # stable rank
    top = lam[:, 0] / s1.clamp_min(1e-30)              # top 特征值占比
    return {"eff_terms": eff.mean().item(),
            "eff_over_r": (eff / r).mean().item(),
            "top_share": top.mean().item(),
            "row_std": xc.std().item(),
            "row_mean_abs": x.mean().abs().mean().item()}


@torch.no_grad()
def layerwise(model, ids):
    B, T = ids.shape
    m, n = model.r, model.d
    H = model.blocks[0].H
    nh = n // H
    cm = torch.triu(torch.ones(T, T, dtype=torch.bool,
                               device=ids.device), 1)[None].expand(B, T, T)
    out = {}

    u = model.emb_up(model.tok(ids))
    e = torch.einsum("...i,ji->...j", u, model.emb_row.weight)
    e = e[..., None, :].expand(B, T, m, n)
    e = e * model.row_scale[None, None, :, None] + model.row_bias[None, None]
    x = e.reshape(B, T, m * n) + model.pos[:T][None]
    xm = x.reshape(B, T, m, n)
    out["L0 emb_v 输出"] = row_stats(xm, H)

    blk = model.blocks[0]
    h = blk._norm(blk.ln1, xm)
    out["L1 ln1 行归一化后"] = row_stats(h, H)

    q, k, v = blk.q(h), blk.k(h), blk.v(h)
    # 按列切头
    def split(t):
        return t.reshape(B, T, m, H, nh).transpose(2, 3)   # (B,T,H,m,nh)
    qh, kh, vh = split(q), split(k), split(v)
    # 汇总所有头
    def cat_heads(t):
        return t.transpose(2, 3).reshape(B, T, m, H * nh)  # 拼回 (B,T,m,n)
    out["L2 q 之后"] = row_stats(q, H)
    out["L2 k 之后"] = row_stats(k, H)
    out["L2 v 之后"] = row_stats(v, H)

    raw = torch.einsum("bthml,bshml->bhts", qh, kh)
    fin = torch.isfinite(raw)
    out["L3 raw scores"] = {
        "std": raw[fin].std().item(), "mean": raw[fin].mean().item(),
        "elems_per_head": m * nh}
    sc = raw / math.sqrt(m * nh)
    sc = sc.masked_fill(cm[:, None], float("-inf"))
    out["L3b 放缩后(现实现 1/√(r·nh))"] = {
        "std": sc[torch.isfinite(sc)].std().item()}
    sc2 = raw / (m ** 0.85 * math.sqrt(nh))
    sc2 = sc2.masked_fill(cm[:, None], float("-inf"))
    out["L3c 放缩后(标定 r^0.85)"] = {
        "std": sc2[torch.isfinite(sc2)].std().item()}

    att = sc.softmax(-1)
    out["L4 softmax 权重"] = {
        "maxprob": att.max(-1).values.mean().item(),
        "uniform": 1.0 / T, "entropy_ratio": (
            -(att.clamp_min(1e-12).log() * att).sum(-1).mean().item()
            / math.log(T))}

    ctx = torch.einsum("bhts,bshml->bthml", att, vh)       # (B,T,H,m,nh)
    ctx = ctx.transpose(2, 3).reshape(B, T, m, n)
    out["L5 注意力输出 ctx"] = row_stats(ctx, H)

    o = blk.o(ctx)
    x2 = xm + o
    out["L5b 输出投影 o 之后"] = row_stats(o, H)
    out["L5c 注意力残差后"] = row_stats(x2, H)

    h2 = blk._norm(blk.ln2, x2)
    out["L6 ln2 行归一化后"] = row_stats(h2, H)

    if getattr(blk, "mlp_mode", "col") == "fixed":
        hp = h2.permute(0, 3, 1, 2)
        hp = blk.fc2(F.gelu(blk.fc1(hp)))
        mlp = hp.permute(0, 2, 3, 1)
    else:
        mlp = blk.fc2(F.gelu(blk.fc1(h2)))
    out["L7 MLP 输出"] = row_stats(mlp, H)
    out["L7b block 输出(残差后)"] = row_stats(x2 + mlp, H)
    return out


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
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    poems = load_poems(args.poems)
    stoi, itos = build_char_vocab(poems, max_vocab=args.vocab_max)
    V = len(itos)
    torch.manual_seed(args.seed)
    ids = torch.randint(0, V, (8, 64)).to(DEV)

    allres = {}
    for r in [int(x) for x in args.r_list.split(",")]:
        torch.manual_seed(args.seed)
        model = ROnlyLM(V, r, args.d, n_blocks=1, p=args.p, p_out=args.p_out,
                        mlp_hidden=args.mlp_hidden, n_heads=args.heads,
                        norm="row").to(DEV)
        model.eval()
        allres[r] = layerwise(model, ids)
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()

    # ---- 打印：每个 stage 一行，列是 r ----
    stages = list(allres[list(allres)[0]].keys())
    keys = ["eff_terms", "eff_over_r", "top_share", "row_std", "std",
            "maxprob", "entropy_ratio", "elems_per_head"]
    rs = list(allres)
    print("逐层统计（随机初始化模型，输入 (8,64)，只测第一个 block）")
    print("=" * 108)
    for st in stages:
        print(f"\n【{st}】")
        for k in keys:
            vals = [allres[r][st].get(k) for r in rs]
            if all(v is None for v in vals):
                continue
            line = "".join(f"{v:>12.4f}" if isinstance(v, float) else
                           f"{str(v):>12}" for v in vals)
            print(f"   {k:<16}{line}")
        print(f"   {'r =':<16}" + "".join(f"{r:>12}" for r in rs))

    print()
    print("=" * 108)
    print("关键推导：注意力分数的方差 与 行间有效项数")
    print("=" * 108)
    print(f"{'r':>5}{'r*nh(名义项数)':>16}{'raw score std':>15}"
          f"{'行间 eff_terms':>16}{'eff/r*nh':>11}{'top_share':>11}")
    for r in rs:
        a = allres[r]["L3 raw scores"]
        b = allres[r]["L1 ln1 行归一化后"]
        print(f"{r:>5}{a['elems_per_head']:>16}{a['std']:>15.2f}"
              f"{b['eff_terms']:>16.2f}"
              f"{b['eff_terms']/a['elems_per_head']:>11.3f}"
              f"{b['top_share']:>11.3f}")
    print()
    print("对照：放缩后 std（应 ≈1）")
    print(f"{'r':>5}{'现实现 1/√(r·nh)':>20}{'标定 r^0.85':>16}"
          f"{'1/√r 修正':>13}")
    for r in rs:
        print(f"{r:>5}{allres[r]['L3b 放缩后(现实现 1/√(r·nh))']['std']:>20.3f}"
              f"{allres[r]['L3c 放缩后(标定 r^0.85)']['std']:>16.3f}"
              f"{'':>13}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in allres.items()}, f,
                      ensure_ascii=False, indent=1)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
