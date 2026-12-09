# -*- coding: utf-8 -*-
"""诊断：r=64 的崩溃是不是"行对称未破"造成的？

做法：短训几个 r，然后直接测量**行之间是否真的分化了**：
  · 行两两余弦相似度（接近 1 = 行还是同一个东西）
  · 行向量的有效秩 / participation ratio
  · row-norm gain 的实际取值范围（gain 分化 = 模型真在区分行）
若 r=8 行已分化、r=64 行仍高度相似 -> 支持"对称锁死"假说；
若两者都分化 -> 崩溃另有原因（out_pool 瓶颈 / 注意力被稀释）。
"""
import argparse
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_depth_collapse  # noqa: F401  确保因果 mask 补丁生效
from exp_r_only import ROnlyLM  # noqa
from exp_depth_collapse import load_poems, build_char_vocab, make_batches, DEV  # noqa


@torch.no_grad()
def row_stats(model, ids):
    """返回 (行间平均余弦相似度, 行的有效秩 PR, gain 的 std/mean)"""
    model.eval()
    B, T = ids.shape
    xm = None
    u = model.emb_up(model.tok(ids))
    xm = torch.einsum("...i,ji->...j", u, model.emb_row.weight)
    xm = xm[..., None, :].expand(B, T, model.r, model.d)
    x = xm.reshape(B, T, model.r * model.d) + model.pos[:T][None]
    cm = torch.triu(torch.ones(T, T, dtype=torch.bool,
                               device=ids.device), 1)[None].expand(B, T, T)
    xm = x.reshape(B, T, model.r, model.d)
    for blk in model.blocks:
        xm = blk(xm, cm)
    xm = model.ln_f(xm)                       # (B,T,r,d)
    rows = xm.reshape(-1, model.r, model.d)   # (N,r,d)
    # 行间余弦相似度（所有 token 位置平均）
    rn = F.normalize(rows, dim=-1)
    sim = torch.einsum("nrd,nse->rs", rn, rn) / rows.shape[0]
    off = sim[~torch.eye(model.r, dtype=torch.bool, device=sim.device)]
    # 每个 token 的行集合的 participation ratio（行间是否张得开）
    rc = rows - rows.mean(dim=1, keepdim=True)
    sv = torch.linalg.svdvals(rc)             # (N, min(r,d))
    pr = ((sv.sum(-1) ** 2) / (sv ** 2).sum(-1)).mean().item()
    # gain 分化程度
    g = model.blocks[0].ln1.gain
    model.train()
    return off.mean().item(), pr, g.std().item(), g.mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="8,16,32,64")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poems", type=int, default=60000)
    ap.add_argument("--vocab-max", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=6e-4)
    args = ap.parse_args()

    poems = load_poems(args.poems)
    stoi, itos = build_char_vocab(poems, max_vocab=args.vocab_max)
    V = len(itos)
    tr = poems[:-300]

    print(f"短训诊断：steps={args.steps} d={args.d} vocab={V}")
    print(f"{'r':>4}{'语义维度':>9}{'train_loss':>12}{'行间余弦':>10}"
          f"{'行有效秩PR':>11}{'gain_std':>10}{'gain_mean':>10}")
    for r in [int(x) for x in args.r_list.split(",")]:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        model = ROnlyLM(V, r, args.d, n_blocks=2, p=200, p_out=256,
                        mlp_hidden=256, norm="row").to(DEV)
        # 记录初始的行状态
        ids0 = torch.randint(0, V, (4, 32)).to(DEV)
        c0, p0, s0, m0 = row_stats(model, ids0)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                betas=(0.9, 0.95), weight_decay=0.01)
        g = random.Random(args.seed + 1)
        gen = make_batches(tr, stoi, args.block, args.batch, g, args.steps)
        model.train()
        run = 0.0
        t0 = time.time()
        for x, y in gen:
            x, y = x.to(DEV), y.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item()
        c, pr, gs, gm = row_stats(model, ids0)
        print(f"{r:>4}{r*args.d:>9}{run/args.steps:>12.4f}{c:>10.4f}"
              f"{pr:>11.2f}{gs:>10.4f}{gm:>10.4f}   "
              f"(初始 余弦={c0:.4f} PR={p0:.2f} {time.time()-t0:.0f}s)")
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
