# -*- coding: utf-8 -*-
"""形状最优点扫描：r/d 比是否存在收敛的最优解？

用户假设：
  r 越大 → 语义特征越多；但模型也需要足够的 d 轴参数去"提取和利用"这些特征。
  所以 r 与 d 之间可能存在一个最优比例。

受控设计（三条硬约束，其余全部对齐）：
  1. **总参数固定**（--params），通过解 emb_rank 精确命中；
  2. **block 数固定**（--blocks）；
  3. **token:参数 = --token-ratio**（默认 20，避免欠拟合/过拟合）。
  然后再分两种扫描：
    A. 固定 r·d（总语义容量固定）只变长宽比  -> 回答"比例"问题
    B. 固定 d 只变 r（总语义容量随之变）      -> 回答"容量"问题
  指标：固定验证集上的 **bits/char 与 perplexity**（token 级探针在训练不足时噪声大）。

用法:
  python exp_shape_optimum.py --mode ratio --r-list 4,8,16,32 --target-sem 1024
  python exp_shape_optimum.py --mode d --d-list 64,128 --r-list 8,16,32,64
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_depth_collapse import (LMModel, load_poems, build_char_vocab,  # noqa
                                make_batches, DEV, POETRY)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def solve_emb_rank(V, r, n, nb, target, max_len, mlp_ratio=2.0):
    """解 emb_rank 使总参数≈target。

    LMModel 现在是低秩嵌入 + 权重绑定输出头：
      total(p) = V*p (tok，同时当 head 用) + p*feat (emb_v) + 常数
    对 p 线性（斜率 V+feat），闭式可解。
    """
    def total_at(p):
        mm = LMModel(V, "matrix", nb, shape=(r, n), mlp_ratio=mlp_ratio,
                     max_len=max_len, emb_rank=p, tied_head=True,
                     head_rank=p)
        return count_params(mm)

    slope = V + r * n
    c = total_at(8) - 8 * slope                  # 与 p 无关的常数项
    p = int(round((target - c) / slope))
    if p < 4:
        return p, total_at(max(2, p))
    return p, total_at(p)


def build_shape(V, r, n, nb, emb_rank, mlp_ratio, max_len=256, norm="slot"):
    """低秩嵌入 + 权重绑定头；emb_rank 固定，让 (r,n) 成为唯一变量。"""
    return LMModel(V, "matrix", nb, shape=(r, n), mlp_ratio=mlp_ratio,
                   max_len=max_len, emb_rank=emb_rank, tied_head=True,
                   head_rank=emb_rank, norm=norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ratio", "d"], default="ratio")
    ap.add_argument("--r-list", default="4,8,16,32")
    ap.add_argument("--d-list", default="64,128")
    ap.add_argument("--target-sem", type=int, default=1024,
                    help="mode=ratio 时固定的 r*d")
    ap.add_argument("--params", type=float, default=1.0, help="总参数目标(M)")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--steps", type=int, default=0, help="0=按 token:参数 自动")
    ap.add_argument("--token-ratio", type=float, default=20.0)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--poems", type=int, default=380000)
    ap.add_argument("--mlp-ratio", type=float, default=2.0)
    ap.add_argument("--norm", default="slot",
                    choices=["slot", "row", "block", "flat"],
                    help="矩阵归一化：slot=按列(原有最优)，row=按行")
    ap.add_argument("--emb-rank", type=int, default=64,
                    help="固定 token embedding / 输出头秩（权重绑定），"
                         "使 (r,d) 成为唯一变量；0=按 --params 自动解")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    r_list = [int(x) for x in args.r_list.split(",")]
    d_list = [int(x) for x in args.d_list.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    # ---- 生成形状清单 ----
    shapes = []
    if args.mode == "ratio":
        for r in r_list:
            if args.target_sem % r:
                print(f"  skip r={r} (不整除 {args.target_sem})")
                continue
            shapes.append((r, args.target_sem // r))
    else:
        for d in d_list:
            for r in r_list:
                shapes.append((r, d))
    print(f"mode={args.mode} 形状数={len(shapes)} 目标参数={args.params}M "
          f"blocks={args.blocks} seeds={seeds}", flush=True)

    poems = load_poems(args.poems)
    stoi, itos = build_char_vocab(poems)
    V = len(itos)
    val_poems = poems[-300:]
    tr_poems = poems[:-300]
    uniq_tok = sum(len(p) for p in tr_poems)
    print(f"poems={len(poems)} vocab={V} 唯一token={uniq_tok/1e6:.2f}M", flush=True)

    target = args.params * 1e6
    results = []
    for (r, n) in shapes:
        if args.emb_rank:
            p, real = args.emb_rank, None
            probe = build_shape(V, r, n, args.blocks, p, args.mlp_ratio)
            real = count_params(probe)
            del probe
        else:
            p, real = solve_emb_rank(V, r, n, args.blocks, target, 256,
                                     args.mlp_ratio)
        if p < 4:
            print(f"  !! r={r} n={n}: emb_rank 解出 {p}，该预算下不可行，跳过",
                  flush=True)
            continue
        for seed in seeds:
            torch.manual_seed(seed)
            random.seed(seed)
            if args.emb_rank:
                p = args.emb_rank
            # emb_rank=0 时 p 由 solve_emb_rank 解出（等参数模式）
            model = build_shape(V, r, n, args.blocks, p, args.mlp_ratio,
                                norm=args.norm).to(DEV)
            npar = count_params(model)
            steps = args.steps or int(round(
                npar * args.token_ratio / (args.batch * args.block)))
            steps = max(50, min(steps, args.max_steps))
            tok_seen = steps * args.batch * args.block
            epochs = tok_seen / max(1, uniq_tok)
            print(f"\n=== r={r} d={n} (r/d={r/n:.3f}) emb_rank={p} "
                  f"参{npar:,} | steps={steps} tok={tok_seen/1e6:.1f}M "
                  f"({tok_seen/npar:.1f}:1) epoch={epochs:.1f}", flush=True)

            opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                    betas=(0.9, 0.95), weight_decay=0.01)
            warm = max(20, int(steps * 0.06))

            def lr_at(s):
                if s < warm:
                    return args.lr * (s + 1) / warm
                q = (s - warm) / max(1, steps - warm)
                return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q)))

            gr = random.Random(seed + 1)
            gen = make_batches(tr_poems, stoi, args.block, args.batch, gr, steps)
            model.train()
            t0 = time.time()
            run = 0.0
            for step, (x, y) in enumerate(gen):
                x, y = x.to(DEV), y.to(DEV)
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(DEV == "cuda")):
                    out = model(x)
                    loss = F.cross_entropy(out.reshape(-1, V), y.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                run += loss.item()
                if (step + 1) % max(1, steps // 4) == 0:
                    print(f"    step {step+1}/{steps} loss {run/(step+1):.4f} "
                          f"{time.time()-t0:.0f}s", flush=True)

            # ---- 固定验证集评估（多批求平均，降低噪声）----
            model.eval()
            vg = random.Random(12345)
            vl, nb_ = 0.0, 0
            with torch.no_grad():
                for vx, vy in make_batches(val_poems, stoi, args.block, 16,
                                           vg, 8):
                    vx, vy = vx.to(DEV), vy.to(DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(DEV == "cuda")):
                        o = model(vx)
                        vl += F.cross_entropy(o.reshape(-1, V),
                                              vy.reshape(-1)).item()
                    nb_ += 1
            vl /= nb_
            res = {"mode": args.mode, "r": r, "d": n, "ratio_r_over_d": round(r / n, 4),
                   "sem_dim": r * n, "emb_rank": p, "params": npar,
                   "blocks": args.blocks, "norm": args.norm, "seed": seed,
                   "steps": steps,
                   "tokens_seen": tok_seen,
                   "token_param_ratio": round(tok_seen / npar, 1),
                   "epochs_over_data": round(epochs, 2),
                   "train_loss": round(run / steps, 4),
                   "val_loss": round(vl, 4),
                   "val_ppl": round(math.exp(min(vl, 20)), 2),
                   "bits_per_char": round(vl / math.log(2), 4),
                   "secs": round(time.time() - t0, 1),
                   "params_target": target}
            results.append(res)
            print(f"RESULT {json.dumps(res, ensure_ascii=False)}", flush=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)
            if DEV == "cuda":
                torch.cuda.empty_cache()

    # ---- 汇总：按 r 排序看是否有极值 ----
    print("\n" + "=" * 96)
    print(f"形状扫描汇总  mode={args.mode} 参数量目标={target/1e6:.2f}M "
          f"blocks={args.blocks}")
    print("=" * 96)
    print(f"{'r':>4}{'d':>6}{'r/d':>8}{'r*d':>7}{'emb_r':>7}{'参数量':>11}"
          f"{'tok:par':>9}{'train':>9}{'val':>9}{'ppl':>9}{'bpc':>8}")
    for res in sorted(results, key=lambda z: (z["seed"], z["ratio_r_over_d"])):
        print(f"{res['r']:>4}{res['d']:>6}{res['ratio_r_over_d']:>8.3f}"
              f"{res['sem_dim']:>7}{res['emb_rank']:>7}{res['params']:>11,}"
              f"{res['token_param_ratio']:>8.1f}:1{res['train_loss']:>9.4f}"
              f"{res['val_loss']:>9.4f}{res['val_ppl']:>9.2f}"
              f"{res['bits_per_char']:>8.3f}")
    # 找最小值
    for seed in seeds:
        sub = [z for z in results if z["seed"] == seed]
        if len(sub) >= 3:
            best = min(sub, key=lambda z: z["val_loss"])
            print(f"\nseed={seed}: val_loss 最小 -> r={best['r']} d={best['d']} "
                  f"(r/d={best['ratio_r_over_d']:.3f}, r*d={best['sem_dim']}) "
                  f"val={best['val_loss']:.4f}")


if __name__ == "__main__":
    main()
