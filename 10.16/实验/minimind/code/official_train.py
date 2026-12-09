# -*- coding: utf-8 -*-
"""完全按官方 trainer/train_pretrain.py 的流程训练，只把模型换成 r×d 版本。

官方流程（逐项对应，来源：ghproxy 抓取的 master 分支源码）：
    数据    pretrain_t2t_mini.jsonl（同一份文件）
    样本    单篇：BOS + ids[:338] + EOS，补 pad 到 340
    loss    F.cross_entropy(..., ignore_index=-100)，pad 位不参与
    L       340
    epochs  2
    lr      5e-4，get_lr = lr*(0.1 + 0.45*(1+cos(pi*step/total)))，无 warmup
    batch   32，accum 8  => 每个优化步 32*8*340 = 87,040 token
    clip    1.0
    dtype   bfloat16
    optim   torch.optim.AdamW(model.parameters(), lr=...)  ← 默认 betas/wd

我们的显存装不下 batch 32，用「小 batch × 大累积」逼近同一个有效批次：
    r=4:  B=2, accum=128  => 2*128*340 = 87,040  (实测 1.73 ktok/s, 2.58 GB)
    r=1:  B=8, accum=32   => 8*32*340  = 87,040  (实测 16.58 ktok/s, 1.59 GB)
这样"每优化步看到的 token 数"和官方一致，LR 曲线的横轴也一致。
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smallmodel import SmallLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
VOCAB = 6400
PAD, IGN = 0, -100


def get_lr(step, total, base):
    """官方 get_lr（trainer_utils.py 第 41-42 行）。"""
    return base * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, step / total))))


def eval_docs(m, val, dev, batch=8, maxb=None):
    """评测固定用 batch=8、取 docs_mini_val 的前 maxb*8 篇，
    这样不同 run（r=1 用 B=8、r=4 用 B=2）测的是**同一批文档**，ppl 才可比。"""
    """在留出文档上按官方口径算 loss/ppl/top-k（只统计非 pad 位置）。"""
    m.eval()
    ce = a1 = a5 = nb = 0
    n = len(val)
    with torch.no_grad():
        for s in range(0, n, batch):
            if maxb and s // batch >= maxb:
                break
            ids = torch.as_tensor(np.asarray(val[s:s + batch]), dtype=torch.long).to(dev)
            lab = ids.clone()
            lab[ids == PAD] = IGN
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                o = m(ids[:, :-1])
            o = o.float()
            y = lab[:, 1:]
            ce += float(F.cross_entropy(o.reshape(-1, VOCAB), y.reshape(-1),
                                        ignore_index=IGN, reduction="sum"))
            keep = y != IGN
            top = o.topk(5, dim=-1).indices
            a1 += int(((top[..., 0] == y) & keep).sum())
            a5 += int((((top == y[..., None]).any(-1)) & keep).sum())
            nb += int(keep.sum())
    m.train()
    return ce / nb, a1 / nb, a5 / nb, nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--mlp-bias", action="store_true")
    ap.add_argument("--readout", default="res", choices=["mean", "res"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-tokens", type=float, default=5e6)
    ap.add_argument("--eval-batches", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="只跑 N 个优化步就退出")
    ap.add_argument("--compile", action="store_true", help="torch.compile 加速（不改数学）")
    ap.add_argument("--lr-offset", type=int, default=0,
                    help="续训时把 lr 曲线的起点挪到 0（warm restart）：lr=get_lr(opt_step-offset)")
    ap.add_argument("--train-file", default="docs_mini.npy")
    ap.add_argument("--val-file", default="docs_mini_val.npy")
    ap.add_argument("--train-probe", type=int, default=0,
                    help="每 N 篇训练文档上测一次 train loss（固定前 N 篇，用于判断过拟合）")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    try:   # 强制走 FlashAttention 后端（A10/sm80 支持），避免退化到 math 后端
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
    except Exception as _e:
        print("  sdp backend 设置失败:", _e)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tr = np.load(os.path.join(DATA, args.train_file), mmap_mode="r")
    va = np.load(os.path.join(DATA, args.val_file))
    L = tr.shape[1]
    n_doc = len(tr)
    tok_per_opt = args.batch * args.accum * L
    steps_per_epoch = n_doc // (args.batch * args.accum)
    total_opt = steps_per_epoch * args.epochs
    total_tokens = total_opt * tok_per_opt

    m = SmallLM(VOCAB, d=512, r=args.r, n_blocks=8, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout=args.readout, mlp_bias=args.mlp_bias).to(dev)
    n_par = sum(p.numel() for p in m.parameters())
    print("tag={} data={} params={:,} r={} mlp_bias={} readout={}".format(
        args.tag, args.train_file, n_par, args.r, args.mlp_bias, args.readout), flush=True)
    print("L={} docs={:,} epochs={} B={} accum={} => {} token/优化步，共 {} 步，{:.0f}M token".format(
        L, n_doc, args.epochs, args.batch, args.accum, tok_per_opt, total_opt,
        total_tokens / 1e6), flush=True)
    print("lr={} cosine 1.0->0.1 无 warmup，clip={}，官方 AdamW 默认 betas/wd".format(
        args.lr, args.clip), flush=True)

    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, fused=(dev == "cuda"))   # 与官方一致：默认 betas/wd；fused 只提速不改数学

    start_ep, done_opt, best, bad = 0, 0, float("inf"), 0
    if args.resume and args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_ep = ck.get("epoch", 0)
        done_opt = ck.get("opt_step", 0)
        best = ck.get("best", float("inf"))
        bad = ck.get("bad", 0)
        print("[resume] epoch={} opt_step={} best={:.4f}".format(start_ep, done_opt, best),
              flush=True)

    # torch.compile 必须在 load_state_dict **之后**：否则模块会被包成 OptimizedModule，
    # 权重键带上 "_orig_mod." 前缀，检查点就对不上了。
    if args.compile:
        m = torch.compile(m)
        print("[compile] 已编译（稳态提速约 1.6 倍，数学不变）", flush=True)

    t0 = time.time()
    seen_tok = 0
    next_eval = args.eval_tokens
    rng = np.random.default_rng(args.seed)
    opt_step = done_opt
    stop = False

    for ep in range(start_ep, args.epochs):
        perm = rng.permutation(n_doc)
        n_batch = n_doc // args.batch
        for bi in range(n_batch):
            if opt_step >= total_opt + args.lr_offset:
                stop = True
                break
            if args.smoke and opt_step - done_opt >= args.smoke:
                stop = True
                break
            opt.zero_grad(set_to_none=True)
            for k in range(args.accum):
                idx = perm[(bi * args.accum + k) * args.batch % n_doc:
                           (bi * args.accum + k) * args.batch % n_doc + args.batch]
                ids = torch.as_tensor(np.asarray(tr[idx]), dtype=torch.long).to(dev)
                lab = ids.clone()
                lab[ids == PAD] = IGN
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    o = m(ids[:, :-1])
                    loss = F.cross_entropy(o.reshape(-1, VOCAB).float(),
                                           lab[:, 1:].reshape(-1), ignore_index=IGN)
                (loss / args.accum).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), args.clip)
            lr = get_lr(opt_step - args.lr_offset, total_opt, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.step()
            opt_step += 1
            seen_tok += tok_per_opt

            if seen_tok >= next_eval or (args.smoke and args.smoke == opt_step - done_opt):
                vl, t1, t5, nb = eval_docs(m, va, dev, maxb=args.eval_batches)
                tl = None
                if args.train_probe:
                    # 固定取训练集前 train_probe 篇，跨重启可比 -> 用于找"train 降、val 涨"的过拟合点
                    tl = eval_docs(m, tr, dev, maxb=max(1, args.train_probe // 8))[0]
                rec = {"step": opt_step, "epoch": ep + 1, "tokens": seen_tok,
                       "val_loss": vl, "ppl": math.exp(min(vl, 20)),
                       "top1": t1, "top5": t5, "n_eval": nb,
                       "lr": lr, "secs": time.time() - t0, "params": n_par,
                       "r": args.r, "mlp_bias": args.mlp_bias,
                       "weights": m.weights(), "train_loss": tl,
                       "train_ppl": (math.exp(min(tl, 20)) if tl is not None else None)}
                print("  ep{} opt{:>6} {:>7.1f}M  lr {:.2e}  val {:.4f}  ppl {:.2f}  "
                      "top1 {:.2f}%  top5 {:.2f}%  {:.1f}min{}".format(
                          ep + 1, opt_step, seen_tok / 1e6, lr, vl,
                          math.exp(min(vl, 20)), t1 * 100, t5 * 100,
                          (time.time() - t0) / 60,
                          " *" if vl < best - 1e-4 else " (未改善 {}/{})".format(bad + 1, 8)),
                      flush=True)
                if tl is not None:
                    print("       train_ppl {:.2f}  gap {:.2f}".format(
                        math.exp(min(tl, 20)), math.exp(min(tl, 20)) - math.exp(min(vl, 20))),
                      flush=True)
                if args.out:
                    with open(args.out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                if vl < best - 1e-4:
                    best, bad = vl, 0
                else:
                    bad += 1
                if args.ckpt:
                    torch.save({"model": getattr(m, "_orig_mod", m).state_dict(), "opt": opt.state_dict(),
                                "epoch": ep, "opt_step": opt_step, "best": best,
                                "bad": bad}, args.ckpt)
                next_eval += args.eval_tokens
        if stop:
            break

    vl, t1, t5, nb = eval_docs(m, va, dev, maxb=args.eval_batches)
    print("\n最终 val {:.4f}  ppl {:.2f}  top1 {:.2f}%  top5 {:.2f}%  （{} token）".format(
        vl, math.exp(min(vl, 20)), t1 * 100, t5 * 100, nb), flush=True)
    print("有效行权重 w = {}".format([round(v, 4) for v in m.weights()]), flush=True)
    if args.readout == "res" and args.r > 1:
        print("gate t = {}".format(
            [round(float(v), 4) for v in m.gate.detach().flatten().tolist()]), flush=True)


if __name__ == "__main__":
    main()
