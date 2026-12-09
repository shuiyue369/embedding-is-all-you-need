# -*- coding: utf-8 -*-
"""用 rowmodel_spec（按用户设计逐句实现）做大语料训练。

**关键：基准就是同一个类取 r=1**，r 是唯一变量，不混入归一化差异。

用法：
  python train_spec.py --corpus thuc --r 1 --blocks 5 --tokens 82000000
  python train_spec.py --corpus thuc --r 4 --blocks 5 --tokens 82000000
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
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "models"))
sys.path.insert(0, HERE)
import corpora  # noqa
import corpora_thuc  # noqa
from rowmodel_spec import SpecTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CORPUS = "thuc"


def no_decay(n):
    """哪些参数不加 weight decay。

    修复 F2：原来写 n.endswith(".row_emb")，但顶层参数名就叫 "row_emb"（无前导点），
    判断为 False -> row_emb 落进 decay 组，被 wd=0.1 往 0 拉，
    正好抵消正交行初始化。改成 endswith("row_emb")。
    """
    return ("bias" in n or n.endswith("row_emb") or ".g" in n
            or "_bias" in n or n.endswith(".b"))


def lr_at(s, steps, base):
    warm = max(50, int(steps * 0.02))
    if s < warm:
        return base * (s + 1) / warm
    q = (s - warm) / max(1, steps - warm)
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * q)))


def make_batches(ids, block, batch, steps, seed=0):
    if CORPUS == "thuc":
        return corpora_thuc.make_lm_batches(ids, block, batch, steps, seed=seed)
    return corpora.make_lm_batches(ids, block, batch, steps, seed=seed)


def load_data(corpus, vocab):
    if corpus == "thuc":
        docs = corpora_thuc.load_thucnews()
        tr_p, va_p = docs[:-800], docs[-800:]
        stoi, itos = corpora_thuc.build_char_vocab(tr_p, max_vocab=vocab)
        return (corpora_thuc.encode_stream(tr_p, stoi),
                corpora_thuc.encode_stream(va_p, stoi), len(itos))
    pl = corpora.load_poems(0)
    tr_p, va_p = pl[:-1000], pl[-1000:]
    stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
    return (corpora.encode_stream(tr_p, stoi),
            corpora.encode_stream(va_p, stoi), len(itos))


@torch.no_grad()
def ev(m, ids, block, batch, nb=32, seed=12345, fp32=True):
    """验证集评估。

    修复 F3：nb 从 8 提到 32（验证 token 32,768 -> 131,072，
    val_loss 标准误从约 0.011 降到约 0.0055）；
    且默认用 fp32 前向，去掉 bf16 带来的额外噪声。
    """
    m.eval()
    tot, n, c1, c5 = 0.0, 0, 0, 0
    for x, y in make_batches(ids, block, batch, nb, seed=seed):
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=(DEV == "cuda" and not fp32)):
            o = m(x)
        o = o.float()
        tot += F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1),
                               reduction="sum").item()
        n += y.numel()
        p = o.reshape(-1, o.shape[-1])
        c1 += (p.argmax(-1) == y.reshape(-1)).sum().item()
        c5 += (p.topk(5, -1).indices == y.reshape(-1)[:, None]).any(-1).sum().item()
    m.train()
    return tot / n, c1 / n, c5 / n


@torch.no_grad()
def layer_ranks(m, ids):
    m.eval()
    st = m.forward_rows(ids.to(DEV))
    r = m.r
    out = []
    for li, s in enumerate(st):
        e = {"layer": li}
        if r > 1:
            z = s.reshape(-1, r, m.d).float()
            zc = z - z.mean(1, keepdim=True)
            lam = torch.linalg.svdvals(zc) ** 2
            e["row_eff_rank"] = round(float(
                ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean()), 3)
            zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
            e["row_abs_cos"] = round(float(
                (c.sum() - c.diagonal(dim1=-2, dim2=-1).sum())
                / (c.shape[0] * r * (r - 1))), 4)
        out.append(e)
    m.train()
    return out


def main():
    global CORPUS
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="thuc", choices=["poetry", "thuc"])
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--mlp", default="3d", choices=["base", "3d", "3dlin"])
    ap.add_argument("--norm", default="row", choices=["row", "rowln", "flat"])
    ap.add_argument("--j-mode", default="sqrt", choices=["sqrt", "sum", "mean"])
    ap.add_argument("--readout", default="mean",
                    choices=["mean", "max", "sum", "first", "res", "resA"],
                    help="mean=原行为；res=均值锚定链式残差读出；"
                         "resA=res+低秩矩阵项 A·d_1")
    ap.add_argument("--no-rope", action="store_true",
                    help="关闭 RoPE（默认开启；关闭会退化成词袋，仅用于对照）")
    ap.add_argument("--row-init", default="orth", choices=["orth", "normal", "zeros"],
                    help="行初始化：orth=正交（默认，r 行互不相同）")
    ap.add_argument("--mlp-init", default="identity", choices=["identity", "small"],
                    help="三维 MLP 的 B 初始化：identity=近似恒等（默认，衰减与 r 无关）")
    ap.add_argument("--div-weight", type=float, default=0.0,
                    help="行多样性惩罚权重（诊断用，0=不加）")
    ap.add_argument("--eval-nb", type=int, default=32,
                    help="验证 batch 数；32 = 11.9 万 token，标准误约 0.0055")
    ap.add_argument("--tokens", type=int, default=82000000)
    ap.add_argument("--vocab", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1,
                    help="梯度累积步数：等效批次 = batch * accum，显存只按 batch 算")
    ap.add_argument("--tf32", type=int, default=1,
                    help="1=打开 TF32（fp32 矩阵乘/卷积），Ada/Turing 上可小幅提速")
    ap.add_argument("--ckpt", default="",
                    help="断点文件路径；非空则每 eval 保存一次，支持 --resume")
    ap.add_argument("--resume", action="store_true",
                    help="从 --ckpt 恢复继续训练")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "train_spec.jsonl"))
    args = ap.parse_args()
    CORPUS = args.corpus

    tr, va, V = load_data(args.corpus, args.vocab)
    unk = float((va == 1).sum()) / len(va) * 100
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    m = SpecTransformer(V, d=args.d, r=args.r, n_blocks=args.blocks,
                        mlp=args.mlp, norm=args.norm, j_mode=args.j_mode,
                        readout=args.readout, causal=True,
                        rope=(not args.no_rope),
                        row_init=args.row_init,
                        mlp_init=args.mlp_init).to(DEV)
    # 硬断言：RoPE 开关必须真的传到每个 block（否则会静默退化成词袋）
    assert all(blk.rope == (not args.no_rope) for blk in m.blocks), \
        "RoPE 开关没有正确传到各 block"
    npar = sum(p.numel() for p in m.parameters())
    # 加速：TF32 让 fp32 的 matmul/cudnn 走张量核（对 norm/softmax 等 fp32 运算有效）
    if args.tf32 and DEV == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    accum = max(1, args.accum)
    # steps = 优化器步数；每个优化器步消耗 accum 个 micro-batch
    steps = max(50, args.tokens // (args.batch * args.block * accum))
    tag = (f"{args.corpus}_r{args.r}_b{args.blocks}_{args.mlp}_"
           f"{args.norm}_{args.j_mode}")
    print(f"device={DEV} tag={tag} vocab={V}(<unk> {unk:.2f}%) params={npar:,} "
          f"steps={steps} 等效批次={args.batch*accum} "
          f"tokens={steps*args.batch*accum*args.block:,} "
          f"遍数≈{steps*args.batch*accum*args.block/len(tr):.2f} "
          f"readout={args.readout} "
          f"RoPE={'ON' if not args.no_rope else 'OFF'} accum={accum} "
          f"tf32={args.tf32} "
          f"row_init={args.row_init} norm={args.norm} j_mode={args.j_mode}",
          flush=True)
    print(f"{'step':>7}{'tokens':>12}{'train':>9}{'val':>9}{'ppl':>9}"
          f"{'top1':>8}{'top5':>8}{'分':>6}", flush=True)
    decay, ndecay = [], []
    for n, p in m.named_parameters():
        (ndecay if (no_decay(n) or p.ndim <= 1) else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": ndecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    g = make_batches(tr, args.block, args.batch, steps * accum, seed=args.seed + 1)
    it = iter(g)
    m.train()
    start_step = 0
    if args.resume and args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=DEV)
        m.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        best = float(ck.get("best", float("inf")))
        bad = int(ck.get("bad", 0))
        # 跳过已训练的 micro-batch（生成器是确定性的）
        for _ in range(start_step * accum):
            next(it, None)
        print(f"[resume] 从 step {start_step} 继续，best={best:.4f} bad={bad}",
              flush=True)
    else:
        best = float("inf")
        bad = 0
    t0 = time.time()
    runl = 0.0
    for i in range(start_step, steps):
        for gg in opt.param_groups:
            gg["lr"] = lr_at(i, steps, args.lr)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _k in range(accum):
            x, y = next(it)
            x, y = x.to(DEV), y.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                o, states = m(x, return_states=True)
                loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
                if args.div_weight > 0 and m.r > 1:
                    # 行多样性约束（诊断用）：惩罚各层行间 |余弦| 的平均值。
                    # 动机：读出是 mean（线性），Σ_i(x_i E^T) ≡ (Σ_i x_i) E^T，
                    # 所以损失只看行的"和"；把 r 行弄成一样是**零代价解**，
                    # 于是 r 的参数容量被浪费，表现为"参数更多反而拟合更差"。
                    pen = 0.0
                    for s in states:
                        z = s.float()
                        zc = z - z.mean(2, keepdim=True)
                        zn = zc / zc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        c = torch.matmul(zn, zn.transpose(-1, -2)).abs()
                        r_ = m.r
                        pen = pen + (c.sum() - c.diagonal(dim1=-2, dim2=-1).sum()) \
                            / (c.shape[0] * c.shape[1] * r_ * (r_ - 1))
                    loss = loss + args.div_weight * pen / len(states)
            step_loss += loss.item()
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        runl += step_loss / accum
        if (i + 1) % args.eval_every == 0 or (i + 1) == steps:
            trl = runl / max(1, i + 1 - start_step)
            vl, a1, a5 = ev(m, va, args.block, args.batch, nb=args.eval_nb)
            rec = {"tag": tag, "corpus": args.corpus, "blocks": args.blocks,
                   "d": args.d, "r": args.r, "mlp": args.mlp, "norm": args.norm,
                   "j_mode": args.j_mode, "readout": args.readout,
                   "rope": (not args.no_rope), "row_init": args.row_init,
                   "step": i + 1,
                   "tokens": (i + 1) * args.batch * accum * args.block,
                   "train_loss": round(trl, 4), "val_loss": round(vl, 4),
                   "ppl": round(math.exp(min(vl, 20)), 3),
                   "top1": round(a1, 4), "top5": round(a5, 4),
                   "epochs": round((i + 1) * args.batch * accum * args.block / len(tr), 3),
                   "secs": round(time.time() - t0, 1), "params": npar,
                   "vocab": V, "unk_pct": round(unk, 2), "accum": accum}
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            flag = ""
            if vl < best - 1e-4:
                best, bad = vl, 0
            else:
                bad += 1
                flag = f" (未改善 {bad}/{args.patience})"
            print(f"{i+1:>7}{rec['tokens']:>12,}{trl:>9.4f}{vl:>9.4f}"
                  f"{rec['ppl']:>9.2f}{a1*100:>7.2f}%{a5*100:>7.2f}%"
                  f"{rec['secs']/60:>6.1f}{flag}", flush=True)
            # 断点保存（覆盖式），供 --resume 使用
            if args.ckpt:
                os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(),
                            "step": i + 1, "best": best, "bad": bad,
                            "args": vars(args)}, args.ckpt)
            if bad >= args.patience:
                print(f"\n早停：val 连续 {args.patience} 次未改善（best={best:.4f}）",
                      flush=True)
                break
    ranks = layer_ranks(m, torch.randint(0, V, (args.batch, args.block)))
    print(f"\n最佳 val_loss = {best:.4f}  ppl = {math.exp(min(best,20)):.2f}", flush=True)
    # 残差读出诊断：学到的 gate 是否有结构
    if args.readout in ("res", "resA") and hasattr(m, "read_gate"):
        gv = m.read_gate.detach().cpu().tolist()
        print("读出 gate (t):", [round(float(v), 4) for v in gv], flush=True)
        if m.r > 1:
            t = m.read_gate.detach()
            z = torch.zeros(1, dtype=t.dtype, device=t.device)
            tt = torch.cat([z, t, z])
            w = (tt[:-1] - tt[1:]).cpu().tolist()
            print("有效行权重 (w):", [round(float(v), 4) for v in w], flush=True)
        if args.readout == "resA" and hasattr(m, "read_U"):
            A = (m.read_U @ m.read_V.t()).detach()
            print(f"|A|_F = {float(A.norm()):.4f}", flush=True)
    if ranks and ranks[-1].get("row_eff_rank") is not None:
        print("逐层行有效秩:", [z.get("row_eff_rank") for z in ranks], flush=True)
        print("逐层行间余弦:", [z.get("row_abs_cos") for z in ranks], flush=True)
    with open(args.out.replace(".jsonl", f"_{tag}_ranks.json"), "w",
              encoding="utf-8") as f:
        json.dump(ranks, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
