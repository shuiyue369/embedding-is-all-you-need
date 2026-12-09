# -*- coding: utf-8 -*-
"""MiniMind 上的 A/B/C 对照实验（规范 §11），稳定版超参。

与上一版的差别（2026-11-09，按 Kimi 的建议）：
  * 梯度累积：有效 batch 从 4096 -> 16384 token
  * lr 按 token 定义：warmup 8M token，单次 cosine 覆盖全部训练 token
  * AdamW 分参数组：LN/bias/row_base/write_bias/gates/循环门控/反馈 scale 不做 weight decay
  * 评估按 token 触发，默认 131,072 token / 次，每 2M token 一次
  * train probe 改成"最近若干 micro-batch"的滑动窗口
  * 稳定性实验默认不开早停

用法：
  python train.py --group A --K 1 --final-norm --steps 18310 --accum 4 \
      --lr 3e-4 --warmup-tokens 8000000 --clip 0.5 \
      --eval-tokens 2000000 --val-tokens 131072 --compile \
      --out /root/minimind/runs/s1_K1_lnf
"""
import argparse
import json
import math
import os
import time
from collections import deque

import torch
import torch.nn.functional as F

from data import SequentialSlicer, StreamSlicer
from model_matrix_loop import MatrixLoopConfig, MatrixLoopLM

GROUPS = {
    "A": dict(feedback_window=3, freeze_gamma=True),    # 无跨 token 反馈
    "B": dict(feedback_window=1, freeze_gamma=False),   # 保留最近 1 个 token 的反馈梯度
    "C": dict(feedback_window=3, freeze_gamma=False),   # 保留最近 3 个 token 的反馈梯度
}

NO_DECAY_KEYS = ("row_base", "write_bias", "gates", "lam_extra", "eta_extra",
                 "gamma_extra", "feedback_norm", "ln1", "ln2", "ln_f",
                 ".bq", ".bk", ".bv", ".bo", ".b1", ".b2")


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=list(GROUPS), required=True)
    p.add_argument("--data-root", default="/root/minimind/data/pretrain_full")
    p.add_argument("--out", required=True)
    # 模型（各组必须一致）
    p.add_argument("--vocab", type=int, default=6400)
    p.add_argument("--block", type=int, default=512)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--r", type=int, default=4)
    p.add_argument("--K", type=int, default=1)
    p.add_argument("--row-base-std", type=float, default=0.02)
    p.add_argument("--final-norm", action="store_true")
    p.add_argument("--write-mode", default="rank1", choices=["rank1", "rowproj"])
    p.add_argument("--write-rank", type=int, default=64)
    p.add_argument("--row-route", action="store_true")
    p.add_argument("--step-mod", action="store_true", help="U4: 每轮 LN 时间步调制")
    p.add_argument("--dyn-skip", action="store_true", help="U5: 每层内容相关软跳过")
    p.add_argument("--chunk-state", action="store_true", help="U6: 跨块持久状态（用 StreamSlicer）")
    p.add_argument("--stream", action="store_true", help="只用 StreamSlicer 数据布局（U6 的对照）")
    p.add_argument("--readout-mode", default="scalar", choices=["scalar", "linear"])
    p.add_argument("--write-once", action="store_true", help="λ 只在第 0 轮写 token")
    p.add_argument("--row-bias-init", type=float, default=0.0)
    p.add_argument("--feedback-scale", default="1.0")
    p.add_argument("--lam1", type=float, default=0.0)
    p.add_argument("--eta1", type=float, default=0.0)
    p.add_argument("--gamma1", type=float, default=0.0)
    # 训练
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=4, help="梯度累积步数")
    p.add_argument("--steps", type=int, default=18310, help="优化器 step 数")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-tokens", type=int, default=8_000_000)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    # 评估 / 日志 / 保存
    p.add_argument("--eval-tokens", type=int, default=2_000_000)
    p.add_argument("--val-tokens", type=int, default=131_072)
    p.add_argument("--train-probe-batches", type=int, default=8)
    p.add_argument("--log-tokens", type=int, default=4_000_000)
    p.add_argument("--ckpt-steps", type=int, default=1000)
    p.add_argument("--gen-tokens", type=int, default=0, help=">0 时每次 eval 做一次贪心生成")
    p.add_argument("--stop-on-overfit", type=int, default=0)
    p.add_argument("--resume", default="")
    return p.parse_args()


def make_param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if any(k in n for k in NO_DECAY_KEYS) else decay).append(p)
    return [{"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step, args, tokens_per_step):
    tok = step * tokens_per_step
    if tok < args.warmup_tokens:
        return args.lr * (tok + 1) / args.warmup_tokens
    total = args.steps * tokens_per_step
    p = min(1.0, (tok - args.warmup_tokens) / max(1, total - args.warmup_tokens))
    return args.lr * (args.min_lr_ratio
                      + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def build_model(args):
    g = GROUPS[args.group]
    cfg = MatrixLoopConfig(
        vocab_size=args.vocab, block_size=args.block, d=args.d, r=args.r,
        n_layer=args.layers, n_head=args.heads, n_rounds=args.K,
        row_base_std=args.row_base_std, final_norm=args.final_norm,
        write_once=args.write_once, row_bias_init=args.row_bias_init,
        write_mode=args.write_mode, write_rank=args.write_rank,
        row_route=args.row_route, readout_mode=args.readout_mode,
        step_mod=args.step_mod, dyn_skip=args.dyn_skip, chunk_state=args.chunk_state,
        extra_lam_init=args.lam1, extra_eta_init=args.eta1,
        extra_gamma_init=args.gamma1,
        feedback_window=g["feedback_window"],
        feedback_scale_init=(args.feedback_scale if args.feedback_scale == "row_rms"
                             else float(args.feedback_scale)),
    )
    model = MatrixLoopLM(cfg)
    if g["freeze_gamma"] and cfg.n_rounds > 1:
        with torch.no_grad():
            model.gamma_extra.zero_()
        model.gamma_extra.requires_grad_(False)
    return model


@torch.no_grad()
def eval_batches(model, batches, device, chunk_state=False):
    model.eval()
    tot, n = 0.0, 0
    st = None
    for x, y in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            out = model(x, state=st) if chunk_state else model(x)
            logits = out["logits"]
            if chunk_state:
                st = out["state"].detach()
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                               y.reshape(-1), reduction="sum")
        tot += loss.item()
        n += y.numel()
    model.train()
    return tot / max(1, n)


@torch.no_grad()
def free_gen(model, prompt, args, device):
    model.eval()
    out, _ = model.generate(prompt, max_new_tokens=args.gen_tokens, temperature=0.0)
    gen = out[0, prompt.shape[1]:].tolist()
    model.train()
    return {"gen_distinct_ratio": len(set(gen)) / max(1, len(gen)), "gen_ids": gen}


def main():
    args = build_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    tokens_per_step = args.batch * args.block * args.accum
    model = build_model(args).to(device)
    if args.compile:
        model = torch.compile(model, dynamic=False)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[init] group={args.group} K={args.K} W={model.cfg.feedback_window} "
          f"params={n_params/1e6:.3f}M final_norm={args.final_norm} "
          f"accum={args.accum} tokens/step={tokens_per_step} "
          f"freeze_gamma={GROUPS[args.group]['freeze_gamma']}", flush=True)
    if args.K - 1 < model.cfg.feedback_window:
        print(f"[warn] K={args.K} 的反馈链最多 {args.K-1} 跳，"
              f"W={model.cfg.feedback_window} 不会触发截断", flush=True)

    DS = StreamSlicer if (args.chunk_state or args.stream) else SequentialSlicer
    train_ds = DS(args.data_root, args.block, args.batch, split="train")
    val_ds = DS(args.data_root, args.block, args.batch, split="val")

    n_val_batches = max(1, args.val_tokens // (args.batch * args.block))
    val_batches = []
    val_ds.set_step(0)
    for _ in range(n_val_batches):
        x, y = val_ds.next_batch()
        val_batches.append((x.to(device), y.to(device)))
    print(f"[data] train_tokens={train_ds.n} val_tokens={val_ds.n} "
          f"val_batches={len(val_batches)} ({len(val_batches)*args.batch*args.block} token)",
          flush=True)

    opt = torch.optim.AdamW(make_param_groups(model, args.wd),
                            lr=args.lr, betas=(0.9, 0.95))

    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
        model.load_state_dict(sd)
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        train_ds.load_state_dict(ck["data"])
        print(f"[resume] step={start_step}", flush=True)

    log_path = os.path.join(args.out, "log.jsonl")
    logf = open(log_path, "a")
    t0 = time.time()
    ema = None
    spikes = 0
    best_val = [float("inf")]
    no_improve = 0
    stopped_early = False
    probe = deque(maxlen=args.train_probe_batches)
    eval_every = max(1, args.eval_tokens // tokens_per_step)
    log_every = max(1, args.log_tokens // tokens_per_step)
    gen_prompt = val_batches[0][0][:1, :8]

    def save(step):
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
              "data": train_ds.state_dict(), "args": vars(args)}
        tmp = os.path.join(args.out, "ckpt.pt.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, os.path.join(args.out, "ckpt.pt"))

    model.train()
    state = None
    step = start_step
    while step < args.steps:
        lr = lr_at(step, args, tokens_per_step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.accum):
            x, y = train_ds.next_batch()
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                out = model(x, state=state) if args.chunk_state else model(x)
                logits = out["logits"]
                if args.chunk_state:
                    state = out["state"].detach()
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                       y.reshape(-1)) / args.accum
            loss.backward()
            loss_acc += loss.item()
            probe.append((x, y))
        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.clip).item()
        opt.step()
        step += 1

        loss_v = loss_acc
        ema = loss_v if ema is None else 0.98 * ema + 0.02 * loss_v
        spike = loss_v > ema + 0.5
        spikes += int(spike)

        if step % log_every == 0 or step == start_step + 1:
            rec = {"step": step, "loss": round(loss_v, 4), "ema": round(ema, 4),
                   "lr": round(lr, 6), "grad_norm": round(gn, 3), "spike": bool(spike),
                   "tokens": step * tokens_per_step,
                   "tok_per_s": round((step - start_step) * tokens_per_step /
                                      max(1e-9, time.time() - t0)),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                   if device == "cuda" else 0.0}
            print("[step] " + json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()

        if step % eval_every == 0 or step == args.steps:
            vl = eval_batches(model, val_batches, device, args.chunk_state)
            tr = eval_batches(model, list(probe), device, args.chunk_state) if probe else None
            rec = {"step": step, "kind": "eval", "val_loss": round(vl, 4),
                   "val_ppl": round(math.exp(min(20, vl)), 2),
                   "train_probe_loss": (round(tr, 4) if tr is not None else None),
                   "gap": (round(vl - tr, 4) if tr is not None else None),
                   "spikes_so_far": spikes, "tokens": step * tokens_per_step}
            if args.gen_tokens > 0:
                rec.update(free_gen(model, gen_prompt, args, device))
            if vl < best_val[0] - 1e-4:
                best_val[0] = vl
                no_improve = 0
                torch.save({"model": model.state_dict(), "step": step,
                            "val_loss": vl, "args": vars(args)},
                           os.path.join(args.out, "best.pt"))
            else:
                no_improve += 1
            print("[eval] " + json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if args.stop_on_overfit and no_improve >= args.stop_on_overfit:
                print(f"[early-stop] val 连续 {no_improve} 次未创新低", flush=True)
                stopped_early = True
                break

        if args.ckpt_steps and step % args.ckpt_steps == 0:
            save(step)

    save(step)
    torch.save({"model": model.state_dict(), "step": step,
                "args": vars(args), "data": train_ds.state_dict()},
               os.path.join(args.out, "last.pt"))
    summary = {"group": args.group, "K": args.K, "W": model.cfg.feedback_window,
               "steps": step, "tokens": step * tokens_per_step, "params": n_params,
               "best_val": best_val[0], "spikes": spikes,
               "early_stop": stopped_early,
               "final_gamma": model.gamma_extra.tolist() if args.K > 1 else [],
               "final_lam": model.lam_extra.tolist() if args.K > 1 else [],
               "final_eta": model.eta_extra.tolist() if args.K > 1 else [],
               "wall_s": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("[done] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
