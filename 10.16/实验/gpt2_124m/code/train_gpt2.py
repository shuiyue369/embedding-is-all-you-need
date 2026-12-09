# -*- coding: utf-8 -*-
"""在 FineWeb-10B（GPT-2 BPE uint16 分片）上训练 GPT-2 / 矩阵语义模型。

对照原则（r=1 与 r=4 必须看到**完全相同的 token 序列**）：
  · 每个优化步固定消耗 524,288 token = 512 条 × 1024
  · 每步的窗口 (shard, offset) 由 (seed, step) 生成的 RNG 决定，与 r、micro-batch 无关
  · 因此 r=1 与 r=4 即便 micro-batch 不同，第 k 步读到的 token 也逐位相同

其余沿用 llm.c 的 GPT-2 124M 配方：
  AdamW(0.9,0.95) eps 1e-8 / wd 0.1（仅 ≥2 维参数）/ clip 1.0 /
  warmup 700 步线性到 6e-4，余弦退火到 0 / bf16

用法：
  python3 train_gpt2.py --r 1 --micro 8 --accum 64 --steps 2000
"""
import argparse
import json
import math
from collections import deque
import os
import time

import numpy as np
import torch

from gpt2_matrix import build

T = 1024                 # 上下文长度
TOK_PER_STEP = 524288    # 每步 token 数（llm.c GPT-2 小模型配方）
SEQ_PER_STEP = TOK_PER_STEP // T   # 512


# ------------------------------------------------------------------ 数据
class Shards:
    def __init__(self, files):
        self.files = files
        self.arrs = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.lens = [len(a) for a in self.arrs]

    def batch(self, windows):
        out = np.empty((len(windows), T + 1), dtype=np.int64)
        for i, (si, off) in enumerate(windows):
            a = self.arrs[si]
            out[i] = a[off:off + T + 1]
        x = torch.from_numpy(out)
        return x[:, :-1].contiguous(), x[:, 1:].contiguous()


def step_windows(seed, step, shards: Shards, order: str = "seq"):
    """第 step 步的 512 个窗口。

    order="seq"  ：顺序切块（与 llm.c 一致）——分片按名字排序，片内按 T 对齐顺序切片，
                   一个 epoch 内每个位置恰好被读一次，覆盖率 100%。
    order="rand" ：有放回随机抽窗（旧行为）——1 个 epoch 只有约 64% 的 token 被读过。

    两种模式都只由 (seed, step) 决定，因此不同 r / micro-batch / DDP 布局看到的
    token 序列完全一致。
    """
    HEADER = 512                                    # 分片开头 1024 字节 = 256 个 int = 512 个 uint16 的文件头（对齐 llm.c）
    if order == "seq":
        per = (min(shards.lens) - HEADER) // T      # 每片可用的 T 对齐块数
        total = len(shards.files) * per             # 全局块数
        base = step * SEQ_PER_STEP
        out = []
        for j in range(SEQ_PER_STEP):
            g = (base + j) % total
            si, b = divmod(g, per)
            out.append((si, HEADER + b * T))
        return out

    rng = np.random.default_rng((seed * 1_000_003 + step) % (2 ** 63))
    si = rng.integers(0, len(shards.files), size=SEQ_PER_STEP)
    off = rng.integers(0, 1_000_000_000, size=SEQ_PER_STEP)  # 足够覆盖单个分片
    off = HEADER + off % (min(shards.lens) - HEADER - T - 1)
    return list(zip(si.tolist(), off.tolist()))


def val_batches(seed, shards: Shards, n_batch=20, bs=32):
    rng = np.random.default_rng(seed * 7919 + 13)
    off = rng.integers(0, min(shards.lens) - T - 1, size=(n_batch, bs))
    out = []
    for b in range(n_batch):
        out.append(shards.batch([(0, int(o)) for o in off[b]]))
    return out


# ------------------------------------------------------------------ 调度
def lr_at(step, total, peak=6e-4, warmup=700, cycle_start=0):
    """余弦退火。cycle_start>0 时从该步开启新一轮（用于第二轮退火）。"""
    s = step - cycle_start
    span = total - cycle_start
    if s < warmup:
        return peak * (s + 1) / warmup
    p = (s - warmup) / max(1, span - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


@torch.no_grad()
def evaluate(model, batches, dev, chunk=256):
    model.eval()
    tot, cnt = 0.0, 0
    for x, y in batches:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, c = model.loss(x, y, chunk=chunk, reduction="sum")
        tot += float(s)
        cnt += c
    model.train()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--micro", type=int, default=8, help="每 micro-batch 的序列数")
    ap.add_argument("--accum", type=int, default=0, help="0=自动（512/micro）")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--peak-lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=700)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--data-dir", default="/root/data/fineweb10B")
    ap.add_argument("--val-shard", default="fineweb_val_000000.bin")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true", help="从 --ckpt 续训")
    ap.add_argument("--cycle-start", type=int, default=0,
                    help="从该步重新开始余弦周期（第二轮退火用；0=不重开）")
    ap.add_argument("--no-extra", action="store_true",
                    help="去掉 bq/bk/bv / n1g / n2g / Bp，只保留 row_emb + 多维注意力 + 残差读出")
    ap.add_argument("--data-order", default="seq", choices=["seq", "rand"],
                    help="seq=顺序切块（对齐 llm.c，覆盖率 100%%）；rand=有放回随机抽窗（旧行为）")
    ap.add_argument("--readout", default="mean", choices=["mean", "res"],
                    help="mean=固定 1/r 平均读出（梯度对称）；res=残差读出（gate 可学）")
    ap.add_argument("--holdout", default="",
                    help="整个从训练集剔除、仅用于验证的分片（如 fineweb_train_000099.bin）")
    ap.add_argument("--row-std", type=float, default=0.02,
                    help="row_emb 初始化幅度（0.02=与 token 嵌入同量级）")
    ap.add_argument("--mlp-row-bias", type=int, default=0, help="1=MLP 每行独立偏置（正交初始化）"
                    )
    ap.add_argument("--row-lora-q", type=int, default=0,
                    help="逐行低秩投影的秩 q（每行 = h + b_i + U_i V_i h)，0=关闭")
    ap.add_argument("--ddp", action="store_true",
                    help="多卡数据并行（配合 torchrun --nproc_per_node=N）")
    ap.add_argument("--n-head", type=int, default=12,
                    help="注意力头数；d=768 时 12→hd64、16→hd48、24→hd32。"
                         "注意：头数不改变参数量，只改变每个头的投影子空间宽度与注意力图数量")
    args = ap.parse_args()

    accum = args.accum or (SEQ_PER_STEP // args.micro)
    assert accum * args.micro == SEQ_PER_STEP, \
        f"micro×accum 必须等于 {SEQ_PER_STEP}（当前 {args.micro}×{accum}）"

    # ---- 分布式：每张卡负责 SEQ_PER_STEP/world 条序列，合起来仍是同样 512 条
    rank, world = 0, 1
    if args.ddp:
        import torch.distributed as dist
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local)
        dev = f"cuda:{local}"
        dist.init_process_group("nccl")
        assert accum % world == 0, f"accum({accum}) 必须能被卡数({world})整除"
    else:
        dev = "cuda"
    accum_local = accum // world
    MAIN = (rank == 0)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    SHARD_BYTES = 200001024          # 100M token × uint16
    MIN_BYTES = 2 * 1024 * 1024      # 允许小于 100M 的分片（SFT 等小数据集）
    train_files = sorted(
        os.path.join(args.data_dir, f) for f in os.listdir(args.data_dir)
        if f.startswith("fineweb_train_") and f.endswith(".bin")
        and MIN_BYTES <= os.path.getsize(os.path.join(args.data_dir, f)) <= SHARD_BYTES)
    if not train_files:
        raise SystemExit("没有完整分片（每个应为 200001024 字节）")

    # ---- 留出验证集：把指定分片整个从训练里剔除，只用于验证 ----
    holdout_path = ""
    if args.holdout:
        cand = os.path.join(args.data_dir, args.holdout)
        if not os.path.exists(cand):
            raise SystemExit(f"留出分片不存在：{cand}")
        if cand in train_files:
            train_files.remove(cand)
            holdout_path = cand
            print(f"  [留出] 已把 {args.holdout} 从训练集剔除，仅用于验证", flush=True)
        else:
            raise SystemExit(f"留出分片不在训练列表里：{cand}")

    print(f"  训练分片 {len(train_files)} 个 = {len(train_files)*0.1:.1f}B token"
          f"　采样顺序={args.data_order}", flush=True)
    val = Shards([os.path.join(args.data_dir, args.val_shard)])
    val_hold = Shards([holdout_path]) if holdout_path else None
    tr = Shards(train_files)

    model = build(r=args.r, row_std=args.row_std, extra=not args.no_extra,
                  mlp_row_bias=bool(args.mlp_row_bias), n_head=args.n_head,
                  row_lora_q=args.row_lora_q, readout=args.readout).to(dev)
    npar = model.n_params()
    print(f"  r={args.r}  params={npar:,}  layers=12 d=768 heads={args.n_head} "
          f"(hd=768/{args.n_head}={768//args.n_head})  "
          f"micro={args.micro} accum={accum} tokens/step={TOK_PER_STEP}", flush=True)

    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            nodecay.append(p)
    groups = [{"params": decay, "weight_decay": args.wd},
              {"params": nodecay, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-8,
                            fused=True)
    for g in opt.param_groups:
        g.setdefault("lr_scale", 1.0)

    start_step, best = 0, float("inf")
    if args.resume and args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        # 头数变了但参数形状不变（d 和 3d 都没变），load_state_dict 会静默成功，
        # 实际上是把旧头划分的权重塞进新头划分 —— 必须拦下来
        ck_heads = ck.get("n_head", 12)
        if ck_heads != args.n_head:
            raise SystemExit(
                f"检查点的 n_head={ck_heads} 与命令行的 --n-head {args.n_head} 不一致；"
                f"形状相同会静默载入错误的头划分，请换 --ckpt 或显式确认。")
        try:
            model.load_state_dict(ck["model"])
        except RuntimeError as e:
            # 新增参数不在旧检查点里 → 保留初始化值
            missing = model.load_state_dict(ck["model"], strict=False)
            print(f"  [resume] 检查点缺少新参数、保持初始化："
                  f"{list(missing.missing_keys)[:4]}{'…' if len(missing.missing_keys) > 4 else ''}",
                  flush=True)
        try:
            opt.load_state_dict(ck["opt"])
        except Exception as e:
            print(f"  [resume] 优化器状态不匹配，仅恢复权重：{e}", flush=True)
        start_step = int(ck.get("step", 0))
        best = float(ck.get("best", float("inf")))
        print(f"  [resume] 从 step {start_step} 继续（best {best:.4f}）", flush=True)

    run = model
    if args.compile:
        run = torch.compile(model)
        print("  [compile] 已编译", flush=True)
    if args.ddp and MAIN:
        print(f"  [ddp] 世界大小 {world}，每卡 accum {accum_local}，"
              f"每步合计仍是 {SEQ_PER_STEP} 条序列（手动 all-reduce 梯度）", flush=True)

    def raw_model():
        return getattr(run, "_orig_mod", run)

    def sync_grads():
        """手动梯度同步：各卡算自己那半，取平均 = 整个大 batch 的平均梯度。"""
        if world <= 1:
            return
        flat = []
        for p_ in raw_model().parameters():
            if p_.grad is not None:
                flat.append(p_.grad)
        if not flat:
            return
        buf = torch._utils._flatten_dense_tensors(flat)
        torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
        buf.div_(world)                      # 求和后除以卡数 = 平均
        for g_, s_ in zip(flat, torch._utils._unflatten_dense_tensors(buf, flat)):
            g_.copy_(s_)

    vb = val_batches(args.seed, val)
    vb_hold = val_batches(args.seed + 17, val_hold) if val_hold is not None else None
    # 训练损失最优检查点（用最近 20 步的平滑值，避免单 batch 噪声）
    best_path = args.ckpt.replace(".pt", "_best.pt") if args.ckpt else ""
    best_train, best_train_step, last_best_save = float("inf"), -1, -10 ** 9
    recent_train = deque(maxlen=20)
    out = args.out or f"/root/results/r{args.r}{('_' + args.tag) if args.tag else ''}.jsonl"
    if MAIN:
        os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    tok_done = start_step * TOK_PER_STEP

    for step in range(start_step, args.steps):
        lr = lr_at(step, args.steps, args.peak_lr, args.warmup, args.cycle_start)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)
        wins = step_windows(args.seed, step, tr, args.data_order)
        if world > 1:
            lo, hi = rank * accum_local * args.micro, (rank + 1) * accum_local * args.micro
            wins = wins[lo:hi]
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for m in range(accum_local):
            chunk_w = wins[m * args.micro:(m + 1) * args.micro]
            x, y = tr.batch(chunk_w)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, c = run.loss(x, y, chunk=256, reduction="sum")
                # 除以 micro*T*accum：得到「整个优化步所有 micro-batch 的每 token 平均梯度」
                loss = s / (args.micro * T * accum_local)
            loss.backward()
            tot_loss += float(s) / (accum_local * args.micro * T)
        if world > 1:
            sync_grads()                       # 各卡梯度求和 = 单卡大全批的梯度
            t_ = torch.tensor([tot_loss], device=dev)
            torch.distributed.all_reduce(t_)
            tot_loss = float(t_) / world
        if args.clip and args.clip > 0:
            torch.nn.utils.clip_grad_norm_(raw_model().parameters(), args.clip)
        opt.step()
        tok_done += TOK_PER_STEP

        # ---- 训练损失最优检查点 ----
        recent_train.append(tot_loss)
        train_avg = sum(recent_train) / len(recent_train)
        if (MAIN and best_path and len(recent_train) == recent_train.maxlen
                and train_avg < best_train - 1e-3
                and step - last_best_save >= 100):
            best_train, best_train_step, last_best_save = train_avg, step, step
            torch.save({"model": raw_model().state_dict(), "opt": opt.state_dict(),
                        "step": step + 1, "r": args.r, "n_head": args.n_head, "best": best_train,
                        "train_avg20": train_avg, "args": vars(args)}, best_path)
            print(f"       [best] 训练损失新低 {train_avg:.4f} (20 步均值) → {os.path.basename(best_path)}",
                  flush=True)

        if step % 10 == 0 or step == args.steps - 1:
            sp = (time.time() - t0) / (step - start_step + 1)
            if MAIN:
                print(f"  step {step:>6}/{args.steps}  loss {tot_loss:.4f}  "
                      f"lr {lr:.2e}  {sp:.2f}s/step  {TOK_PER_STEP / sp / 1e3:.0f}k tok/s  "
                      f"{tok_done/1e9:.3f}B tok", flush=True)

        if ((step + 1) % args.eval_every == 0 or step == args.steps - 1) and MAIN:
            rm = raw_model()
            vl = evaluate(rm, vb, dev)
            vl_hold = evaluate(rm, vb_hold, dev) if vb_hold is not None else float("nan")
            try:
                xd, _yd = vb[0]
                diag = rm.row_diag(xd.to(dev))
            except Exception as e:
                print(f"  [eval] 诊断失败但继续训练：{type(e).__name__}: {e}", flush=True)
                diag = {}
            rec = {"step": step + 1, "tokens": tok_done, "train_loss": tot_loss,
                   "val_loss": vl, "val_holdout": vl_hold,
                   "ppl": math.exp(min(vl, 20)),
                   "ppl_holdout": (math.exp(min(vl_hold, 20)) if vb_hold is not None else float("nan")),
                   "lr": lr, "train_avg20": train_avg,
                   "best_train_avg20": best_train,
                   "secs": time.time() - t0, "r": args.r, "params": npar,
                   "micro": args.micro, "accum": accum, "world": world, **diag,
                         "row_params_norm": float(sum(
                       float(p_.detach().float().norm())
                       for n_, p_ in rm.named_parameters()
                       if n_.split(".")[-1] in ("bq", "bk", "bv", "n1g", "n2g", "Bp")))}
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            star = " *" if vl < best else ""
            best = min(best, vl)
            hold_s = (f"  holdout {vl_hold:.4f}" if vb_hold is not None else "")
            print(f"       [eval] val {vl:.4f}  ppl {math.exp(min(vl,20)):.2f}{hold_s}  "
                  f"rowrank {diag.get('row_effrank', 0):.2f}  cos {diag.get('row_cos', 0):.3f}{star}",
                  flush=True)
        if world > 1 and ((step + 1) % args.eval_every == 0 or step == args.steps - 1):
            torch.distributed.barrier()

        if args.ckpt and (step + 1) % args.save_every == 0 and MAIN:
            raw = raw_model()
            torch.save({"model": raw.state_dict(), "opt": opt.state_dict(),
                        "step": step + 1, "r": args.r, "n_head": args.n_head, "best": best,
                        "args": vars(args)}, args.ckpt)

    rm = raw_model()
    if MAIN:
        vl = evaluate(rm, vb, dev)
        print(f"\n  最终 val {vl:.4f}  ppl {math.exp(min(vl,20)):.3f}  "
              f"（{tok_done/1e9:.3f}B token, {(time.time()-t0)/60:.1f} min）", flush=True)
        if args.ckpt:
            torch.save({"model": rm.state_dict(), "opt": opt.state_dict(),
                        "step": args.steps, "r": args.r, "n_head": args.n_head, "best": best,
                        "args": vars(args)}, args.ckpt)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"final": True, "val_loss": vl, "ppl": math.exp(min(vl, 20)),
                                "tokens": tok_done, "secs": time.time() - t0,
                                "r": args.r, "params": npar}) + "\n")
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
