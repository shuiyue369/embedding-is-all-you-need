# -*- coding: utf-8 -*-
"""
矩阵语义 transformer：把 1024 维语义reshape成 m×n 矩阵，block 在矩阵空间原生运算
=====================================================================================
与向量版的根本区别：
  - attention: Q_h = W_ql[h]·X·W_qr[h]（左右双线性），分数 = Frobenius 内积 <Q,K>
  - MLP:       H = Σ_h W1_l[h]·X·W1_r[h];  GELU;  out = Σ_h W2_l[h]·H·W2_r[h]
  - 每个双线性因子只有 m² 或 n² 个参数 → 一个"矩阵 block"比同维向量 block 便宜一个量级
形状可配：--shape 32,32 / 16,64 / 64,16（总语义维度都是 m×n）
输出到 stdout（CUDA 解释器无写权限），由外层 shell 重定向保存。
复用 semantic_halving_transformer.py 的数据管线。
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from semantic_halving_transformer import load_poems, build_vocab, encode_corpus


class Bilinear(nn.Module):
    """一组并行双线性映射: out = Σ_h W_l[h]·X·W_r[h] / sqrt(H)，保持尺度稳定。"""

    def __init__(self, m, n, n_maps, out_n=None):
        super().__init__()
        self.H = n_maps
        self.m, self.n = m, n if out_n is None else n
        no = n if out_n is None else out_n
        # 初始化尺度: 左乘按 1/sqrt(m)、右乘按 1/sqrt(n) 缩放，使每个 map 在初始化时近似保尺度
        self.W_l = nn.Parameter(torch.randn(n_maps, m, m) * (m ** -0.5) / math.sqrt(n_maps))
        self.W_r = nn.Parameter(torch.randn(n_maps, n, n) * (n ** -0.5) / math.sqrt(n_maps))
        self.out_n = no

    def forward(self, x):
        # x: (B, T, m, n) -> (B, T, m, n)
        return torch.einsum("hmk,btkn,hnl->btml", self.W_l, x, self.W_r)


class MatrixAttention(nn.Module):
    """矩阵 self-attention：per-head 双线性 Q/K/V，Frobenius 内积打分。"""

    def __init__(self, m, n, n_heads):
        super().__init__()
        self.H = n_heads
        self.m, self.n = m, n
        self.q = Bilinear(m, n, n_heads)
        self.k = Bilinear(m, n, n_heads)
        self.v = Bilinear(m, n, n_heads)
        # head 输出 (m, H*n) 拼宽边 → 投影回 (m, n)
        self.o_l = nn.Parameter(torch.randn(m, m) * (m ** -0.5))
        self.o_r = nn.Parameter(torch.randn(n_heads * n, n) * ((n_heads * n) ** -0.5))

    def forward(self, x):
        B, T, m, n = x.shape
        q = self.q(x)  # (B,T,m,n)
        k = self.k(x)
        v = self.v(x)
        # Frobenius 内积打分：(B, T, T)
        scores = torch.einsum("btml,bsml->bts", q, k) / math.sqrt(m * n)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
        ctx = torch.einsum("bts,bsml->btml", scores, v)          # 加权平均仍是矩阵
        ctx = ctx.repeat_interleave(self.H, dim=3)              # (B,T,m,H*n) 拼 head
        return torch.einsum("mk,btkl,ln->btmn", self.o_l, ctx, self.o_r)


class MatrixBlock(nn.Module):
    def __init__(self, m, n, n_heads=4, mlp_maps=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(m * n)
        self.attn = MatrixAttention(m, n, n_heads)
        self.ln2 = nn.LayerNorm(m * n)
        self.fc1 = Bilinear(m, n, mlp_maps)
        self.fc2 = Bilinear(m, n, mlp_maps)
        self.act = nn.GELU()

    def forward(self, x):  # x: (B, T, m, n)
        B, T, m, n = x.shape
        h = self.ln1(x.reshape(B, T, m * n)).reshape(B, T, m, n)
        x = x + self.attn(h)
        h = self.ln2(x.reshape(B, T, m * n)).reshape(B, T, m, n)
        x = x + self.fc2(self.act(self.fc1(h)))
        return x


class MatrixSemanticTransformer(nn.Module):
    def __init__(self, vocab_size, m, n, n_blocks=2, n_heads=4,
                 mlp_maps=4, max_len=128, emb_rank=0):
        super().__init__()
        self.m, self.n = m, n
        d = m * n
        self.emb_rank = emb_rank
        if emb_rank:
            # 低秩分解 embedding（ALBERT 式）：U(V×r)·V(r×d)，参数从 V×d 降到 r(V+d)
            self.emb_u = nn.Embedding(vocab_size, emb_rank)
            self.emb_v = nn.Linear(emb_rank, d, bias=False)
        else:
            self.embed = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(
            [MatrixBlock(m, n, n_heads, mlp_maps) for _ in range(n_blocks)])
        self.ln_f = nn.LayerNorm(d)
        if emb_rank:
            # 低秩输出头：d -> r -> vocab，emb_u 同时服务输入与输出（与 embedding 绑定）
            self.head_down = nn.Linear(d, emb_rank, bias=False)
        else:
            self.lm_head = nn.Linear(d, vocab_size, bias=False)
            self.lm_head.weight = self.embed.weight  # 权重绑定
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        if self.emb_rank:
            x = self.emb_v(self.emb_u(idx))
        else:
            x = self.embed(idx)
        x = x + self.pos(torch.arange(T, device=idx.device))[None, :, :]
        x = x.reshape(B, T, self.m, self.n)          # ★ 向量化语义 → 矩阵语义
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x.reshape(B, T, self.m * self.n))
        if self.emb_rank:
            return {"logits": F.linear(self.head_down(x), self.emb_u.weight)}
        return {"logits": self.lm_head(x)}

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", type=str, default="32,32", help="m,n，m*n=语义维度")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp-maps", type=int, default=4)
    ap.add_argument("--poems", type=int, default=60000)
    ap.add_argument("--val-poems", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=48)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr-decay-steps", type=int, default=0,
                    help="余弦衰减周期；0 = 等于 --steps。短程公平对比时设为长程步数")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-samples", type=int, default=4)
    ap.add_argument("--ckpt", type=str, default="",
                    help="checkpoint 文件路径；设置后每轮 eval 自动保存，存在则自动断点续跑")
    ap.add_argument("--save-every", type=int, default=0,
                    help="每多少步额外保存一次（0 = 只在 eval 时保存）")
    ap.add_argument("--emb-rank", type=int, default=0,
                    help="低秩分解 embedding 的秩 r（0=完整 embedding + 权重绑定）")
    args = ap.parse_args()

    m, n = (int(x) for x in args.shape.split(","))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    poems = load_poems(limit=args.poems + args.val_poems)
    train_poems, val_poems = poems[:args.poems], poems[args.poems:]
    vocab = build_vocab(train_poems + val_poems, min_freq=args.min_freq)
    train_ids = encode_corpus(train_poems, vocab)
    val_ids = encode_corpus(val_poems, vocab)
    V = len(vocab)
    print(f"DATA poems_train={len(train_poems)} poems_val={len(val_poems)} "
          f"vocab={V} load_s={time.time()-t0:.1f}", flush=True)

    model = MatrixSemanticTransformer(
        vocab_size=V, m=m, n=n, n_blocks=args.blocks, n_heads=args.heads,
        mlp_maps=args.mlp_maps, max_len=args.seq + 8,
        emb_rank=args.emb_rank).to(device)
    n_params = model.n_params()
    print(f"PARAMS total={n_params/1e6:.2f}M shape={m}x{n} d={m*n} "
          f"blocks={args.blocks} heads={args.heads} mlp_maps={args.mlp_maps} "
          f"emb_rank={args.emb_rank} device={device} torch={torch.__version__}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=args.wd)

    decay_steps = args.lr_decay_steps or args.steps

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = (step - args.warmup) / max(1, decay_steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def sample_batch(ids, batch, seq):
        n_max = len(ids) - seq - 1
        starts = [random.randint(0, n_max - 1) for _ in range(batch)]
        x = torch.tensor([[ids[s + i] for i in range(seq)] for s in starts], dtype=torch.long)
        y = torch.tensor([[ids[s + 1 + i] for i in range(seq)] for s in starts], dtype=torch.long)
        return x.to(device), y.to(device)

    @torch.no_grad()
    def evaluate(n_windows=256):
        model.eval()
        tot_ce, tot_acc, cnt = 0.0, 0.0, 0
        for _ in range(n_windows // args.batch):
            x, y = sample_batch(val_ids, args.batch, args.seq)
            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                out = model(x)
            tot_ce += F.cross_entropy(out["logits"].float().reshape(-1, V),
                                      y.reshape(-1)).item()
            tot_acc += (out["logits"].argmax(-1) == y).float().mean().item()
            cnt += 1
        model.train()
        return {"main": tot_ce / cnt, "acc": tot_acc / cnt}

    model.train()
    history = []

    # ---------------- checkpoint：断点续跑，RNG 全量保存保证采样序列一致 ----------------
    def save_ckpt(step):
        if not args.ckpt:
            return
        ck = {"model": model.state_dict(), "opt": opt.state_dict(),
              "step": step, "py_rng": random.getstate(),
              "torch_rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None}
        tmp = args.ckpt + ".tmp"
        torch.save(ck, tmp)
        os.replace(tmp, args.ckpt)  # 原子替换，中断也不会写坏 checkpoint

    start_step = 0
    if args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        random.setstate(ck["py_rng"])
        # torch.set_rng_state 只接受 CPU ByteTensor；map_location=device 会把 RNG 状态一起搬到 CUDA，
        # 必须显式搬回 CPU（CPU 版解释器跑不出这个 bug，所以之前验证没暴露）。
        rng = ck["torch_rng"]
        if torch.is_tensor(rng):
            rng = rng.detach().to("cpu").to(torch.uint8)
        torch.set_rng_state(rng)
        if device == "cuda" and ck["cuda_rng"] is not None:
            # CUDA 的 RNG 状态同样必须喂 CPU ByteTensor（generator state 本就存在 CPU 内存）
            torch.cuda.set_rng_state_all([r.detach().to("cpu").to(torch.uint8)
                                          for r in ck["cuda_rng"]])
        print(f"RESUMED ckpt={args.ckpt} start_step={start_step}", flush=True)

    for step in range(start_step, args.steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = sample_batch(train_ids, args.batch, args.seq)
        with torch.autocast(device_type=device, dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            out = model(x)
            loss = F.cross_entropy(out["logits"].reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0 or step == start_step:
            rec = {"step": step + 1, "loss": round(loss.item(), 4),
                   "lr": round(lr, 6), "s": round(time.time() - t0, 1)}
            history.append(rec)
            print("STEP " + json.dumps(rec), flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = evaluate()
            print(f"EVAL {json.dumps({'step': step+1, **ev})}", flush=True)
            save_ckpt(step + 1)
        elif args.save_every and (step + 1) % args.save_every == 0:
            save_ckpt(step + 1)

    @torch.no_grad()
    def generate(seed_text, max_new=40, temperature=0.8):
        model.eval()
        ids = [vocab.get(ch, vocab["<unk>"]) for ch in seed_text][: args.seq]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        g = torch.Generator(device=device).manual_seed(args.seed)
        for _ in range(max_new):
            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                logits = model(x[:, -args.seq:])["logits"][0, -1].float()
            probs = (logits / temperature).softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=g).item()
            ids.append(nxt)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            if nxt == vocab["<sep>"]:
                break
        return "".join(k for k, v in vocab.items() if v in ids[len(seed_text):]
                       and v not in (vocab["<sep>"],))

    for seed_text in ["春风", "明月", "山高水长", "人生"][: args.gen_samples]:
        print(f"SAMPLE seed={seed_text!r} text={generate(seed_text)!r}", flush=True)

    final = evaluate(n_windows=512)
    result = {"params_M": round(n_params / 1e6, 2), "shape": [m, n], "d": m * n,
              "vocab": V, "train_poems": len(train_poems),
              "final_val": {k: round(v, 4) for k, v in final.items()},
              "train_time_s": round(time.time() - t0, 1),
              "history": history[:: max(1, len(history) // 40)]}
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
