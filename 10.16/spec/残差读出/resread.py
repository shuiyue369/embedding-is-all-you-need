# -*- coding: utf-8 -*-
"""行模型 + 两种读出（干净重写版）

====================== 结构 ======================

状态 x : (B, L, r, d)   —— 每个 token 是一个 r×d 矩阵

前向：
  0. x = tok(ids)[:, :, None, :] + row_emb[None, None]        (B,L,r,d)
  1. 每个 block 内：
       h = RMSRow(x, g1)                       逐行归一化，增益 (r,d)
       q,k,v = h @ W{q,k,v} + b{q,k,v}         W 是 d×d 且 **r 行共用**，b 是 (r,d)
       RoPE 施加在 q,k 上，**每行各自按位置旋转**
       score[b,s,t,i,j] = <q[b,s,i], k[b,t,j]> / sqrt(d)       (B,L,L,r,r)
       att  = softmax(score, dim=2)            ← 沿 **t（token 轴）** 归一化
       out[b,s,i] = Σ_t Σ_j att[b,s,t,i,j] · v[b,t,j]           (B,L,r,d)
       out = out / sqrt(r)
       x += Wo(out)
       h = RMSRow(x, g2)
       y = GELU(Σ_j B[i,j,m] · h[b,t,j,m])     B: (r,r,d)  只在单 token 内混行
       x += W2 GELU(W1 y)
  2. s = RMSRow(x, gF)          ← **gF 形状是 (d,)，行间共享**（不给逐行自由度）
  3. 逐行算分：lg[b,ℓ,i,v] = <s[b,ℓ,i], E[v]>                    (B,L,r,V)
  4. 读出（在**得分空间**）：
       mean: logits = (1/r) Σ_i lg[:,:,:,i,:]
       res : logits = (1/r) Σ_i lg_i  +  Σ_{i=1}^{r-1} t_i (lg_{i+1} − lg_i)
             等价于 logits = Σ_i w_i lg_i，w_i = 1/r + t_{i-1} − t_i，Σw = 1
             t 初值 0 => 严格等于 mean
  5. logits = logits 与 E 绑定（权重绑定），交叉熵

为什么把读出放在得分空间：
  两种读出的差别只在"用哪组权重把 r 个向量合成一个"。
  合成权重是标量时，先合成再投影 与 先投影再合成 完全等价（内积是线性的）：
      (Σ_i w_i s_i) Eᵀ  ≡  Σ_i w_i (s_i Eᵀ)
  这里按用户要求**逐行算分再合成**，形式直观；两者数值完全相同。

参数量（d=512, V=4002, 2 blocks）：
  词嵌入 V·d、row_emb r·d、gF d
  每个 block: 4 个 d×d（q,k,v,o） + 3·r·d（qkv 偏置） + 2·r·d（两个 norm 增益）
              + r²·d（B） + 2·4d²（fc1,fc2）
  res 额外只有 r−1 个标量。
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))


# ------------------------------------------------------------------ RoPE
def rope_tables(T, dh, device, dtype):
    assert dh % 2 == 0, "RoPE 需要偶数维"
    half = dh // 2
    pos = torch.arange(T, device=device, dtype=torch.float32)
    inv = torch.exp(-math.log(10000.0)
                    * torch.arange(half, device=device, dtype=torch.float32) / half)
    ang = pos[:, None] * inv[None, :]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x, cos, sin, T):
    """x: (B,L,r,d)，每行各自旋转（相位只由位置决定，行间共享）。"""
    half = x.shape[-1] // 2
    c = cos[:T].reshape(T, 1, half)       # (T,1,half) 对齐到 L 维，行维广播
    s = sin[:T].reshape(T, 1, half)
    xr = x.reshape(*x.shape[:-1], half, 2)
    x0, x1 = xr[..., 0], xr[..., 1]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c],
                       dim=-1).reshape(*x.shape[:-1], x.shape[-1])


# ------------------------------------------------------------------ 归一化
class RMS(nn.Module):
    """逐行 RMSNorm。gain_shape=(r,d) 时逐行独立；=(d,) 时行间共享。"""

    def __init__(self, gain_shape, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(*gain_shape))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


# ------------------------------------------------------------------ block
class Block(nn.Module):
    def __init__(self, d, r, mlp_ratio=4.0, j_mode="sqrt"):
        super().__init__()
        self.d, self.r, self.j_mode = d, r, j_mode
        self.n1, self.n2 = RMS((r, d)), RMS((r, d))
        self.Wq, self.Wk, self.Wv, self.Wo = (nn.Linear(d, d, bias=False)
                                              for _ in range(4))
        self.bq = nn.Parameter(torch.zeros(r, d))
        self.bk = nn.Parameter(torch.zeros(r, d))
        self.bv = nn.Parameter(torch.zeros(r, d))
        self.B = nn.Parameter(torch.zeros(r, r, d))
        h = int(mlp_ratio * d)
        self.fc1, self.fc2 = nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)
        # 初始化：Wo、fc2 置零（block 起点为恒等）；B 近似恒等（每行先等于自己）
        for m in (self.Wo, self.fc2):
            nn.init.zeros_(m.weight)
        with torch.no_grad():
            self.B.zero_()
            for i in range(r):
                self.B[i, i, :] = 1.0 + 0.02 * torch.randn(d)

    def attn(self, x, causal):
        B, L, r, d = x.shape
        h = self.n1(x)
        q = self.Wq(h) + self.bq
        k = self.Wk(h) + self.bk
        v = self.Wv(h) + self.bv
        cos, sin = rope_tables(L, d, x.device, q.dtype)
        q = apply_rope(q, cos, sin, L)
        k = apply_rope(k, cos, sin, L)
        # (B,L,L,r,r)：对每对 (查询 token s, 键 token t)，得到一个 r×r 矩阵
        score = torch.einsum("bsim,btjm->bstij", q, k) * d ** -0.5
        if causal:
            mask = torch.ones(L, L, dtype=torch.bool, device=x.device).triu(1)
            score = score.masked_fill(mask[None, :, :, None, None], float("-inf"))
        att = score.float().softmax(2).to(v.dtype)   # ← 沿 t 归一化
        out = torch.einsum("bstij,btjm->bsim", att, v)
        if r > 1 and self.j_mode == "sqrt":
            out = out / math.sqrt(r)
        return out

    def mlp(self, x):
        h = self.n2(x)
        y = F.gelu(torch.einsum("btjd,ijd->btid", h, self.B))   # 单 token 内混行
        return self.fc2(F.gelu(self.fc1(y)))

    def forward(self, x, causal=True):
        x = x + self.Wo(self.attn(x, causal))
        x = x + self.mlp(x)
        return x


# ------------------------------------------------------------------ 模型
def orth_rows(r, d):
    a = torch.randn(r, d)
    q, _ = torch.linalg.qr(a.t())
    return q.t()


class ResReadLM(nn.Module):
    def __init__(self, vocab, d=512, r=2, n_blocks=2, mlp_ratio=4.0,
                 readout="mean", row_std=0.02, j_mode="sqrt"):
        super().__init__()
        assert readout in ("mean", "res"), readout
        self.vocab, self.d, self.r, self.readout = vocab, d, r, readout
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        # 行嵌入：正交初始化，使 r 行一开始就彼此不同（行间内积为 0）
        self.row_emb = nn.Parameter(
            orth_rows(r, d) * (row_std * math.sqrt(d)))
        self.blocks = nn.ModuleList(
            [Block(d, r, mlp_ratio, j_mode) for _ in range(n_blocks)])
        # 最终归一化：增益**行间共享 (d,)**，不给逐行自由度
        self.nf = RMS((d,))
        # 残差读出：r-1 个标量，初值 0 => 起点严格等于 mean
        if readout == "res" and r > 1:
            self.gate = nn.Parameter(torch.zeros(r - 1))

    def forward(self, ids, return_logits_each=False):
        x = self.tok(ids)[:, :, None, :] + self.row_emb[None, None]
        for b in self.blocks:
            x = b(x)
        s = self.nf(x)                                   # (B,L,r,d)
        E = self.tok.weight                              # 权重绑定
        lg = torch.einsum("blrd,vd->blrv", s, E)         # (B,L,r,V) 逐行得分
        if self.readout == "mean":
            out = lg.mean(2)
        else:
            base = lg.mean(2)                            # (B,L,V)
            if self.r == 1:
                out = base
            else:
                diff = lg[:, :, 1:, :] - lg[:, :, :-1, :]    # (B,L,r-1,V)
                # 注意下标必须同名才能收缩（写 "i" 会变成广播，不是加权）
                out = base + torch.einsum("blrv,r->blv", diff, self.gate)
        return (out, lg) if return_logits_each else out

    def weights(self):
        """返回有效行权重 w（res）或均匀权重（mean）"""
        r = self.r
        if self.readout == "mean" or r == 1:
            return [1.0 / r] * r
        t = self.gate.detach().flatten().tolist()
        tt = [0.0] + t + [0.0]
        return [1.0 / r + tt[j] - tt[j + 1] for j in range(r)]


# ------------------------------------------------------------------ 数据
def get_data(vocab_size=4000, block=128, data="orig"):
    """data="orig" 用原 4 类语料（现场建词表）；
    data="ext" 用冻结词表 + 扩展语料（新增 10 类拼接），验证集保持不变。

    ext 模式下训练流以 numpy int32 保存（4 字节/token），避免 1B token 转 long
    吃掉 8 GB 内存。验证集仍转成 torch long（只有 1.2M token），
    这样 eval 的取样顺序与之前完全一致，val 数值仍可比。
    """
    if data == "ext":
        import numpy as np
        with open(os.path.join(HERE, "vocab.json"), encoding="utf-8") as f:
            V = len(json.load(f)["itos"])
        tr = np.load(os.path.join(HERE, "ext_train_ids.npy"))
        va_np = np.load(os.path.join(HERE, "val_ids.npy"))
        return (tr, torch.as_tensor(va_np, dtype=torch.long), V)
    import corpora_thuc
    docs = corpora_thuc.load_thucnews()
    tr, va = docs[:-800], docs[-800:]
    stoi, itos = corpora_thuc.build_char_vocab(tr, max_vocab=vocab_size)
    return (torch.as_tensor(corpora_thuc.encode_stream(tr, stoi), dtype=torch.long),
            torch.as_tensor(corpora_thuc.encode_stream(va, stoi), dtype=torch.long),
            len(itos))


def batches(ids, block, batch, steps, seed=0):
    """ids 可以是 torch 张量（保持原取样顺序）或 numpy int32（大语料省内存）。"""
    if isinstance(ids, torch.Tensor):
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            st = torch.randint(0, len(ids) - block - 1, (batch,), generator=g)
            yield torch.stack([ids[i:i + block + 1] for i in st])
    else:
        import numpy as np
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            st = rng.integers(0, len(ids) - block - 1, size=batch)
            yield torch.from_numpy(
                np.stack([ids[s:s + block + 1] for s in st])).long()


# ------------------------------------------------------------------ 训练
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=2)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--readout", default="mean", choices=["mean", "res"])
    ap.add_argument("--data", default="orig", choices=["orig", "ext"],
                    help="orig=原 4 类语料（现场建词表）；ext=冻结词表+扩展语料")
    ap.add_argument("--tokens", type=float, default=3e8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-nb", type=int, default=32)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tr_ids, va_ids, V = get_data(block=args.block, data=args.data)
    n_tr = len(tr_ids)
    print("data={}  训练 token {:,}  预算 {:,}  =>  约 {:.2f} 遍".format(
        args.data, n_tr, int(args.tokens), args.tokens / max(1, n_tr)), flush=True)
    tag = args.tag or "thuc_r{}_d{}_b{}_{}".format(
        args.r, args.d, args.blocks, args.readout)
    eff = args.batch * args.accum
    steps = max(50, int(args.tokens // (eff * args.block)))

    m = ResReadLM(V, d=args.d, r=args.r, n_blocks=args.blocks,
                  readout=args.readout).to(dev)
    n_par = sum(p.numel() for p in m.parameters())
    # 权重衰减只加在矩阵上；偏置、norm 增益、行嵌入、gate 不衰减
    def is_no_wd(name):
        return (name.endswith(".g") or name == "row_emb" or name == "gate"
                or name in ("bq", "bk", "bv"))

    decay = [p for n, p in m.named_parameters() if p.ndim > 1 and not is_no_wd(n)]
    no_decay = [p for n, p in m.named_parameters()
                if not (p.ndim > 1 and not is_no_wd(n))]
    opt = torch.optim.AdamW(decay, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    opt2 = torch.optim.AdamW(no_decay, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    print("device={} tag={} vocab={} params={:,} steps={} 等效批次={} "
          "tokens={:,} readout={}".format(
              dev, tag, V, n_par, steps, eff, steps * eff * args.block,
              args.readout), flush=True)

    start, best, bad = 0, float("inf"), 0
    if args.resume and args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
        m.load_state_dict(ck["model"])
        try:
            opt.load_state_dict(ck["opt"])
            opt2.load_state_dict(ck["opt2"])
        except Exception:
            pass
        start, best, bad = ck.get("step", 0), ck.get("best", float("inf")), ck.get("bad", 0)
        print("[resume] step {} best={:.4f} bad={}".format(start, best, bad), flush=True)

    def lr_at(step):
        warm = max(50, int(steps * 0.02))
        if step < warm:
            return args.lr * (step + 1) / warm
        q = (step - warm) / max(1, steps - warm)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * q)))

    def evaluate():
        m.eval()
        tot, t1, t5, n = 0.0, 0, 0, 0
        with torch.no_grad():
            for xb in batches(va_ids, args.block, 8, args.eval_nb, seed=999):
                xb = xb.to(dev)
                lg = m(xb[:, :-1])
                y = xb[:, 1:]
                tot += float(F.cross_entropy(
                    lg.reshape(-1, V).float(), y.reshape(-1), reduction="sum"))
                t1 += int((lg.argmax(-1) == y).sum())
                top5 = lg.topk(5, dim=-1).indices
                t5 += int((top5 == y[..., None]).any(-1).sum())
                n += y.numel()
        m.train()
        return tot / n, t1 / n, t5 / n

    gen = batches(tr_ids, args.block, args.batch, steps * args.accum,
                  seed=args.seed + 1)
    m.train()
    t0 = time.time()
    for step in range(start, steps):
        for pg in opt.param_groups + opt2.param_groups:
            pg["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        opt2.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            xb = next(gen).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                lg = m(xb[:, :-1])
                loss = F.cross_entropy(lg.reshape(-1, V).float(), xb[:, 1:].reshape(-1))
            (loss / args.accum).backward()
        opt.step()
        opt2.step()

        if (step + 1) % args.eval_every == 0 or step + 1 == steps:
            vl, a1, a5 = evaluate()
            ntok = (step + 1) * eff * args.block
            rec = {"step": step + 1, "tokens": ntok, "val_loss": vl,
                   "ppl": math.exp(min(vl, 20)), "top1": a1, "top5": a5,
                   "secs": time.time() - t0, "params": n_par,
                   "readout": args.readout, "r": args.r, "d": args.d,
                   "weights": m.weights()}
            if args.out:
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            mark = ""
            if vl < best - 1e-4:
                best, bad = vl, 0
                mark = " *"
            else:
                bad += 1
                mark = " (未改善 {}/{})".format(bad, args.patience)
            print("  {:>6} {:>13,} val {:.4f} ppl {:.2f} top1 {:.2f}% top5 {:.2f}% "
                  "{:.1f}min{}".format(step + 1, ntok, vl, math.exp(min(vl, 20)),
                                       a1 * 100, a5 * 100, (time.time() - t0) / 60, mark),
                  flush=True)
            if args.ckpt:
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(),
                            "opt2": opt2.state_dict(), "step": step + 1,
                            "best": best, "bad": bad}, args.ckpt)
            if bad >= args.patience:
                print("早停：连续 {} 次未改善".format(bad), flush=True)
                break

    print("\n最佳 val_loss = {:.4f}  ppl = {:.2f}".format(best, math.exp(min(best, 20))),
          flush=True)
    print("有效行权重 w = {}".format([round(v, 4) for v in m.weights()]), flush=True)
    if args.readout == "res" and args.r > 1:
        print("gate t = {}".format(
            [round(float(v), 4) for v in m.gate.detach().flatten().tolist()]), flush=True)


if __name__ == "__main__":
    main()
