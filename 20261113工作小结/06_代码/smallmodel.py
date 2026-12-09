# -*- coding: utf-8 -*-
"""r×d 语义矩阵 + 多维注意力 + 残差读出 —— 与 MiniMind2-Small 对齐的 26M 版本。

【对齐部分】完全照搬 MiniMind2-Small 的超参，使 r=1 时参数与它几乎相同：
    d=512, 8 层, 8 个注意力头, GQA(2 个 KV 头), head_dim=64,
    SwiGLU intermediate=1408, vocab=6400, 词嵌入权重绑定,
    RoPE theta=1e6, RMSNorm eps=1e-5
    分词器 / 训练数据 / 验证集也完全同一份。

【我们的三处优化】
    ① r×d 语义矩阵：每个 token 的状态是 (r, d) 矩阵，r 行并行、权重全共享
    ② 多维注意力：每个头、每对 token (s,t) 得到一个 r×r 得分矩阵
       score[b,h,s,t,i,j] = <q[b,s,i,h], k[b,t,j,h]> / sqrt(hd)
       softmax 沿 **t（token 轴）**，对每个 (h,i,j) 独立 → (B,H,L,L,r,r)
       聚合 out[b,s,i,h] = Σ_t Σ_j att · v[b,t,j,h] → (B,L,r,d)，再 /√r
    ③ 残差读出：逐行算分 lg[b,l,i,:] = <s[b,l,i], E> → (B,L,r,V)
       mean: logits = (1/r) Σ_i lg_i
       res : logits = mean + Σ_{k=1..r-1} t_k (lg_{k+1} − lg_k)，t 初值 0

参数量：r=1 25,848,832（基线 25,829,888）；r=4 25,954,819（仅 +0.4%）
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")


# ------------------------------------------------------------------ RoPE
def rope_tables(T, hd, device, dtype, theta=1e6):
    half = hd // 2
    pos = torch.arange(T, device=device, dtype=torch.float32)
    inv = torch.exp(-math.log(theta)
                    * torch.arange(half, device=device, dtype=torch.float32) / half)
    ang = pos[:, None] * inv[None, :]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x, cos, sin, T):
    """x: (B,L,r,H,hd)。相位只由位置决定，行与头共享同一套角度。"""
    half = x.shape[-1] // 2
    c = cos[:T].view(1, T, 1, 1, half)
    s = sin[:T].view(1, T, 1, 1, half)
    xr = x.view(*x.shape[:-1], half, 2)
    x0, x1 = xr[..., 0], xr[..., 1]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c],
                       dim=-1).reshape(*x.shape[:-1], x.shape[-1])


# ------------------------------------------------------------------ 归一化
class RMS(nn.Module):
    """逐行 RMSNorm。gain_shape=(r,d) 逐行独立；=(d,) 行间共享。"""

    def __init__(self, gain_shape, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(*gain_shape))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


# ------------------------------------------------------------------ block
class Block(nn.Module):
    def __init__(self, d=512, r=4, n_heads=8, n_kv=2, hd=64, inter=1408,
                 j_mode="div_r", mlp_bias=False):
        super().__init__()
        assert n_heads * hd == d, "n_heads*hd 必须等于 d"
        self.d, self.r, self.hd = d, r, hd
        self.n_heads, self.n_kv = n_heads, n_kv
        self.j_mode = j_mode
        self.n1, self.n2 = RMS((r, d)), RMS((r, d))
        self.Wq = nn.Linear(d, n_heads * hd, bias=False)
        self.Wk = nn.Linear(d, n_kv * hd, bias=False)
        self.Wv = nn.Linear(d, n_kv * hd, bias=False)
        self.Wo = nn.Linear(n_heads * hd, d, bias=False)
        # 逐行可学习偏置（这是"每个位置都有可学参数"的落点）
        self.bq = nn.Parameter(torch.zeros(r, n_heads * hd))
        self.bk = nn.Parameter(torch.zeros(r, n_kv * hd))
        self.bv = nn.Parameter(torch.zeros(r, n_kv * hd))
        # token 内混行矩阵
        self.B = nn.Parameter(torch.zeros(r, r, d))
        # SwiGLU（与 MiniMind 一致），可选逐行独立偏置（与 r 配套）
        self.mlp_bias = mlp_bias
        if mlp_bias:
            self.gate_proj = nn.Linear(d, inter, bias=False)
            self.up_proj = nn.Linear(d, inter, bias=False)
            self.down_proj = nn.Linear(inter, d, bias=False)
            # 每个行一套独立偏置
            self.bg = nn.Parameter(torch.zeros(r, inter))
            self.bu = nn.Parameter(torch.zeros(r, inter))
            self.bd = nn.Parameter(torch.zeros(r, d))
        else:
            self.gate_proj = nn.Linear(d, inter, bias=False)
            self.up_proj = nn.Linear(d, inter, bias=False)
            self.down_proj = nn.Linear(inter, d, bias=False)
        # GQA：q 的第 h 头配对 kv 的第 h//(H/G) 头
        rep = torch.arange(n_heads) // (n_heads // n_kv)
        self.register_buffer("kv_idx", rep, persistent=False)
        # 初始化：投影输出置零 → block 起点是恒等；B≈单位（每行先等于自己）
        for m in (self.Wo, self.down_proj):
            nn.init.zeros_(m.weight)
        with torch.no_grad():
            self.B.zero_()
            for i in range(r):
                self.B[i, i, :] = 1.0 + 0.02 * torch.randn(d)

    def attn(self, x, causal=True):
        """多维注意力：每个头、每对行 (i,j) 各一张 L×L 注意力图。

        out[b,s,i,h] = Σ_j Σ_t softmax_t( <q[b,s,i,h], k[b,t,j,h]> / √hd ) · v[b,t,j,h]

        实现上用 SDPA：对每个查询行 i，把 k/v 的 r 个行当成批次维，
        一次算出 r 张图再对 j 求和 —— 即 r 次 SDPA，共 r² 张图，
        与「显式构造 (B,H,L,L,r,r) 再 softmax」数学等价，但快得多也省显存。
        注意 softmax 严格是沿 t（token 轴），对每个 (h,i,j) 独立。
        """
        B, L, r, d = x.shape
        H, G, hd = self.n_heads, self.n_kv, self.hd
        h = self.n1(x)
        q = (self.Wq(h) + self.bq).view(B, L, r, H, hd)
        k = (self.Wk(h) + self.bk).view(B, L, r, G, hd)
        v = (self.Wv(h) + self.bv).view(B, L, r, G, hd)
        cos, sin = rope_tables(L, hd, x.device, q.dtype)
        q = apply_rope(q, cos, sin, L)
        k = apply_rope(k, cos, sin, L)
        # GQA：q 的第 h 头用 kv 的第 h//(H/G) 头
        k = k.index_select(3, self.kv_idx)
        v = v.index_select(3, self.kv_idx)
        # (B,H,r,L,hd)，r 作为可广播的行维
        q_ = q.permute(0, 3, 2, 1, 4).contiguous()
        k_ = k.permute(0, 3, 2, 1, 4).contiguous()
        v_ = v.permute(0, 3, 2, 1, 4).contiguous()
        # SDPA 的 FlashAttention / mem-efficient 内核**严格要求 4 维** (batch, heads, L, E)；
        # 5 维或 3 维都会退回 math 后端（实测慢数倍）。这里把 (B,H) 压成批次维，
        # 让 r 充当 heads 维，正好满足 4 维要求。
        kf = k_.reshape(B * H, r, L, hd)
        vf = v_.reshape(B * H, r, L, hd)
        outs = []
        for i in range(r):
            qi = q_[:, :, i].reshape(B * H, 1, L, hd).expand(B * H, r, L, hd).contiguous()
            oi = F.scaled_dot_product_attention(
                qi, kf, vf, is_causal=causal, scale=hd ** -0.5)   # (B*H, r, L, hd)
            outs.append(oi.sum(dim=1).reshape(B, H, L, hd))       # 对 j 求和 -> (B,H,L,hd)
        out = torch.stack(outs, dim=2)           # (B,H,r,L,hd)
        out = out.permute(0, 3, 2, 1, 4).reshape(B, L, r, d)
        # 归一化：对 j 求和后总权重是 r（r 个通道各归一化为 1），
        # 因此除以 r 才让聚合结果成为对 (t,j) 的真正加权平均，
        # 使 ‖out‖ 与 r 无关（嵌套初始化实测：÷r 为 1.07/1.19，
        # ÷√r 为 1.51/2.38）。这样不同 r 的 run 有效步长一致，
        # "只有 r 不同"才成立。r=1 时除以 r 与不除完全相同。
        if r > 1 and self.j_mode == "div_r":
            out = out / r
        elif r > 1 and self.j_mode == "sqrt":
            out = out / math.sqrt(r)
        return out

    def mlp(self, x):
        h = self.n2(x)
        y = torch.einsum("btjd,ijd->btid", h, self.B)   # token 内混行
        if self.mlp_bias:
            # 逐行独立偏置：同一 token 的不同行走各自的 MLP 通道
            g = F.silu(self.gate_proj(y) + self.bg) * (self.up_proj(y) + self.bu)
            return self.down_proj(g) + self.bd
        g = F.silu(self.gate_proj(y)) * self.up_proj(y)
        return self.down_proj(g)

    def forward(self, x, causal=True):
        x = x + self.Wo(self.attn(x, causal))
        x = x + self.mlp(x)
        return x


# ------------------------------------------------------------------ 模型
def orth_rows(r, d):
    a = torch.randn(r, d)
    q, _ = torch.linalg.qr(a.t())
    return q.t()


class SmallLM(nn.Module):
    def __init__(self, vocab=6400, d=512, r=4, n_blocks=8, n_heads=8,
                 n_kv=2, hd=64, inter=1408, readout="res",
                 row_std=0.02, j_mode="div_r", tie=True, mlp_bias=False):
        super().__init__()
        self.vocab, self.d, self.r, self.readout = vocab, d, r, readout
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.row_emb = nn.Parameter(orth_rows(r, d) * (row_std * math.sqrt(d)))
        self.blocks = nn.ModuleList([
            Block(d, r, n_heads, n_kv, hd, inter, j_mode, mlp_bias)
            for _ in range(n_blocks)])
        self.nf = RMS((d,))                      # 读出前：行间共享增益
        if readout == "res" and r > 1:
            self.gate = nn.Parameter(torch.zeros(r - 1))
        self.tie = tie

    def forward(self, ids, return_logits_each=False):
        x = self.tok(ids)[:, :, None, :] + self.row_emb[None, None]
        for b in self.blocks:
            x = b(x)
        s = self.nf(x)                                   # (B,L,r,d)
        E = self.tok.weight
        lg = torch.einsum("blrd,vd->blrv", s, E)         # (B,L,r,V)
        if self.readout == "mean" or self.r == 1:
            out = lg.mean(2)
        else:
            base = lg.mean(2)
            diff = lg[:, :, 1:, :] - lg[:, :, :-1, :]
            out = base + torch.einsum("blrv,r->blv", diff, self.gate)
        return (out, lg) if return_logits_each else out

    def weights(self):
        r = self.r
        if self.readout == "mean" or r == 1:
            return [1.0 / r] * r
        t = self.gate.detach().flatten().tolist()
        tt = [0.0] + t + [0.0]
        return [1.0 / r + tt[i] - tt[i + 1] for i in range(r)]


# ------------------------------------------------------------------ 数据
def _open_ids(path):
    """支持两种格式：.npy（np.load mmap）与 .bin（np.memmap uint16）。"""
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_data(prefix="mm", block=128, val="own"):
    """prefix='mm'   -> mini 集（342M token）
       prefix='full' -> 全量集（2.28B token）
       val='own'  用自己的验证集；val='mm' 强制用 mm_val2.npy
       （已核实全量语料与 mini 验证集零重叠，故可用同一份验证集做直接对比）"""
    if prefix == "mm":
        tr_p = os.path.join(DATA, "mm_train2.npy")
        va_p = os.path.join(DATA, "mm_val2.npy")
    else:
        tr_p = os.path.join(DATA, "{}_train.bin".format(prefix))
        va_p = os.path.join(DATA, "mm_val2.npy") if val == "mm" else \
            os.path.join(DATA, "{}_val.bin".format(prefix))
    tr = _open_ids(tr_p)
    va = np.array(_open_ids(va_p))
    return tr, torch.as_tensor(va, dtype=torch.long), 6400


def batches(ids, block, batch, steps, seed=0):
    if isinstance(ids, torch.Tensor):
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            st = torch.randint(0, len(ids) - block - 1, (batch,), generator=g)
            yield torch.stack([ids[i:i + block + 1] for i in st])
    else:
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            st = rng.integers(0, len(ids) - block - 1, size=batch)
            yield torch.from_numpy(
                np.stack([np.asarray(ids[s:s + block + 1]) for s in st])).long()


# ------------------------------------------------------------------ 训练
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--hd", type=int, default=64)
    ap.add_argument("--inter", type=int, default=1408)
    ap.add_argument("--readout", default="res", choices=["mean", "res"])
    ap.add_argument("--mlp-bias", action="store_true", help="MLP 逐行独立偏置")
    ap.add_argument("--tokens", type=float, default=3.42e8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-nb", type=int, default=32)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data", default="mm", choices=["mm", "full"],
                    help="mm=mini 集(342M token)  full=全量集(2.28B token)")
    ap.add_argument("--val", default="own", choices=["own", "mm"],
                    help="own=用该数据自己的验证集  mm=强制用 mm_val2（与基线直接可比）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random_seed = args.seed
    np.random.seed(random_seed)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    tr_ids, va_ids, V = get_data(args.data, args.block, args.val)
    m = SmallLM(V, d=args.d, r=args.r, n_blocks=args.blocks,
                n_heads=args.heads, n_kv=args.kv_heads, hd=args.hd,
                inter=args.inter, readout=args.readout,
                mlp_bias=args.mlp_bias).to(dev)
    n_par = sum(p.numel() for p in m.parameters())
    steps = int(args.tokens / (args.batch * args.accum * args.block))
    print("device={} tag={} data={} 训练token={:,} params={:,} steps={} 等效token/步={}".format(
        dev, args.tag, args.data, len(tr_ids), n_par, steps, args.batch * args.accum * args.block),
        flush=True)
    print("r={} d={} blocks={} heads={} kv={} hd={} inter={} readout={}".format(
        args.r, args.d, args.blocks, args.heads, args.kv_heads, args.hd,
        args.inter, args.readout), flush=True)

    if args.smoke:
        xb = next(batches(tr_ids, args.block, 2, 1))
        xb = xb.to(dev)
        t0 = time.time()
        out = m(xb[:, :-1])
        loss = F.cross_entropy(out.reshape(-1, V), xb[:, 1:].reshape(-1))
        loss.backward()
        print("  smoke OK  loss={:.4f}  前向+反向 {:.2f}s  logits{}".format(
            float(loss), time.time() - t0, tuple(out.shape)), flush=True)
        return

    decay, nodecay = [], []
    for n, p in m.named_parameters():
        (decay if p.dim() >= 2 else nodecay).append(p)
    fw = {"fused": True} if dev == "cuda" else {}
    try:
        opt = torch.optim.AdamW(decay, lr=args.lr, betas=(0.9, 0.95),
                                weight_decay=args.wd, **fw)
        opt2 = torch.optim.AdamW(nodecay, lr=args.lr, betas=(0.9, 0.95),
                                 weight_decay=0.0, **fw)
    except TypeError:
        opt = torch.optim.AdamW(decay, lr=args.lr, betas=(0.9, 0.95),
                                weight_decay=args.wd)
        opt2 = torch.optim.AdamW(nodecay, lr=args.lr, betas=(0.9, 0.95),
                                 weight_decay=0.0)

    start, best, bad = 0, float("inf"), 0
    if args.resume and args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        opt2.load_state_dict(ck["opt2"])
        start, best, bad = ck.get("step", 0), ck.get("best", float("inf")), ck.get("bad", 0)
        print("[resume] step {} best={:.4f} bad={}".format(start, best, bad), flush=True)

    warm = max(50, int(steps * 0.02))
    t0 = time.time()
    gen = batches(tr_ids, args.block, args.batch, (steps - start) * args.accum, seed=args.seed)

    for step in range(start, steps):
        opt.zero_grad(set_to_none=True)
        opt2.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(args.accum):
            xb = next(gen).to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(dev == "cuda")):
                out = m(xb[:, :-1])
                loss = F.cross_entropy(out.reshape(-1, V).float(),
                                       xb[:, 1:].reshape(-1))
            (loss / args.accum).backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        q = (step - warm) / max(1, steps - warm)
        lr = args.lr * (step / warm) if step < warm else \
            args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, q))))
        for o in (opt, opt2):
            for g in o.param_groups:
                g["lr"] = lr
        opt.step()
        opt2.step()

        if (step + 1) % args.eval_every == 0 or step + 1 == steps:
            m.eval()
            vl, a1, a5, nb = 0.0, 0, 0, 0
            with torch.no_grad():
                for xb in batches(va_ids, args.block, args.batch, args.eval_nb, seed=999):
                    xb = xb.to(dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(dev == "cuda")):
                        o = m(xb[:, :-1])
                    y = xb[:, 1:]
                    vl += float(F.cross_entropy(o.reshape(-1, V).float(),
                                                y.reshape(-1), reduction="sum"))
                    top = o.topk(5, dim=-1).indices
                    a1 += int((top[..., 0] == y).sum())
                    a5 += int((top == y[..., None]).any(-1).sum())
                    nb += y.numel()
            m.train()
            vl /= nb
            ntok = (step + 1) * args.batch * args.accum * args.block
            rec = {"step": step + 1, "tokens": ntok, "val_loss": vl,
                   "ppl": math.exp(min(vl, 20)), "top1": a1 / nb, "top5": a5 / nb,
                   "secs": time.time() - t0, "params": n_par, "r": args.r,
                   "d": args.d, "readout": args.readout, "weights": m.weights()}
            print("  {:>6} {:>13,} val {:.4f} ppl {:.2f} top1 {:.2f}% top5 {:.2f}% "
                  "{:.1f}min{}".format(step + 1, ntok, vl, math.exp(min(vl, 20)),
                                       a1 / nb * 100, a5 / nb * 100,
                                       (time.time() - t0) / 60,
                                       " *" if vl < best - 1e-4 else
                                       " (未改善 {}/{})".format(bad + 1, args.patience)),
                  flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            if vl < best - 1e-4:
                best, bad = vl, 0
            else:
                bad += 1
            if args.ckpt:
                torch.save({"model": m.state_dict(), "opt": opt.state_dict(),
                            "opt2": opt2.state_dict(), "step": step + 1,
                            "best": best, "bad": bad}, args.ckpt)
            if bad >= args.patience:
                print("早停：连续 {} 次未改善".format(bad), flush=True)
                break

    print("\n最佳 val_loss = {:.4f}  ppl = {:.2f}".format(
        best, math.exp(min(best, 20))), flush=True)
    print("有效行权重 w = {}".format([round(v, 4) for v in m.weights()]), flush=True)
    if args.readout == "res" and args.r > 1:
        print("gate t = {}".format(
            [round(float(v), 4) for v in m.gate.detach().flatten().tolist()]), flush=True)


if __name__ == "__main__":
    main()
