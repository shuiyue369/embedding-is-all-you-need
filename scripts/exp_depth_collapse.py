# -*- coding: utf-8 -*-
"""深度坍缩实验：向量语义 vs 矩阵语义（r×d），固定 d 轴宽度，只变语义状态维度。

研究问题（用户原始动机）：
  过深的层数会让语义"融合成一坨"→ 特征坍缩。
  增大语义维度能否让语义在深层传递时保持可分？
  但语义维度的朴素做法是 d² 增长；用 r×d 矩阵状态可以在 d 轴不变的前提下增加语义维度。

因此本实验的对照不是"等总参数"，而是：
  · **固定 d 轴宽度**（std d=128；matrix 16×64 的 d=64，是一个受控差异，见报告）
  · **扫描深度**（2/4/8/16 block）看坍缩如何随深度演化
  · 指标不是分类准确率，而是**信息保留 / 几何坍缩**：
      - per-layer 探针：从第 L 层表示线性还原输入 token 的准确率（信息到达率）
      - 相邻层探针的衰减（每层损耗）
      - token 云 participation ratio（有效维数）
      - 层间余弦相似度矩阵（相邻层是否几乎恒等 → 深层不做功）
      - 每层梯度范数（深层是否还在学）
  · 任务用字符级语言建模（诗词，388k 行 / 43MB）——比 2k 分类更能暴露坍缩

用法:
  python exp_depth_collapse.py --seed 0 --steps 4000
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
sys.path.insert(0, HERE)
from cls_understanding import BiStandardBlock, BiMatrixBlock, make_norm  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
POETRY = r"C:\Users\34318\Desktop\数据集\poetry_train.csv"


def _sinusoidal(max_len, feat):
    """正弦位置编码（零参数）。这样改变语义形状 r×d 不再改变参数量。"""
    pe = torch.zeros(max_len, feat)
    pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, feat, 2, dtype=torch.float) *
                    (-math.log(10000.0) / feat))
    pe[:, 0::2] = torch.sin(pos * div)
    if feat > 1:
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
    return pe


# ---------------------------------------------------------------- 因果掩码适配
# 项目的 block 只接受 (B,T) 的 padding mask（masked_fill 在 key 轴上广播），
# 这种形状**无法表达因果性**（每个 query 行需要不同的掩码）。
# 这里为 LM 任务补上 (B,T,T) 因果 mask 支持，其余计算逻辑与原 block 完全一致。
def _std_forward_causal(self, x, cm):
    B, T, d = x.shape
    h = self.ln1(x)
    qkv = self.qkv(h).view(B, T, 3, self.H, self.hd)
    q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
    att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
    if hasattr(self, "tau"):
        att = att * torch.exp(self.tau)[None, :, None, None]
    att = att.masked_fill(cm[:, None], float("-inf"))
    att = att.softmax(dim=-1)
    h = (att @ v).transpose(1, 2).reshape(B, T, d)
    x = x + self.drop(self.proj(h))
    x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
    return x


def _mat_forward_causal(self, x, cm):
    B, T, m, n = x.shape
    h = self._norm(self.ln1, x)
    q, k, v = self.q(h), self.k(h), self.v(h)

    def split(t):
        return t.reshape(B, T, m, self.H, self.nh).transpose(2, 3)

    qh, kh, vh = split(q), split(k), split(v)
    if getattr(self, "row_attn", False):
        # 逐行注意力：共 r*H 个头，第 (i,h) 头 = X[:,:,i, h*nh:(h+1)*nh]，形状 (T,nh)。
        # 约定 head 索引 k = i*H + h（行慢变、段快变，与 pack 的 reshape 顺序一致）。
        # 每头独立 softmax/加权，输出**不求和**；放缩 1/sqrt(nh)，根号里没有 r。
        def pack(t):
            return t.reshape(B, T, m * self.H, self.nh) \
                .permute(0, 2, 1, 3).contiguous()

        qr, kr, vr = pack(q), pack(k), pack(v)
        if cm.dim() == 2:      # (B,T) padding mask
            am = cm[:, None, None, :].expand(B, self.H * m, T, T)
        else:                  # (B,T,T) 因果 mask
            am = cm[:, None].expand(B, self.H * m, T, T)
        if hasattr(self, "tau"):
            vr = vr * torch.exp(self.tau).repeat_interleave(m)[None, :, None, None]
        # 字母：b=batch, k=head, i=query, j=key, f=特征(nh)
        sc = torch.einsum("bkif,bkjf->bkij", qr / math.sqrt(self.nh), kr)
        att = torch.softmax(sc.masked_fill(am, float("-inf")), dim=-1)
        ctx_r = torch.einsum("bkij,bkjf->bkif", att, vr)
        ctx = ctx_r.permute(0, 2, 1, 3).reshape(B, T, m, self.H, self.nh)
        ctx = ctx.reshape(B, T, m, n)
    else:
        scores = torch.einsum("bthml,bshml->bhts", qh, kh) / math.sqrt(m * self.nh)
        if hasattr(self, "tau"):
            scores = scores * torch.exp(self.tau)[None, :, None, None]
        scores = scores.masked_fill(cm[:, None], float("-inf"))
        scores = scores.softmax(dim=-1)
        ctx = torch.einsum("bhts,bshml->bthml", scores, vh)
        ctx = ctx.transpose(2, 3).reshape(B, T, m, n)
    if self.linear == "single":
        x = x + self.drop(self.o(ctx))
    else:
        x = x + self.drop(torch.einsum("mk,btkl,ln->btmn",
                                       self.o_l, ctx, self.o_r))
    h = self._norm(self.ln2, x)
    if getattr(self, "mlp_mode", "col") == "fixed":
        # 逐行共享 1x1 conv（参数量与行数 r 无关）
        # (B,T,m,n) -> (B,n,T,m) 让 conv 在 n 通道上工作，再转回来
        hp = h.permute(0, 3, 1, 2)
        hp = self.fc2(F.gelu(self.fc1(hp)))
        x = x + self.drop(hp.permute(0, 2, 3, 1))
    else:
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
    return x


BiStandardBlock.forward = _std_forward_causal
BiMatrixBlock.forward = _mat_forward_causal


# ---------------------------------------------------------------- 语言模型
class LMModel(nn.Module):
    """字符级自回归 LM。kind='std' 用 128 维向量残差流；
    kind='matrix' 用 m×n 矩阵语义状态（每 token 一个矩阵）。

    嵌入采用**低秩分解**（与项目 cls_understanding.py 一致）：
      tok: Embedding(V, emb_rank) -> emb_v: Linear(emb_rank, feat, bias=False)
    这样 emb_rank 是独立可调的"信息瓶颈"，把 head/embedding 的成本
    与语义形状 (r,d) 解耦——否则 head 的 V×(r·d) 会随形状爆炸，
    根本没法在固定参数预算下比较不同形状。
    """

    def __init__(self, vocab, kind, n_blocks, d=128, shape=(16, 64),
                 n_heads=4, mlp_ratio=2.0, dropout=0.1, max_len=256,
                 emb_rank=None, tied_head=True, head_rank=None, norm="slot",
                 mlp_mode="col", mlp_hidden=256, pos_mode="learned"):
        super().__init__()
        self.kind = kind
        self.vocab = vocab
        self.n_blocks = n_blocks
        self.max_len = max_len
        self.norm = norm
        self.pos_mode = pos_mode
        if kind == "std":
            self.d = d
            feat = d
        else:
            m, n = shape
            self.m, self.n = m, n
            feat = m * n
        self.feat = feat
        self.emb_rank = emb_rank if emb_rank else feat
        self.tok = nn.Embedding(vocab, self.emb_rank)
        self.emb_v = nn.Linear(self.emb_rank, feat, bias=False)
        # 位置编码：learned = 可学习表(max_len×feat，随 r 线性变贵)
        #           sin    = 正弦，**零参数**，于是改 r 不再动参数量
        if pos_mode == "learned":
            self.pos = nn.Embedding(max_len, feat)
        else:
            self.register_buffer("pos_sin", _sinusoidal(max_len, feat),
                                 persistent=False)
            self.pos = None
        if kind == "std":
            self.blocks = nn.ModuleList([
                BiStandardBlock(d, n_heads=n_heads, mlp_ratio=mlp_ratio,
                                dropout=dropout) for _ in range(n_blocks)])
            self.ln_f = nn.LayerNorm(d)
        else:
            m, n = shape
            self.blocks = nn.ModuleList([
                BiMatrixBlock(m, n, n_heads=n_heads if n % n_heads == 0 else 4,
                              mlp_maps=1, qk_maps=1, norm=norm,
                              mlp="bilinear", dropout=dropout,
                              linear="single", mlp_ratio=mlp_ratio,
                              mlp_mode=mlp_mode, mlp_hidden=mlp_hidden)
                for _ in range(n_blocks)])
            self.ln_f = make_norm(norm, m, n)
        # 输出头：tied_head=True 时用低秩瓶颈 + 与输入 embedding 权重绑定，
        # 这样 head 不再随语义维度 r·d 线性爆炸（成本 V*head_rank）。
        self.tied_head = tied_head
        if tied_head:
            hr = head_rank if head_rank else min(feat, self.emb_rank)
            self.head_rank = hr
            self.head_down = nn.Linear(feat, hr, bias=False)
        else:
            self.head = nn.Linear(feat, vocab, bias=False)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.emb_v.weight, std=self.emb_rank ** -0.5)
        nn.init.normal_(self.pos.weight, std=0.02)

    def _logits(self, x):
        if self.tied_head:
            return self.head_down(x) @ self.tok.weight.t()
        return self.head(x)

    def forward(self, ids, return_layers=False):
        B, T = ids.shape
        x = self.emb_v(self.tok(ids))
        if self.pos_mode == "learned":
            x = x + self.pos(torch.arange(T, device=ids.device))[None]
        else:
            x = x + self.pos_sin[:T].to(x.dtype)[None]
        # 因果 mask：block 内部做 masked_fill(cm[:,None], -inf)，
        # 需要 (B,T,T)，其中 cm[b,i,j]=True 表示 query i 屏蔽 key j（j>i）。
        cm = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                   device=ids.device), 1)[None].expand(B, T, T)
        layers = []
        if self.kind == "std":
            for blk in self.blocks:
                x = blk(x, cm)
                if return_layers:
                    layers.append(x)
            x = self.ln_f(x)
        else:
            xm = x.reshape(B, T, self.m, self.n)
            for blk in self.blocks:
                xm = blk(xm, cm)
                if return_layers:
                    layers.append(xm)
            x = self.ln_f(xm).reshape(B, T, self.m * self.n)
        out = self._logits(x)
        return (out, layers) if return_layers else out


# ---------------------------------------------------------------- 数据
def load_poems(max_lines, min_len=8, max_len=200):
    poems = []
    with open(POETRY, encoding="utf-8") as f:
        next(f, None)                      # 跳过表头 text1
        for line in f:
            s = line.strip()
            if min_len <= len(s) <= max_len:
                poems.append(s)
                if len(poems) >= max_lines:
                    break
    return poems


def build_char_vocab(poems, max_vocab=6000):
    freq = {}
    for p in poems:
        for ch in p:
            freq[ch] = freq.get(ch, 0) + 1
    itos = ["<pad>", "<unk>"] + [c for c, _ in
                                 sorted(freq.items(), key=lambda kv: -kv[1])
                                 ][:max_vocab - 2]
    return {c: i for i, c in enumerate(itos)}, itos


def make_batches(poems, stoi, block, batch, rng, steps):
    """随机截取长度为 block 的连续片段做自回归。"""
    arrs = []
    unk = stoi["<unk>"]
    for p in poems:
        arrs.append(torch.tensor([stoi.get(c, unk) for c in p], dtype=torch.long))
    n = len(arrs)
    for _ in range(steps):
        ids = torch.zeros(batch, block + 1, dtype=torch.long)
        for b in range(batch):
            i = rng.randrange(n)
            a = arrs[i]
            if len(a) < block + 1:
                reps = (block + 1) // len(a) + 1
                a = a.repeat(reps)
            s = rng.randrange(max(1, len(a) - block - 1))
            ids[b] = a[s:s + block + 1]
        yield ids[:, :-1], ids[:, 1:]


# ---------------------------------------------------------------- 指标
@torch.no_grad()
def layermetrics(model, X, Y, probe_tok=8000):
    """返回逐层指标：token 还原探针、cloud PR、与上一层的余弦相似度。
    探针固定在 CPU 上做（矩阵是 d×d 规模，GPU 上反而抢显存且不稳）。"""
    model.eval()
    out, layers = model(X, return_layers=True)
    loss = F.cross_entropy(out.reshape(-1, model.vocab), Y.reshape(-1)).item()
    res = {"val_loss": loss, "perplexity": math.exp(min(loss, 20)), "layers": []}
    xf = X.reshape(-1).cpu()
    prev = None
    for L, h in enumerate(layers):
        # 展平成 (N*T, feat)：std 是 (B,T,d)，matrix 是 (B,T,m,n)
        feat = h.shape[-1] if h.dim() == 3 else h.shape[-2] * h.shape[-1]
        r = h.reshape(-1, feat)
        # 采样 probe_tok 个位置，避免 CPU 上解过大的线性系统
        n = r.shape[0]
        if n > probe_tok:
            idx = torch.randperm(n)[:probe_tok]
            r = r[idx]
            lab = xf[idx]
        else:
            lab = xf
        r = r.float().cpu()
        half = r.shape[0] // 2
        Xf, Yf = r[:half], lab[:half]
        Xe, Ye = r[half:], lab[half:]
        nc = model.vocab
        Y1 = F.one_hot(Yf, nc).float()
        A = Xf.T @ Xf
        A = A + 0.01 * torch.diagonal(A).mean() * torch.eye(A.shape[0])
        W = torch.linalg.solve(A, Xf.T @ Y1)
        probe = ((Xe @ W).argmax(1) == Ye).float().mean().item()
        # ---- 有效维数 PR
        rc = r - r.mean(0, keepdim=True)
        sv = torch.linalg.svdvals(rc)
        pr = (sv.sum() ** 2 / (sv ** 2).sum()).item()
        # ---- 与上一层的余弦相似度（衡量深层是否几乎恒等）
        cos = None
        if prev is not None:
            cos = F.cosine_similarity(prev.reshape(-1)[None],
                                      r.reshape(-1)[None]).item()
        res["layers"].append({"layer": L + 1, "probe_acc": probe,
                              "cloud_pr": pr, "cos_prev": cos})
        prev = r
    model.train()
    return res


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="2,4,8,16")
    ap.add_argument("--kinds", default="std,matrix")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0,
                    help="0 = 按 token:参数 = --token-ratio 自动算")
    ap.add_argument("--token-ratio", type=float, default=20.0,
                    help="训练 token 数 / 参数量（Chinchilla 常用 20:1）")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--poems", type=int, default=300000)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--shape", default="16x64")
    ap.add_argument("--mlp-ratio", type=float, default=2.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",")]
    kinds = args.kinds.split(",")
    shape = tuple(int(v) for v in args.shape.lower().split("x"))

    poems = load_poems(args.poems)
    stoi, itos = build_char_vocab(poems)
    V = len(itos)
    rng = random.Random(args.seed)
    print(f"device={DEV} poems={len(poems)} vocab={V} steps={args.steps} "
          f"block={args.block} batch={args.batch}", flush=True)

    # 固定验证集：取最后 200 首
    val_poems = poems[-200:]
    tr_poems = poems[:-200]
    uniq_tok = sum(len(p) for p in tr_poems)

    results = []
    for kind in kinds:
        for nb in depths:
            t0 = time.time()
            torch.manual_seed(args.seed)
            random.seed(args.seed)
            model = LMModel(V, kind, nb, d=args.d, shape=shape,
                            mlp_ratio=args.mlp_ratio).to(DEV)
            npar = count_params(model)
            # ---- token 预算：按 token:参数 = --token-ratio 定步数 ----
            need_tok = npar * args.token_ratio
            steps = args.steps or int(round(
                need_tok / (args.batch * args.block)))
            # 不设人为下限，避免把 token:参数 压到 20:1 以下
            steps = max(50, min(steps, args.max_steps))
            tok_seen = steps * args.batch * args.block
            epochs = tok_seen / max(1, uniq_tok)
            print(f"\n=== {kind} nb={nb} 参{npar/1e6:.3f}M | "
                  f"目标 token {need_tok/1e6:.1f}M -> steps={steps} "
                  f"实到 {tok_seen/1e6:.1f}M (比 {tok_seen/npar:.1f}:1) | "
                  f"唯一 token {uniq_tok/1e6:.1f}M -> {epochs:.1f} epoch",
                  flush=True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                    betas=(0.9, 0.95), weight_decay=0.01)
            total = steps
            warm = max(20, int(total * 0.06))

            def lr_at(s):
                if s < warm:
                    return args.lr * (s + 1) / warm
                p = (s - warm) / max(1, total - warm)
                return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

            gr = random.Random(args.seed + 1)
            gen = make_batches(tr_poems, stoi, args.block, args.batch, gr, total)
            model.train()
            run = 0.0
            grad_by_layer = [0.0] * nb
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
                # 逐 block 梯度范数（衡量深层是否还在学）
                if step >= total - 50:
                    for i, blk in enumerate(model.blocks):
                        s = sum((p.grad ** 2).sum().item()
                                for p in blk.parameters() if p.grad is not None)
                        grad_by_layer[i] += math.sqrt(s)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                run += loss.item()
                if (step + 1) % max(1, total // 4) == 0:
                    print(f"  [{kind} nb={nb}] step {step+1}/{total} "
                          f"loss {run/(step+1):.4f} {time.time()-t0:.0f}s",
                          flush=True)

            # ---- 评估 ----
            vg = random.Random(999)
            vx, vy = next(make_batches(val_poems, stoi, args.block, 16, vg, 1))
            m = layermetrics(model, vx.to(DEV), vy.to(DEV))
            m.update(kind=kind, n_blocks=nb, params=npar, seed=args.seed,
                     train_loss=round(run / total, 4),
                     secs=round(time.time() - t0, 1), d=args.d,
                     shape=list(shape), steps=steps,
                     tokens_seen=tok_seen,
                     token_param_ratio=round(tok_seen / npar, 1),
                     unique_tokens=uniq_tok,
                     epochs_over_data=round(epochs, 2),
                     grad_norm_by_layer=[round(g / 50, 5)
                                         for g in grad_by_layer])
            results.append(m)
            print(f"RESULT {json.dumps(m, ensure_ascii=False)}", flush=True)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=1)
            if DEV == "cuda":
                torch.cuda.empty_cache()

    print("\n" + "=" * 100)
    print("深度坍缩汇总：每层 token 还原探针准确率（越高=信息到达越完整）")
    print(f"{'kind':<7}{'nb':>3}{'参数':>9}{'tok:par':>9}{'epoch':>7}"
          f"{'val_ppl':>9}  逐层探针%")
    print("=" * 100)
    for kind in kinds:
        for nb in depths:
            r = [x for x in results if x["kind"] == kind and x["n_blocks"] == nb]
            if not r:
                continue
            r = r[0]
            pa = [f"{l['probe_acc']*100:5.1f}" for l in r["layers"]]
            print(f"{kind:<7}{nb:>3}{r['params']/1e6:>8.3f}M"
                  f"{r['token_param_ratio']:>8.1f}:1"
                  f"{r['epochs_over_data']:>7.1f}{r['perplexity']:>9.2f}  "
                  f"{' '.join(pa)}")
            pr = [f"{l['cloud_pr']:6.1f}" for l in r["layers"]]
            print(f"{'':<7}{'':>3}{'PR':>9}{'':>9}{'':>7}{'':>9}  {' '.join(pr)}")


if __name__ == "__main__":
    main()
