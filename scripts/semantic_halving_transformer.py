# -*- coding: utf-8 -*-
"""
语义逐层减半 Transformer（semantic halving transformer）小测试
================================================================
结构改动：每个 transformer block 的 MLP 输出维度是当前语义宽度的一半，
残差流随之逐层收窄：

    embedding (512)                token -> 512 维语义
      └─ block 1: attn@512 + MLP 512->2048->256   残差流 512 -> 256
           └─ block 2: attn@256 + MLP 256->1024->128   残差流 256 -> 128
                └─ 语义瓶颈: 128 维
                     └─ 语义解码器: LN -> Linear(128->512) -> GELU -> Linear(512->vocab)
                        （输出层与 embedding 绑定，把压缩后的语义映射回 token）

辅助探针（衡量每层压缩后"裸语义"还剩多少可解码信息，辅助损失联合训练）：
    probe_mid:  Linear(256 -> vocab)   接在 block1 之后的残差流上
    probe_bottleneck: Linear(128 -> vocab)  接在最终 128 维瓶颈上

数据: C:\\Users\\34318\\Desktop\\数据集\\poetry_train.csv（中文诗词，字符级建模）
运行: 本脚本只向 stdout 打印结构化结果行（STEP / EVAL / SAMPLE / RESULT），
      由外层 shell 重定向保存（CUDA 解释器无文件写权限）。
"""
import argparse
import csv
import json
import math
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

CSV_PATH = r"C:\Users\34318\Desktop\数据集\poetry_train.csv"


# ---------------------------------------------------------------- 模型定义

class HalvingBlock(nn.Module):
    """一个"语义减半" block：attention 在当前宽度 d_in 进行，
    MLP 输出 d_in/2，残差相加后语义流宽度减半。"""

    def __init__(self, d_in, n_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        assert d_in % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_in // n_heads
        self.ln1 = nn.LayerNorm(d_in)
        self.qkv = nn.Linear(d_in, 3 * d_in)
        self.proj = nn.Linear(d_in, d_in)
        self.ln2 = nn.LayerNorm(d_in)
        d_hidden = int(d_in * mlp_ratio)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_in // 2)  # ★ MLP 输出语义减半
        # 残差捷径同步下投影：attn 后的 d_in 维表示"承诺"到 d_in/2
        self.short = nn.Linear(d_in, d_in // 2, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        # --- self-attention（causal）---
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float("-inf"))
        att = att.softmax(dim=-1)
        h = (att @ v).transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(h))          # (B, T, d_in)  attn 残差
        # --- MLP 支路与下投影捷径相加，输出宽度减半 ---
        x = self.short(x) + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x  # (B, T, d_in/2)


class DoublingBlock(nn.Module):
    """镜像实验 block：attention 在当前宽度 d_in 进行，
    MLP 输出 2*d_in，残差捷径同步上投影，语义流宽度翻倍。"""

    def __init__(self, d_in, n_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        assert d_in % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_in // n_heads
        self.ln1 = nn.LayerNorm(d_in)
        self.qkv = nn.Linear(d_in, 3 * d_in)
        self.proj = nn.Linear(d_in, d_in)
        self.ln2 = nn.LayerNorm(d_in)
        d_hidden = int(d_in * mlp_ratio)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_in * 2)  # ★ MLP 输出语义翻倍
        # 残差捷径同步上投影：attn 后的 d_in 维表示"扩展"到 2*d_in
        self.short = nn.Linear(d_in, d_in * 2, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float("-inf")).softmax(dim=-1)
        h = (att @ v).transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(h))
        # --- MLP 支路与上投影捷径相加，输出宽度翻倍 ---
        x = self.short(x) + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x  # (B, T, 2*d_in)


class StandardBlock(nn.Module):
    """对照组标准 block：attention + MLP 均为等宽，残差流宽度不变。"""

    def __init__(self, d, n_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        d_hidden = int(d * mlp_ratio)
        self.fc1 = nn.Linear(d, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float("-inf")).softmax(dim=-1)
        h = (att @ v).transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(h))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x  # (B, T, d) 宽度不变


class SemanticHalvingTransformer(nn.Module):
    def __init__(self, vocab_size, dims=(512, 256), n_heads=8,
                 mlp_ratio=4.0, max_len=128, dropout=0.0, probe_weight=0.5,
                 block_type="halving", emb_rank=0):
        super().__init__()
        # dims = 各 block 的输入宽度；每过一个 block 宽度减半，
        # 默认 (512, 256) → 两个 block 后瓶颈为 128 维
        self.dims = list(dims)
        self.block_type = block_type
        if block_type == "halving":
            self.widths = self.dims + [self.dims[-1] // 2]
        elif block_type == "doubling":
            self.widths = self.dims + [self.dims[-1] * 2]
        else:
            self.widths = [self.dims[0]] * (len(self.dims) + 1)
        self.probe_weight = probe_weight
        d0 = self.dims[0]
        self.emb_rank = emb_rank
        if emb_rank:
            # 低秩分解 embedding（ALBERT 式）：U(V×r)·V(r×d0)，参数从 V×d0 降到 r(V+d0)
            self.emb_u = nn.Embedding(vocab_size, emb_rank)
            self.emb_v = nn.Linear(emb_rank, d0, bias=False)
        else:
            self.embed = nn.Embedding(vocab_size, d0)
        self.pos = nn.Embedding(max_len, d0)
        # dims 有 n 个元素 = n 个 block
        blk_cls = {"halving": HalvingBlock, "doubling": DoublingBlock,
                   "standard": StandardBlock}[block_type]
        self.blocks = nn.ModuleList(
            [blk_cls(d, n_heads=n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
             for d in self.dims]
        )
        self.ln_f = nn.LayerNorm(self.widths[-1])
        if block_type in ("halving", "doubling"):
            # 非等宽组：投影回 embedding 宽度再进绑定的词表头
            # 减半组 128->512 上采样；翻倍组 1024->128 下采样（镜像对称）
            self.up = nn.Linear(self.widths[-1], d0)
            self.act = nn.GELU()
            head_in = d0
        else:
            # 对照组：等宽输出直接进词表头
            self.up = nn.Identity()
            self.act = nn.Identity()
            head_in = self.widths[-1]
        if emb_rank:
            # 低秩输出头：x -> r -> vocab，emb_u 同时服务输入与输出（与 embedding 绑定）
            self.head_down = nn.Linear(head_in, emb_rank, bias=False)
        else:
            self.lm_head = nn.Linear(head_in, vocab_size, bias=False)
            self.lm_head.weight = self.embed.weight  # 权重绑定
        # --- 探针：量化每层"裸语义"的可解码性 ---
        self.probe_mid = nn.Linear(self.widths[1], vocab_size) if len(self.widths) > 2 else None
        self.probe_bot = nn.Linear(self.widths[-1], vocab_size)
        self.apply(self._init)
        if emb_rank:
            # 覆盖 _init 的默认初始化：emb_v 按 1/sqrt(r) 缩放，使嵌入输出尺度 ~0.02
            nn.init.normal_(self.emb_u.weight, std=0.02)
            nn.init.normal_(self.emb_v.weight, std=emb_rank ** -0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        if self.emb_rank:
            x = self.emb_v(self.emb_u(idx))
        else:
            x = self.embed(idx)
        x = x + self.pos(torch.arange(T, device=idx.device))[None, :, :]
        mids = []
        for blk in self.blocks:
            x = blk(x)
            mids.append(x)
        bot = self.ln_f(x)                      # 最终语义瓶颈 (B, T, 128)
        h = self.act(self.up(bot))
        if self.emb_rank:
            logits = F.linear(self.head_down(h), self.emb_u.weight)
        else:
            logits = self.lm_head(h)            # 映射回 token
        out = {"logits": logits, "bottleneck": bot}
        if self.probe_mid is not None:
            out["probe_mid"] = self.probe_mid(mids[0])
        if self.probe_bot is not None:
            out["probe_bot"] = self.probe_bot(bot)
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------- 数据

def load_poems(limit=None):
    poems = []
    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # 跳过表头 text1
        for row in reader:
            if not row:
                continue
            t = row[0].strip()
            if len(t) >= 8:
                poems.append(t)
    rng = random.Random(42)
    rng.shuffle(poems)
    if limit:
        poems = poems[:limit]
    return poems


def build_vocab(poems, min_freq=2, max_vocab=6000):
    freq = {}
    for p in poems:
        for ch in p:
            freq[ch] = freq.get(ch, 0) + 1
    vocab = {"<sep>": 0, "<unk>": 1}
    for ch, c in sorted(freq.items(), key=lambda kv: -kv[1]):
        if c < min_freq or len(vocab) >= max_vocab:
            continue
        vocab[ch] = len(vocab)
    return vocab


def encode_corpus(poems, vocab):
    sep = vocab["<sep>"]
    unk = vocab["<unk>"]
    ids = []
    for p in poems:
        ids.extend(vocab.get(ch, unk) for ch in p)
        ids.append(sep)
    return ids


# ---------------------------------------------------------------- 训练

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poems", type=int, default=60000)
    ap.add_argument("--val-poems", type=int, default=2000)
    ap.add_argument("--seq", type=int, default=48)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--dims", type=str, default="512,256")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--probe-weight", type=float, default=0.5)
    ap.add_argument("--baseline", action="store_true",
                    help="对照组：标准等宽 transformer")
    ap.add_argument("--doubling", action="store_true",
                    help="语义逐层翻倍组（与 --dims 128,256,512 配合 → 瓶颈端 1024 维）")
    ap.add_argument("--match-params", action="store_true",
                    help="对照组自动搜索宽度，使参数预算与减半组一致")
    ap.add_argument("--no-probes", action="store_true",
                    help="关闭探针（对照实验时两组都不开，保证公平）")
    ap.add_argument("--emb-rank", type=int, default=0,
                    help="低秩分解 embedding 的秩 r（0=完整 embedding + 权重绑定）")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-samples", type=int, default=4)
    args = ap.parse_args()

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
          f"vocab={V} tokens_train={len(train_ids)} load_s={time.time()-t0:.1f}", flush=True)

    dims = tuple(int(x) for x in args.dims.split(","))
    if args.baseline:
        block_type = "standard"
    elif args.doubling:
        block_type = "doubling"
    else:
        block_type = "halving"

    def make_model(d, btype):
        m = SemanticHalvingTransformer(
            vocab_size=V, dims=d, n_heads=args.heads, block_type=btype,
            probe_weight=args.probe_weight, max_len=args.seq + 8,
            emb_rank=args.emb_rank)
        if args.no_probes:
            m.probe_mid = None
            m.probe_bot = None  # 置 None 后这些参数不再计入 optimizer
        return m

    if args.baseline and args.match_params:
        # 目标：等宽模型的参数预算 = 减半模型（同 dims、无探针）的参数
        target = make_model(dims, "halving").n_params()
        best, best_d = None, None
        for cand in range(256, 769, 8):
            if cand % args.heads != 0:
                continue
            n = make_model((cand,) * len(dims), "standard").n_params()
            if best is None or abs(n - target) < best:
                best, best_d = abs(n - target), cand
        dims = (best_d,) * len(dims)
        print(f"MATCH target={target/1e6:.3f}M -> baseline width={best_d} "
              f"delta={best/1e6:.4f}M", flush=True)

    model = make_model(dims, block_type).to(device)
    n_params = model.n_params()
    print(f"PARAMS total={n_params/1e6:.2f}M dims={dims} blocks={len(dims)} "
          f"type={block_type} probes={not args.no_probes} "
          f"device={device} torch={torch.__version__}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=args.wd)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def sample_batch(ids, batch, seq):
        n = len(ids) - seq - 1
        starts = [random.randint(0, n - 1) for _ in range(batch)]
        x = torch.tensor([[ids[s + i] for i in range(seq)] for s in starts], dtype=torch.long)
        y = torch.tensor([[ids[s + 1 + i] for i in range(seq)] for s in starts], dtype=torch.long)
        return x.to(device), y.to(device)

    @torch.no_grad()
    def evaluate(n_windows=256):
        model.eval()
        tot = {"main": 0.0, "mid": 0.0, "bot": 0.0, "acc": 0.0, "n": 0}
        for _ in range(n_windows // args.batch):
            x, y = sample_batch(val_ids, args.batch, args.seq)
            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                out = model(x)
            for key, name in (("logits", "main"), ("probe_mid", "mid"), ("probe_bot", "bot")):
                if key in out:
                    tot[name] += F.cross_entropy(
                        out[key].float().reshape(-1, V), y.reshape(-1)).item()
            tot["acc"] += (out["logits"].argmax(-1) == y).float().mean().item()
            tot["n"] += 1
        model.train()
        return {k: v / max(tot["n"], 1) for k, v in tot.items() if k != "n"}

    model.train()
    history = []
    for step in range(args.steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = sample_batch(train_ids, args.batch, args.seq)
        with torch.autocast(device_type=device, dtype=torch.bfloat16,
                            enabled=(device == "cuda")):
            out = model(x)
            loss_main = F.cross_entropy(out["logits"].reshape(-1, V), y.reshape(-1))
            loss = loss_main
            if "probe_bot" in out:
                loss_aux = F.cross_entropy(out["probe_bot"].reshape(-1, V), y.reshape(-1))
                if "probe_mid" in out:
                    loss_aux = loss_aux + F.cross_entropy(
                        out["probe_mid"].reshape(-1, V), y.reshape(-1))
                loss = loss_main + args.probe_weight * loss_aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0 or step == 0:
            rec = {"step": step + 1, "loss": round(loss.item(), 4),
                   "lr": round(lr, 6),
                   "s": round(time.time() - t0, 1)}
            history.append(rec)
            print("STEP " + json.dumps(rec), flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = evaluate()
            print(f"EVAL {json.dumps({'step': step+1, **ev})}", flush=True)

    # ---------------- 生成样本：从 128 维瓶颈映射回 token 是否成立 ----------------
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
    result = {"params_M": round(n_params / 1e6, 2), "dims": dims,
              "vocab": V, "train_poems": len(train_poems),
              "final_val": {k: round(v, 4) for k, v in final.items()},
              "train_time_s": round(time.time() - t0, 1),
              "history": history[:: max(1, len(history) // 40)]}
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
