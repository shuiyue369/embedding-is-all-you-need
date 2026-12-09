# -*- coding: utf-8 -*-
"""
文本理解对比实验：标准 transformer vs 矩阵语义 transformer（同参数预算）
=====================================================================================
任务（均为字符级、双向注意力、mean pooling + 线性分类头）：
  --task senti : ChnSentiCorp 情感二分类（data/ChnSentiCorp_htl_all.csv）
  --task lcqmc : LCQMC 语义相似度二分类（data/LCQMC_dev.csv，句子对 + [SEP]）
  --task ocnli : OCNLI 自然语言推理三分类（data/OCNLI_dev.jsonl，句子对 + [SEP]）

两组模型（参数自动对齐到 ±0.3%，均为 2 个 block + 低秩嵌入；std 固定秩 64，
matrix 的秩按词表自动搜索 24–96，使总参数与 std 完全对齐——block 内语义
维度才是实验变量：std 128 维 vs matrix 32×32=1024 维）：
  --model std    : 等宽 128 维向量版（4 头标准 MHA，密集 Linear）
  --model matrix : 32×32 矩阵语义版（双线性 Q/K/V + 按列切 4 头的
                   Frobenius 注意力，每头在 32×8 子矩阵上独立匹配，
                   沿列拼回；MLP 为双线性映射组）

与续写实验的核心区别：双向注意力（看全文，无因果 mask）、padding mask、
mean pooling 取句向量——这才是"理解"任务的标准用法。
输出到 stdout（CUDA 解释器无写权限），由外层 shell 重定向保存。
"""
import argparse
import csv
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ---------------------------------------------------------------- 数据加载

def load_senti():
    rows = []
    with open(os.path.join(DATA_DIR, "ChnSentiCorp_htl_all.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            review = row["review"].strip()
            if review:
                rows.append((review, int(row["label"])))
    random.Random(42).shuffle(rows)
    n = len(rows)
    return rows[: int(n * 0.8)], rows[int(n * 0.8): int(n * 0.9)], rows[int(n * 0.9):]


def load_lcqmc():
    rows = []
    with open(os.path.join(DATA_DIR, "LCQMC_dev.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(((row["sentence1"].strip(), row["sentence2"].strip()), int(row["label"])))
    random.Random(42).shuffle(rows)
    n = len(rows)
    return rows[: int(n * 0.7)], rows[int(n * 0.7): int(n * 0.85)], rows[int(n * 0.85):]


def load_ocnli():
    label_map = {"entailment": 0, "neutral": 1, "contradiction": 2}
    rows = []
    with open(os.path.join(DATA_DIR, "OCNLI_dev.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["label"] not in label_map:
                continue
            rows.append(((d["sentence1"].strip(), d["sentence2"].strip()),
                         label_map[d["label"]]))
    random.Random(42).shuffle(rows)
    n = len(rows)
    return rows[: int(n * 0.6)], rows[int(n * 0.6): int(n * 0.8)], rows[int(n * 0.8):]


TASKS = {"senti": (load_senti, 2, False),
         "lcqmc": (load_lcqmc, 2, True),
         "ocnli": (load_ocnli, 3, True)}


def build_vocab(texts, min_freq=2, max_vocab=4500):
    freq = {}
    for t in texts:
        for ch in t:
            freq[ch] = freq.get(ch, 0) + 1
    vocab = {"<pad>": 0, "<sep>": 1, "<unk>": 2}
    for ch, c in sorted(freq.items(), key=lambda kv: -kv[1]):
        if c < min_freq or len(vocab) >= max_vocab:
            continue
        vocab[ch] = len(vocab)
    return vocab


# ---------------------------------------------------------------- 标准 block（双向）

class BiStandardBlock(nn.Module):
    def __init__(self, d, n_heads, mlp_ratio=4.0, dropout=0.0,
                 learn_temp=False):
        super().__init__()
        assert d % n_heads == 0
        self.H = n_heads
        self.hd = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, int(d * mlp_ratio))
        self.fc2 = nn.Linear(int(d * mlp_ratio), d)
        self.drop = nn.Dropout(dropout)
        if learn_temp:  # 可学习每头温度：τ=0 时退化为标准 1/sqrt(d) 放缩
            self.tau = nn.Parameter(torch.zeros(n_heads))

    def forward(self, x, pad_mask):  # x: (B,T,d)  pad_mask: (B,T) True=padding
        B, T, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.H, self.hd)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        if hasattr(self, "tau"):
            att = att * torch.exp(self.tau)[None, :, None, None]
        att = att.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        att = att.softmax(dim=-1)
        h = (att @ v).transpose(1, 2).reshape(B, T, d)
        x = x + self.drop(self.proj(h))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


# ---------------------------------------------------------------- 矩阵 block（双向）

class BiBilinear(nn.Module):
    """k 组并行双线性映射: out = Σ_h W_l[h]·X·W_r[h]，左右一对矩阵。
    注：maps=1 时即一对 W_l·X·W_r——逼近全连接的 Kronecker 分解。"""

    def __init__(self, m, n, n_maps):
        super().__init__()
        self.W_l = nn.Parameter(torch.randn(n_maps, m, m) * (m ** -0.5) / math.sqrt(n_maps))
        self.W_r = nn.Parameter(torch.randn(n_maps, n, n) * (n ** -0.5) / math.sqrt(n_maps))

    def forward(self, x):  # (B,T,m,n)
        return torch.einsum("hmk,btkn,hnl->btml", self.W_l, x, self.W_r)


class RightLinear(nn.Module):
    """单矩阵线性层（忠实标准 transformer 的类比）：X' = X·W。
    语义矩阵每行是 n 维向量，同一个 W 作用在所有行上——
    对应标准层"一个 d×d 权重矩阵"；扩维即扩列宽（n→n'）。"""

    def __init__(self, n, n_out=None):
        super().__init__()
        n_out = n if n_out is None else n_out
        self.W = nn.Parameter(torch.randn(n, n_out) * (n ** -0.5))

    def forward(self, x):  # (B,T,m,n) -> (B,T,m,n_out)
        return x @ self.W


class SlotRMSNorm(nn.Module):
    """按槽（按列）RMSNorm：每列沿行轴独立归一化，保留列间尺度差——
    整体 LayerNorm 会把矩阵当一个大向量，磨平槽位差异化（吸收自外部评审）。"""

    def __init__(self, m, n, eps=1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):  # (B,T,m,n) 沿 m（行）轴归一，每列独立
        ms = x.pow(2).mean(dim=-2, keepdim=True)
        return x * torch.rsqrt(ms + self.eps) * self.gain


class RowRMSNorm(nn.Module):
    """按行 RMSNorm：每行沿列轴独立归一化。
    动机：右乘 X·W_r 以【行】为运算单位（每行独立做向量乘矩阵），
    按行归一化保留行内 32 维的相对结构，只擦除行间响度——
    与列归一化互补：列归一化擦列间响度但打乱行内刻度。"""

    def __init__(self, m, n, eps=1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(m))
        self.eps = eps

    def forward(self, x):  # (B,T,m,n) 沿 n（列）轴归一，每行独立
        ms = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(ms + self.eps) * self.gain.view(1, 1, -1, 1)


class BlockRMSNorm(nn.Module):
    """块 RMSNorm：32×32 切成 4×4 个 8×8 块，每块内 64 个元素一起归一。
    每组覆盖【行×列】的二维结构——正是 W_l·X·W_r 双边运算的自然单位；
    块内联合结构保留，块间响度差异保留。16 组，每组 1 个增益。"""

    def __init__(self, m, n, bs=8, eps=1e-6):
        super().__init__()
        assert m % bs == 0 and n % bs == 0
        self.bs = bs
        self.gm, self.gn = m // bs, n // bs
        self.gain = nn.Parameter(torch.ones(self.gm, self.gn))
        self.eps = eps

    def forward(self, x):  # (B,T,m,n)
        B, T, m, n = x.shape
        g = x.reshape(B, T, self.gm, self.bs, self.gn, self.bs)
        ms = g.pow(2).mean(dim=(-1, -3), keepdim=True)  # 块内 64 元素
        g = g * torch.rsqrt(ms + self.eps) * \
            self.gain.view(1, 1, self.gm, 1, self.gn, 1)
        return g.reshape(B, T, m, n)


def make_norm(kind, m, n):
    if kind == "slot":
        return SlotRMSNorm(m, n)
    if kind == "row":
        return RowRMSNorm(m, n)
    if kind == "block":
        return BlockRMSNorm(m, n)
    return nn.LayerNorm(m * n)  # flat


class OuterMLP(nn.Module):
    """门控秩一外积层（GLU 的矩阵类比）：X' = Σ_m g_m·u_m v_mᵀ，
    g_m = σ(⟨X,P_m⟩_F)。每个外积项秩一，求和后主动制造新方向——
    是对"线性层不增秩"的正面回应；门控值来自 Frobenius 线性读出。"""

    def __init__(self, m, n, n_terms, gated=True):
        super().__init__()
        self.P = nn.Parameter(torch.randn(n_terms, m, n) * ((m * n) ** -0.5))
        self.u = nn.Parameter(torch.randn(n_terms, m) * (m ** -0.5))
        self.v = nn.Parameter(torch.randn(n_terms, n) * (n ** -0.5))
        self.b = nn.Parameter(torch.zeros(n_terms))
        self.gated = gated

    def forward(self, x):  # (B,T,m,n)
        g = torch.einsum("btmn,kmn->btk", x, self.P) + self.b
        if self.gated:
            g = g.sigmoid()
        return torch.einsum("btk,km,kn->btmn", g, self.u, self.v)


class BiMatrixBlock(nn.Module):
    """真·多头矩阵注意力：Q/K/V 生成后按【列】切成 H 头，每头在 m×(n/H)
    子矩阵上独立计算 Frobenius 注意力（每头独立的注意力分布），
    最后沿列拼接回 m×n。H 头之间零额外参数——切分本身制造多样性。"""

    def __init__(self, m, n, n_heads, mlp_maps, qk_maps=12, norm="slot",
                 mlp="bilinear", dropout=0.0, learn_temp=False,
                 linear="single", mlp_ratio=4.0, mlp_mode="col",
                 mlp_hidden=256, attn_scale_exp=0.5, row_attn=False):
        super().__init__()
        assert n % n_heads == 0
        self.H = n_heads
        self.m, self.n = m, n
        self.nh = n // n_heads
        self.norm = norm
        self.linear = linear
        self.mlp_mode = mlp_mode
        # 注意力放缩指数：标准做法是 1/sqrt(元素数)，即 1/sqrt(m*nh)，
        # 对应把每头子矩阵当独立同分布向量做内积。但本架构的行由
        # **共享投影**生成、行间高度相关，实测 raw_score_std ∝ m^0.85
        # 而非 m^0.5（见 scripts/_audit_attn_calib.py），所以需要
        # 用更大的指数把方差缩回 N(0,1)。
        self.attn_scale_exp = attn_scale_exp
        # row_attn=True：注意力**不把 r 行收缩成标量**。
        #   原式 einsum("bthml,bshml->bhts") 把行维 l 和列维 m 一起求和消掉，
        #   得到一个标量分数 -> r 行被迫共用一个注意力分布，且放缩必须
        #   除以 sqrt(r*nh)（r 出现在根号里，等价于又压缩了一次特征）。
        #   改为只在列维 m 上收缩、**保留行维 l**：
        #       einsum("bthml,bshml->bhtsl") -> (B,H,T,S,r)
        #   于是每行有自己的注意力分布，放缩只需 1/sqrt(nh)，根号里没有 r。
        self.row_attn = row_attn
        self.ln1 = make_norm(norm, m, n)
        self.ln2 = make_norm(norm, m, n)
        if linear == "single":
            # 每个线性变换 = 一个矩阵（X·W）
            self.q = RightLinear(n, n)
            self.k = RightLinear(n, n)
            self.v = RightLinear(n, n)
            self.o = RightLinear(n, n)
            if mlp_mode == "fixed":
                # MLP 用**逐行共享的 1x1 卷积**：同一组 (h,d) 权重作用于每一行。
                # 参数量 = h*d + d*h，只跟 d 有关，**与行数 r 完全无关**。
                # （列变换天然作用在 d 轴上；行间信息交换由 attention 负责。）
                self.fc1 = nn.Conv2d(n, mlp_hidden, 1)
                self.fc2 = nn.Conv2d(mlp_hidden, n, 1)
            else:
                # col：沿列扩宽 n→ratio·n→n（原设计），参数量 ~ 2·ratio·n²
                hid = int(n * mlp_ratio)
                self.fc1 = RightLinear(n, hid)
                self.fc2 = RightLinear(hid, n)
        else:
            self.q = BiBilinear(m, n, qk_maps)
            self.k = BiBilinear(m, n, qk_maps)
            self.v = BiBilinear(m, n, qk_maps)
            self.o_l = nn.Parameter(torch.randn(m, m) * (m ** -0.5))
            self.o_r = nn.Parameter(torch.randn(n, n) * (n ** -0.5))
            if mlp == "outer":
                self.fc1 = OuterMLP(m, n, mlp_maps, gated=True)
                self.fc2 = OuterMLP(m, n, mlp_maps, gated=False)
            else:
                self.fc1 = BiBilinear(m, n, mlp_maps)
                self.fc2 = BiBilinear(m, n, mlp_maps)
        self.drop = nn.Dropout(dropout)
        if learn_temp:  # 可学习每头温度：τ=0 时退化为 1/sqrt(m·nh) 放缩
            self.tau = nn.Parameter(torch.zeros(n_heads))

    def _norm(self, norm_mod, x):
        if self.norm in ("slot", "row", "block"):
            return norm_mod(x)  # 直接在 (B,T,m,n) 上归一
        B, T, m, n = x.shape
        return norm_mod(x.reshape(B, T, m * n)).reshape(B, T, m, n)

    def forward(self, x, pad_mask):  # x: (B,T,m,n)
        B, T, m, n = x.shape
        h = self._norm(self.ln1, x)
        q, k, v = self.q(h), self.k(h), self.v(h)  # 各 (B,T,m,n)
        if self.row_attn:
            # ---- 逐行注意力：把 r 行也拆进"头"维，每行独立的多头注意力 ----
            # 切法（r=行数, H=头数, nh=d/H）：
            #   X:(B,T,r,d)  → d 拆成 H 段 → (B,T,r,H,nh)
            #                → 把 (r,H) 两维合并成"头"维 → (B, r*H, T, nh)
            #   于是共 r*H 个头，第 (i,h) 头就是 X[:, :, i, h*nh:(h+1)*nh]，
            #   形状 (T, nh) —— 与标准 MHA 里的一个头完全一样。
            #   每个头独立 softmax、独立加权，**输出不求和**，
            #   而是按 (行, 列段) 归位，先沿列段拼回该行的 d 维，
            #   再沿行拼回 (B,T,r,d)。
            # 放缩：sdpa 自带 1/sqrt(nh)，**根号里没有 r**。
            #   （原做法把头定义成 (r,nh) 的二维块，整块求和成标量，
            #     于是 r 行共用一条分布、放缩被迫带 r。）
            # 切法：X:(B,T,r,d) -> d 拆成 H 段 -> (B,T,r,H,nh)
            #       -> (B,H,r,T,nh) -> 合并 (H,r) -> (B, r*H, T, nh)
            #   共 r*H 个头，第 (i,h) 头 = X[:,:,i, h*nh:(h+1)*nh]，形状 (T,nh)，
            #   与标准 MHA 的一个头同形。head 索引 k = i + r*h（行最快变化）。
            #   每头独立 softmax/加权，输出**不求和**；反解时按
            #   (B,H,r,T,nh)->(B,T,r,H,nh)->(B,T,r,d) 还原，
            #   即先沿列段拼回该行 d 维、再沿行拼回三维语义矩阵。
            # 放缩：sdpa 自带 1/sqrt(nh)，**根号里没有 r**。
            def pack(t):
                # (B,T,r,H,nh) -> (B,T,r*H,nh) -> (B, r*H, T, nh)
                # head 索引 k = i*H + h（行 i 慢变、段 h 快变）
                return t.reshape(B, T, m * self.H, self.nh) \
                    .permute(0, 2, 1, 3).contiguous()

            qr = pack(q)
            kr = pack(k)
            vr = pack(v)
            am = pad_mask[:, None, None, :].expand(B, self.H * m, T, T)
            if hasattr(self, "tau"):
                # head k = i*H + h，每段的 tau 沿行重复 m 次
                vr = vr * torch.exp(self.tau).repeat_interleave(m)[None, :, None, None]
            # 字母：b=batch, k=head, i=query, j=key, f=特征(nh)
            sc = torch.einsum("bkif,bkjf->bkij", qr / math.sqrt(self.nh), kr)
            att = torch.softmax(sc.masked_fill(am, float("-inf")), dim=-1)
            ctx_r = torch.einsum("bkij,bkjf->bkif", att, vr)   # (B,r*H,T,nh)
            # 反解：k = i*H + h -> (B,T,r*H,nh) -> (B,T,r,H,nh) -> (B,T,r,d)
            ctx = ctx_r.permute(0, 2, 1, 3).reshape(B, T, m, self.H, self.nh)
            ctx = ctx.reshape(B, T, m, n)
        else:
            def split(t):  # (B,T,m,n) -> (B,T,H,m,nh)，按列切头
                return t.reshape(B, T, m, self.H, self.nh).transpose(2, 3)

            qh, kh, vh = split(q), split(k), split(v)  # (B,T,H,m,nh)
            # 每头独立注意力：Frobenius 内积（行+列一起收缩成标量）
            scores = torch.einsum("bthml,bshml->bhts", qh, kh) / math.sqrt(m * self.nh)
            if hasattr(self, "tau"):
                scores = scores * torch.exp(self.tau)[None, :, None, None]
            scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
            scores = scores.softmax(dim=-1)  # (B,H,T,S) 每头一个注意力分布
            ctx = torch.einsum("bhts,bshml->bthml", scores, vh)  # (B,T,H,m,nh)
            ctx = ctx.transpose(2, 3).reshape(B, T, m, n)  # 沿列拼回 m×n
        if self.linear == "single":
            x = x + self.drop(self.o(ctx))
        else:
            x = x + self.drop(torch.einsum("mk,btkl,ln->btmn", self.o_l, ctx, self.o_r))
        h = self._norm(self.ln2, x)
        if self.mlp_mode == "fixed":
            # (B,T,m,n) -> (B,n,T,m) 让 1x1 conv 在 n 通道上工作，再转回来
            hp = h.permute(0, 3, 1, 2)                  # (B,n,T,m)
            hp = self.fc2(F.gelu(self.fc1(hp)))         # (B,n,T,m)
            x = x + self.drop(hp.permute(0, 2, 3, 1))   # (B,T,m,n)
        else:
            x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
        return x


# ---------------------------------------------------------------- 分类模型

class CLSModel(nn.Module):
    def __init__(self, vocab_size, n_classes, model_type,
                 emb_rank=64, dropout=0.1, max_len=160,
                 heads=8, norm="slot", mlp="bilinear", n_blocks=2,
                 shape=(32, 32), maps=1, linear="single",
                 learn_temp=False):
        super().__init__()
        self.model_type = model_type
        self.norm = norm
        if model_type == "std":
            d = 128
            self.emb_u = nn.Embedding(vocab_size, emb_rank)
            self.emb_v = nn.Linear(emb_rank, d, bias=False)
            self.blocks = nn.ModuleList(
                [BiStandardBlock(d, n_heads=4, dropout=dropout,
                                 learn_temp=learn_temp)
                 for _ in range(n_blocks)])
            self.ln_f = nn.LayerNorm(d)
            feat = d
        else:
            m, n = shape
            self.m, self.n = m, n
            d = m * n
            self.emb_u = nn.Embedding(vocab_size, emb_rank)
            self.emb_v = nn.Linear(emb_rank, d, bias=False)
            self.blocks = nn.ModuleList(
                [BiMatrixBlock(m, n, n_heads=heads, mlp_maps=maps,
                               qk_maps=maps,
                               norm=norm, mlp=mlp, dropout=dropout,
                               linear=linear, learn_temp=learn_temp)
                 for _ in range(n_blocks)])
            self.ln_f = make_norm(norm, m, n) if norm != "flat" else nn.LayerNorm(d)
            feat = d
        self.pos = nn.Embedding(max_len, feat)
        self.head = nn.Linear(feat, n_classes)
        nn.init.normal_(self.emb_u.weight, std=0.02)
        nn.init.normal_(self.emb_v.weight, std=emb_rank ** -0.5)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, ids, pad_mask):
        B, T = ids.shape
        x = self.emb_v(self.emb_u(ids)) + self.pos(torch.arange(T, device=ids.device))[None]
        if self.model_type == "std":
            for blk in self.blocks:
                x = blk(x, pad_mask)
            x = self.ln_f(x)
        else:
            m, n = self.m, self.n
            xm = x.reshape(B, T, m, n)
            for blk in self.blocks:
                xm = blk(xm, pad_mask)
            if self.norm in ("slot", "row", "block"):
                x = self.ln_f(xm).reshape(B, T, m * n)
            else:
                x = self.ln_f(xm.reshape(B, T, m * n))
        mask = (~pad_mask).float()[:, :, None]
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


# ---------------------------------------------------------------- 训练

def encode(texts, vocab, max_len):
    sep, unk, pad = vocab["<sep>"], vocab["<unk>"], vocab["<pad>"]
    ids_list, masks = [], []
    for t in texts:
        if isinstance(t, tuple):
            seq = [vocab.get(ch, unk) for ch in t[0]][: max_len // 2]
            seq += [sep]
            seq += [vocab.get(ch, unk) for ch in t[1]][: max_len // 2]
        else:
            seq = [vocab.get(ch, unk) for ch in t][:max_len]
        if not seq:
            seq = [unk]
        ids_list.append(seq)
        masks.append([False] * len(seq))
    B = len(ids_list)
    ids = torch.full((B, max_len), pad, dtype=torch.long)
    pad_mask = torch.ones((B, max_len), dtype=torch.bool)
    for i, (seq, m) in enumerate(zip(ids_list, masks)):
        ids[i, : len(seq)] = torch.tensor(seq)
        pad_mask[i, : len(seq)] = False
    return ids, pad_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--model", choices=["std", "matrix"], required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--emb-rank", type=int, default=0,
                    help="低秩嵌入秩；std 默认 64；matrix 默认 0=自动匹配 std 总参数")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="",
                    help="断点路径；存在则续跑，每个 epoch 结束保存（可中断分片跑）")
    ap.add_argument("--train-limit", type=int, default=0,
                    help="只取训练集前 N 条（划分后顺序固定），用于快速迭代；0=用全部")
    ap.add_argument("--heads", type=int, default=8,
                    help="矩阵版注意力头数（按列切，须整除 32）")
    ap.add_argument("--norm", choices=["slot", "row", "block", "flat"], default="slot",
                    help="矩阵版归一化：slot=按列(槽)，row=按行，block=8×8 块，flat=整体")
    ap.add_argument("--blocks", type=int, default=2,
                    help="transformer block 数量（默认 2；std 与 matrix 同时生效）")
    ap.add_argument("--mlp", choices=["bilinear", "outer"], default="bilinear",
                    help="矩阵版 MLP：bilinear=双线性映射组，outer=门控秩一外积")
    ap.add_argument("--shape", default="32x32",
                    help="矩阵版语义形状 行x列（默认 32x32；拉伸列宽 d 对齐参数时，"
                         "总行x列须在 896–1152 之间，即 1024±12.5%%）")
    ap.add_argument("--maps", type=int, default=1,
                    help="矩阵版每层双线性映射组数（默认 1=一对 W_l·X·W_r；"
                         "k>1 为用 k 个 Kronecker 积之和逼近全连接；"
                         "仅 --linear bilinear 生效）")
    ap.add_argument("--linear", choices=["single", "bilinear"], default="single",
                    help="矩阵版线性变换：single=单矩阵 X·W（忠实类比，默认）；"
                         "bilinear=左右一对 W_l·X·W_r（历史版本，作对照）")
    ap.add_argument("--temp", action="store_true",
                    help="可学习每头温度 τ（初始 0=标准放缩；softmax 前每头乘 exp(τ_h)）")
    args = ap.parse_args()
    shape = tuple(int(v) for v in args.shape.lower().split("x"))
    assert len(shape) == 2 and 896 <= shape[0] * shape[1] <= 1152, \
        f"shape {shape} 总元素数 {shape[0]*shape[1]} 须在 896–1152（1024±12.5%）内"

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loader, n_classes, is_pair = TASKS[args.task]
    train_rows, val_rows, test_rows = loader()
    if args.train_limit and len(train_rows) > args.train_limit:
        train_rows = train_rows[: args.train_limit]  # 顺序由 Random(42) 固定，两模型取同子集
    texts = []
    for t, _ in train_rows:
        texts.extend(t if isinstance(t, tuple) else [t])
    vocab = build_vocab(texts)
    V = len(vocab)
    t0 = time.time()
    print(f"DATA task={args.task} train={len(train_rows)} val={len(val_rows)} "
          f"test={len(test_rows)} vocab={V} classes={n_classes} pair={is_pair}", flush=True)

    def count_params(model_type, r):
        m = CLSModel(V, n_classes, model_type, emb_rank=r,
                     dropout=args.dropout, max_len=args.max_len + 8,
                     heads=args.heads, norm=args.norm, mlp=args.mlp,
                     n_blocks=args.blocks, shape=shape, maps=args.maps,
                     linear=args.linear, learn_temp=args.temp)
        return sum(p.numel() for p in m.parameters())

    emb_rank = args.emb_rank if args.emb_rank > 0 else 64
    if args.model == "matrix" and args.emb_rank == 0:
        target = count_params("std", 64)
        emb_rank = min(range(24, 97),
                       key=lambda r: abs(count_params("matrix", r) - target))
        print(f"PARAMS auto_emb_rank={emb_rank} target_std={target/1e6:.4f}M", flush=True)

    arch = {"model": args.model, "heads": args.heads, "norm": args.norm,
            "mlp": args.mlp, "emb_rank": emb_rank, "dropout": args.dropout,
            "max_len": args.max_len + 8, "blocks": args.blocks,
            "shape": list(shape), "maps": args.maps, "linear": args.linear,
            "temp": args.temp}
    model = CLSModel(V, n_classes, args.model, emb_rank=emb_rank,
                     dropout=args.dropout, max_len=args.max_len + 8,
                     heads=args.heads, norm=args.norm, mlp=args.mlp,
                     n_blocks=args.blocks, shape=shape, maps=args.maps,
                     linear=args.linear, learn_temp=args.temp).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PARAMS total={n_params/1e6:.3f}M model={args.model} task={args.task} "
          f"emb_rank={emb_rank} heads={args.heads} norm={args.norm} mlp={args.mlp} "
          f"blocks={args.blocks} shape={args.shape} maps={args.maps} "
          f"linear={args.linear} temp={args.temp} device={device} "
          f"torch={torch.__version__}", flush=True)

    Xtr, Mtr = encode([t for t, _ in train_rows], vocab, args.max_len)
    Ytr = torch.tensor([y for _, y in train_rows], dtype=torch.long)
    Xva, Mva = encode([t for t, _ in val_rows], vocab, args.max_len)
    Yva = torch.tensor([y for _, y in val_rows], dtype=torch.long)
    Xte, Mte = encode([t for t, _ in test_rows], vocab, args.max_len)
    Yte = torch.tensor([y for _, y in test_rows], dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=args.wd)
    steps_per_epoch = max(1, len(train_rows) // args.batch)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(10, int(total_steps * args.warmup_ratio))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def batch_iter(X, M, Y, shuffle=True):
        idx = list(range(len(X)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), args.batch):
            j = idx[i: i + args.batch]
            yield X[j].to(device), M[j].to(device), Y[j].to(device)

    @torch.no_grad()
    def evaluate(X, M, Y):
        model.eval()
        correct, total, tot_loss = 0, 0, 0.0
        for x, m, y in batch_iter(X, M, Y, shuffle=False):
            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                logits = model(x, m)
                loss = F.cross_entropy(logits.float(), y)
            tot_loss += loss.item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            total += len(y)
        model.train()
        return tot_loss / total, correct / total

    model.train()
    step = 0
    best_val, best_epoch = 0.0, 0
    best_state = None
    start_epoch = 0
    if args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        best_val = ck["best_val"]
        best_epoch = ck["best_epoch"]
        start_epoch = ck["epoch"] + 1
        if ck.get("best_state") is not None:  # 最优权重随断点保存/恢复
            best_state = {k: v.to(device) for k, v in ck["best_state"].items()}
        random.setstate(ck["rng_py"])
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if device == "cuda" and "rng_cuda" in ck and ck["rng_cuda"] is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        print(f"CKPT resume from epoch {start_epoch} step {step} "
              f"best_val={best_val:.4f}", flush=True)
    for ep in range(start_epoch, args.epochs):
        run_loss, run_n = 0.0, 0
        for x, m, y in batch_iter(Xtr, Mtr, Ytr):
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast(device_type=device, dtype=torch.bfloat16,
                                enabled=(device == "cuda")):
                logits = model(x, m)
                loss = F.cross_entropy(logits.reshape(-1, n_classes), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += loss.item() * len(y)
            run_n += len(y)
            step += 1
        vl, va = evaluate(Xva, Mva, Yva)
        if va >= best_val:
            best_val, best_epoch = va, ep + 1
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        info = {'epoch': ep + 1, 'train_loss': round(run_loss / run_n, 4),
                'val_loss': round(vl, 4), 'val_acc': round(va, 4),
                'lr': round(lr, 6), 's': round(time.time() - t0, 1)}
        print(f"EVAL {json.dumps(info)}", flush=True)
        if args.ckpt:
            ck = {"model": model.state_dict(), "opt": opt.state_dict(),
                  "step": step, "best_val": best_val, "best_epoch": best_epoch,
                  "epoch": ep, "arch": arch, "vocab": vocab,
                  "best_state": best_state,
                  "rng_py": random.getstate(),
                  "rng_cpu": torch.get_rng_state().clone(),
                  "rng_cuda": (torch.cuda.get_rng_state().cpu().clone()
                               if device == "cuda" else None)}
            tmp = args.ckpt + ".tmp"
            torch.save(ck, tmp)
            os.replace(tmp, args.ckpt)

    if best_state is not None:
        model.load_state_dict(best_state)
    tl, ta = evaluate(Xte, Mte, Yte)
    info = {'task': args.task, 'model': args.model,
            'params_M': round(n_params / 1e6, 3), 'vocab': V,
            'test_acc': round(ta, 4), 'test_loss': round(tl, 4),
            'best_val_acc': round(best_val, 4), 'best_epoch': best_epoch,
            'train_time_s': round(time.time() - t0, 1)}
    print(f"RESULT {json.dumps(info)}", flush=True)


if __name__ == "__main__":
    main()
