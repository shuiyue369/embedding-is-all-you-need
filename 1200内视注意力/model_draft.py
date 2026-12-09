# -*- coding: utf-8 -*-
"""内视注意力（Introspective Attention）· 模型定义

标准 GPT-2 small 主干，只改注意力打分：

    I_{t,j} = q_t·k_j/√64 + b_{t-j} + g_θ(F_{t,j})

F = [F1 (16×64=1024) , F2 (17) , head_emb (8) , layer0_flag (1)]

约束：
  · 除打分外的一切都与 GPT-2 相同（Q/K/V 投影、输出投影、Value 聚合、
    causal mask、softmax、FFN、残差、LN、embedding、位置嵌入、输出层、损失）
  · g_θ 最后一层零初始化 → 起点严格等于标准点积注意力
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gelu_new(x):
    """GPT-2 的 GELU-tanh 近似。"""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


# ---------------------------------------------------------------- 特征

def f1_features(q, k):
    """一阶状态关系，16 组逐维特征。

    q, k: (..., hd)
    返回 16 个 (..., hd) 的块，顺序与规格一致。
    """
    eps = 1e-6
    qn = q / (q.norm(dim=-1, keepdim=True) + eps)
    kn = k / (k.norm(dim=-1, keepdim=True) + eps)
    return [
        q,                          # 1
        k,                          # 2
        q + k,                      # 3
        q - k,                      # 4
        (q - k).abs(),              # 5
        (q - k) ** 2,               # 6
        q * k,                      # 7
        q ** 2,                     # 8
        k ** 2,                     # 9
        torch.maximum(q, k),        # 10
        torch.minimum(q, k),        # 11
        qn,                         # 12
        kn,                         # 13
        qn * kn,                    # 14
        (qn - kn).abs(),            # 15
        (qn - kn) ** 2,             # 16
    ]


F2_DIM = 17


# ---------------------------------------------------------------- 打分器

class IntroScorer(nn.Module):
    """每层一个、所有头共享的两层 MLP：1050 → 32 → 1。

    head_emb 与 layer0_flag 不materialize 到 [.., 9]，而是折进 hidden 的偏置：
        W1 @ [F1; F2; emb; flag] = W1_F1 @ F1 + W1_F2 @ F2 + W1_emb@emb + W1_flag*flag
    后两项是逐头/逐层的常数向量，数学上完全等价，省一次拼张量。
    """

    def __init__(self, hd=64, n_head=12, hidden=32, emb=8):
        super().__init__()
        self.hd, self.n_head, self.hidden, self.emb_dim = hd, n_head, hidden, emb
        self.w1_1 = nn.Linear(16 * hd, hidden)     # F1
        self.w1_2 = nn.Linear(F2_DIM, hidden)      # F2
        self.w1_emb = nn.Linear(emb, hidden)       # head embedding
        self.w1_flag = nn.Linear(1, hidden)        # layer0 flag
        self.head_emb = nn.Parameter(torch.randn(n_head, emb) * 0.02)
        self.w2 = nn.Linear(hidden, 1)             # 最后一层，零初始化
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def per_head_bias(self, layer0):
        """把 head_emb 与 layer0 flag 折成 (n_head, hidden) 的常数偏置。"""
        b = self.w1_emb(self.head_emb)                       # (n_head, hidden)
        flag = torch.ones(self.n_head, 1, device=b.device) * float(layer0)
        return b + self.w1_flag(flag)                        # (n_head, hidden)

    def forward_chunk(self, q_blk, k_blk, f2, bias_head):
        """q_blk: (BH,Bq,hd)  k_blk: (BH,1,Bk,hd)   f2: (BH,Bq,Bk,17)  bias_head: (BH,hidden)

        返回 (BH,Bq,Bk) 的修正项。
        """
        Bq = q_blk.shape[1]
        Bk = k_blk.shape[2]
        h = bias_head[:, None, None, :].expand(-1, Bq, Bk, -1).contiguous()
        # F1：逐块累加，不物化 (BH,Bq,Bk,1024)
        for name, blk in enumerate(f1_features(q_blk[:, :, None, :], k_blk.expand(-1, Bq, -1, -1))):
            w = getattr(self, f"_w_{name}", None)
            h = h + blk @ self._w1_block(name)
        h = h + f2 @ self.w1_2.weight.t() + self.w1_2.bias
        h = F.gelu(h)
        return self.w2(h).squeeze(-1)

    # 16 个特征块各自的 (hd, hidden) 权重视图
    def _w1_block(self, i):
        return self.w1_1.weight[:, i * self.hd:(i + 1) * self.hd].t()   # (hd,hidden)


# ---------------------------------------------------------------- 注意力

class IntroAttention(nn.Module):
    """标准 GPT-2 注意力 + 内视打分。"""

    def __init__(self, d=768, n_head=12, ctx=1024, chunk=256):
        super().__init__()
        self.d, self.n_head, self.hd, self.ctx = d, n_head, d // n_head, ctx
        self.chunk = chunk
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)
        # 相对距离偏置：每头一张 1024 长的表，零初始化
        self.rel_bias = nn.Parameter(torch.zeros(n_head, ctx))
        self.scorer = IntroScorer(hd=self.hd, n_head=n_head)

    def score(self, q, k, v, f2_ctx):
        """返回 (B,H,T,T) 的完整打分（不含 mask）。"""
        B, H, T, hd = q.shape
        dot = (q @ k.transpose(-2, -1)) * (hd ** -0.5)          # (B,H,T,T)
        # 相对距离偏置
        idx = torch.arange(T, device=q.device)
        dist = (idx[:, None] - idx[None, :]).clamp_min(0)        # t-j, j<=t 时 >=0
        bias = self.rel_bias[:, dist]                            # (H,T,T)
        S = dot + bias[None]

        # 内视修正：按 query/key 分块
        BH = B * H
        qf = q.reshape(BH, T, hd)
        kf = k.reshape(BH, 1, T, hd)
        vf = v.reshape(BH, T, hd)
        bias_head = self.scorer.per_head_bias(f2_ctx["layer0"])
        bias_head = bias_head.repeat(B, 1)                       # (BH,hidden)
        C = self.chunk
        add = torch.zeros(B, H, T, T, device=q.device, dtype=q.dtype)
        for t0 in range(0, T, C):
            t1 = min(T, t0 + C)
            for j0 in range(0, t1, C):                           # 只算 j <= t
                j1 = min(T, j0 + C)
                if j0 > t1 - 1:
                    continue
                f2 = f2_ctx["slice"](t0, t1, j0, j1)             # (BH,Bq,Bk,17)
                add[:, :, t0:t1, j0:j1] = self.scorer.forward_chunk(
                    qf[:, t0:t1], kf[:, :, j0:j1], f2, bias_head
                ).view(B, H, t1 - t0, j1 - j0)
        return S + add

    def forward(self, x, mask, f2_ctx):
        B, T, _ = x.shape
        H, hd = self.n_head, self.hd
        qkv = self.c_attn(x).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                         # (B,H,T,hd)
        S = self.score(q, k, v, f2_ctx)                          # (B,H,T,T)
        S = S.float().masked_fill(mask, float("-inf"))
        A = F.softmax(S, dim=-1).to(x.dtype)
        O = A @ v                                                # (B,H,T,hd)
        O = O.transpose(1, 2).reshape(B, T, self.d)
        return self.c_proj(O), A


class Block(nn.Module):
    def __init__(self, d=768, n_head=12, ctx=1024):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d, eps=1e-5)
        self.attn = IntroAttention(d, n_head, ctx)
        self.ln_2 = nn.LayerNorm(d, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d)
        )


class GPT2Intro(nn.Module):
    def __init__(self, vocab=50257, n_pos=1024, d=768, n_layer=12, n_head=12, chunk=256):
        super().__init__()
        self.vocab, self.n_pos, self.d, self.n_layer, self.n_head = vocab, n_pos, d, n_layer, n_head
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(n_pos, d)
        self.blocks = nn.ModuleList([Block(d, n_head, n_pos) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def n_params(self, trainable_only=False):
        ps = self.parameters()
        return sum(p.numel() for p in ps if (p.requires_grad or not trainable_only))
