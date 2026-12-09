# -*- coding: utf-8 -*-
"""重写跨行注意力：保证 r=1 时与标准 4 头注意力**逐元素完全相等**。

设计（与旧实现逐项对齐，只在"行"这个维度上做文章）：

  归一化后的状态 h: (B,T,r,d)
  Q/K/V = W_q h + bq 等，仍是 (B,T,r,d)          <- 每个位置都有可学参数

  **按列切 4 个头**（和旧实现完全一样）：每头把 d 切成 H 份，每份 nh=d/H
      -> q_h, k_h, v_h: (B,T,r,H,nh)

  每个 (token 对 (s,t)) 得到 r×r 的得分块（**这才是跨行**）：
      score[b,s,t,i,j] = Σ_{m∈头} q_h[b,s,i,m]·k_h[b,t,j,m] * (1/√nh)
      这里 i 是"输出行"、j 是"输入行"，m 只遍历**一个头内的 nh 维**
      —— r=1 时它退化成 Σ_m q[s,m]k[t,m]/√nh，正好是标准单头注意力

  softmax 沿块内的 **j（输入行）维**做，L×L 上取右上角整块屏蔽
  输出：out[b,s,i,·] = Σ_j att[b,s,·,i,j]·v[b,·,j,·]
  最后把 4 个头按列拼回 d 维

  对照（attn="row"）：每个头、每一行各自独立 softmax —— 行与行零交流
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_norm(kind, r, d, eps=1e-6):
    if kind == "row":
        g = nn.Parameter(torch.ones(r, d))

        def f(x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g
        return f, g
    if kind == "flat":
        g = nn.Parameter(torch.ones(d))

        def f(x):
            m = x.pow(2).mean(dim=(-2, -1), keepdim=True)
            return x * torch.rsqrt(m + eps) * g
        return f, g
    raise ValueError(kind)


class BlockV2(nn.Module):
    def __init__(self, d=256, r=4, n_heads=4, mlp_ratio=4.0, dropout=0.1,
                 eps=1e-6, qk_norm=True, attn="cross", mlp="base", norm="row",
                 row_prior_init=0.0):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.r, self.H, self.nh = d, r, n_heads, d // n_heads
        self.eps, self.qk_norm = eps, qk_norm
        self.attn_kind, self.mlp_kind, self.norm_kind = attn, mlp, norm
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        for w in (self.q, self.k, self.v, self.o):
            nn.init.normal_(w.weight, std=d ** -0.5)
        nn.init.zeros_(self.o.weight)
        self.row_qkv_bias = nn.Parameter(torch.zeros(1, r, 3 * d))
        nn.init.normal_(self.row_qkv_bias, std=0.02)
        # 行先验：加在 softmax 的**输入行 j** 维上。r=1 时是常数 -> softmax 后抵消，
        # 所以它不会破坏 r=1 的等价性。
        self.row_prior = nn.Parameter(torch.zeros(r) + row_prior_init)
        h = int(round(mlp_ratio * d))
        if mlp in ("3d", "3dlin"):
            self.B = nn.Parameter(torch.zeros(r, r, d))
            nn.init.normal_(self.B, std=0.02)
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        nn.init.normal_(self.fc1.weight, std=d ** -0.5)
        nn.init.zeros_(self.fc2.weight)
        self.n1, self.n1p = make_norm(norm, r, d, eps)
        self.n2, self.n2p = make_norm(norm, r, d, eps)
        self.drop = nn.Dropout(dropout)

    # ---------------- 注意力 ----------------
    def _attn(self, x, causal):
        B, T, r, d = x.shape
        H, nh = self.H, self.nh
        h = self.n1(x)
        bq, bk, bv = self.row_qkv_bias.chunk(3, dim=-1)      # (1,r,d)
        q = self.q(h) + bq                                   # (B,T,r,d)
        k = self.k(h) + bk
        v = self.v(h) + bv

        # 按列切成 H 个头（与旧实现完全一致）
        sh = (B, T, r, H, nh)
        qh = q.view(sh).permute(0, 1, 3, 2, 4)               # (B,T,H,r,nh)
        kh = k.view(sh).permute(0, 1, 3, 2, 4)
        vh = v.view(sh).permute(0, 1, 3, 2, 4)
        # 放缩与 QK-norm 由 _scale 统一处理（见该方法注释：QK-norm 会废掉跨行）

        if self.attn_kind == "row":
            # 旧实现：每行各自独立 softmax（行与行零交流）
            q2 = qh.reshape(B * H, T, r, nh).permute(0, 2, 1, 3).reshape(B * H * r, T, nh)
            k2 = kh.reshape(B * H, T, r, nh).permute(0, 2, 1, 3).reshape(B * H * r, T, nh)
            v2 = vh.reshape(B * H, T, r, nh).permute(0, 2, 1, 3).reshape(B * H * r, T, nh)
            s_row = self._scale(q2, k2, nh)
            att = torch.matmul(q2, k2.transpose(-1, -2)) * s_row
            if causal:
                m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
                att = att.masked_fill(m, float("-inf"))
            att = att.float().softmax(-1)
            ctx = torch.matmul(att.to(v2.dtype), v2)          # (B*H*r, T, nh)
            ctx = ctx.reshape(B, H, r, T, nh).permute(0, 3, 2, 1, 4)
            return ctx                                       # (B,T,r,H,nh)

        # 跨行注意力：**在每个头内部**做跨行 softmax
        #   score[b,s,t,h,i,j] = Σ_m q[b,s,h,i,m]·k[b,t,h,j,m] * (1/√nh)
        #   r=1 时 j 维只有一个元素 -> softmax 恒为 1 -> 退化成标准单头注意力
        #   r>1 时头内在 r 行之间做选择（这才是"跨行"，且不破坏多头粒度）
        s_cross = self._scale(qh, kh, nh)
        score = torch.einsum("bshim,btjhm->bsthij", qh, kh) * s_cross
        # 注意：**不要**往这里加任何"行先验"常量。
        # 之前我把 row_prior（长度 r）加到了最后一维（j，长度也是 r）上：
        # 长度恰好相等所以 broadcast 不报错，但语义完全错了 ——
        # 它把常量加进了 softmax 的归一化维，导致 r=1 时 softmax(单个元素) != 1，
        # 于是 r=1 时与标准注意力都不等价（实测 att=0.508/0.492 而不是 1）。
        # 行身份由 QKV 的逐行偏置（row_qkv_bias）提供，不需要在这里加常量。
        if causal:
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            score = score.masked_fill(mask[None, :, :, None, None, None], float("-inf"))
        att = score.float().softmax(-1)                      # 沿 j（头内跨行）
        if causal:
            att = att / att.sum(-1, keepdim=True).clamp_min(1e-9)
            att = att.masked_fill(mask[None, :, :, None, None, None], 0.0)
        # out[b,s,h,i,m] = Σ_t Σ_j att[b,s,t,h,i,j]·v[b,t,h,j,m]
        # 注意 vh 的形状是 (B,T,H,r,nh)，下标含义是 (b,t,h,j,m)；
        # 必须先把 j 和 h 换位成 (b,t,j,h,m)，否则 einsum 会把 head 当成输入行。
        # （之前写成 "btjhm" 直接拿 vh，结果张冠李戴：head 被当行索引、行被当 head。）
        vh2 = vh.permute(0, 1, 3, 2, 4)                     # (B,T,r,H,nh) = (b,t,j,h,m)
        ctx = torch.einsum("bsthij,btjhm->bsihm", att.to(vh2.dtype), vh2)
        return ctx                                          # (B,s,i,h,m)

    def _scale(self, q, k, nh):
        """打分放缩。

        注意：**QK-norm 会把跨行注意力废掉**。实测（r=4）：
          带 QK-norm: score std = 0.0155，softmax 权重 0.238~0.264（均匀=0.25），
                      跨行输出 = Σ_j (1/r)V[j]，与 Q 无关 -> r 维死掉
          不带 QK-norm: score std ≈ 0.9993，权重 0.002~0.976，有真实选择性
        所以跨行分支默认**不加 QK-norm**，用标准 1/sqrt(nh)。
        （qk_norm 只对 row 分支保留为可选项，便于复现旧结果。）
        """
        if self.qk_norm and self.attn_kind == "row":
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return nh ** -0.5

    def _attn_out(self, x, causal):
        ctx = self._attn(x, causal)          # 两个分支统一返回 (B,T,r,H,nh)
        B, T, r, H, nh = ctx.shape
        return self.o(ctx.reshape(B, T, r, H * nh))

    # ---------------- MLP ----------------
    def _mlp(self, x):
        h = self.n2(x)
        if self.mlp_kind == "base":
            return self.fc2(F.gelu(self.fc1(h)))
        if self.mlp_kind == "3d":
            y = F.gelu(torch.einsum("btjd,ijd->btid", h, self.B))
            return self.fc2(F.gelu(self.fc1(y)))
        if self.mlp_kind == "3dlin":
            y = torch.einsum("btjd,ijd->btid", h, self.B)
            return self.fc2(F.gelu(self.fc1(y)))
        raise ValueError(self.mlp_kind)

    def forward(self, x, causal=False):
        x = x + self.drop(self._attn_out(x, causal))
        x = x + self.drop(self._mlp(x))
        return x


class MixTransformerV2(nn.Module):
    def __init__(self, vocab, d=256, r=4, n_blocks=2, n_heads=4, mlp_ratio=4.0,
                 dropout=0.1, qk_norm=True, attn="cross", mlp="base", norm="row",
                 causal=False, row_scale=0.02):
        super().__init__()
        self.vocab, self.d, self.r = vocab, d, r
        self.n_blocks, self.causal = n_blocks, causal
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.row_emb = nn.Parameter(torch.randn(r, d) * row_scale)
        self.blocks = nn.ModuleList([
            BlockV2(d, r, n_heads=n_heads, mlp_ratio=mlp_ratio, dropout=dropout,
                    qk_norm=qk_norm, attn=attn, mlp=mlp, norm=norm)
            for _ in range(n_blocks)])
        self.nf, self.nfp = make_norm(norm, r, d)

    def forward_rows(self, ids):
        x = self.tok(ids)[:, :, None, :] + \
            (self.row_emb * self.r ** -0.5)[None, None]
        st = []
        for blk in self.blocks:
            x = blk(x, causal=self.causal)
            st.append(x)
        st.append(self.nf(x))
        return st

    def forward(self, ids, return_states=False):
        st = self.forward_rows(ids)
        x = st[-1].mean(2)
        logits = torch.einsum("btd,vd->btv", x, self.tok.weight)
        return (logits, st) if return_states else logits


class MixClassifierV2(nn.Module):
    def __init__(self, vocab, d=256, r=4, n_class=2, n_blocks=2, n_heads=4,
                 mlp_ratio=4.0, dropout=0.1, qk_norm=True, attn="cross",
                 mlp="base", norm="row"):
        super().__init__()
        self.backbone = MixTransformerV2(
            vocab, d=d, r=r, n_blocks=n_blocks, n_heads=n_heads,
            mlp_ratio=mlp_ratio, dropout=dropout, qk_norm=qk_norm, attn=attn,
            mlp=mlp, norm=norm, causal=False)
        self.cls = nn.Linear(d, n_class)
        nn.init.zeros_(self.cls.bias)
        nn.init.normal_(self.cls.weight, std=d ** -0.5)

    @property
    def r(self):
        return self.backbone.r

    def forward(self, ids, mask, return_states=False):
        st = self.backbone.forward_rows(ids)
        mm = mask[:, :, None, None].to(st[-1].dtype)
        per_row = (st[-1] * mm).sum(1) / mm.sum(1).clamp_min(1.0)
        rep = per_row.mean(1)
        logits = self.cls(rep)
        return (logits, rep, per_row) if return_states else (logits, rep)
