# -*- coding: utf-8 -*-
"""把两处"跨行"改动合成一个 block，并配残差 + 逐行归一化。

归一化有两种口径，用 --norm 选：
  row  : **逐行**归一化 —— 对每一个 d 维向量内部做 RMSNorm，一共归一化 r 次
         （形状 (r,d) 的 gain，每一行有自己的增益）
  flat : 全体归一化 —— 把 r×d 当成一个整体向量归一化（gain 形状 (d,) 广播）

注意力两种口径：
  cross : 跨行注意力（用户设计）—— Q/K/V 是 r×d 矩阵，score(s,t,i,j) 是 r×r 块，
          softmax 沿行维 j 做，L×L 右上角整块屏蔽（-inf -> softmax -> 重归一化 -> 清零）
  row   : 现在的实现 —— 每行各自在 L 个 token 上做 softmax，行与行零交流

MLP 三种口径：
  3d    : 三维张量逐通道跨行混合 + GELU       y[i,m] = act(Σ_j B[i,j,m]·x[j,m])
  3dlin : 同上但不加激活（对照：证明激活是必需的）
  base  : 逐行标准 MLP（无跨行）
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_norm(kind, r, d, eps=1e-6):
    """返回一个 (x)->x 的归一化函数；row = 逐行（归一化 r 次），flat = 整体一次。"""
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


class CrossBlock(nn.Module):
    """跨行注意力 + 多维 MLP + 残差 + 归一化。"""

    def __init__(self, d=256, r=4, n_heads=4, mlp_ratio=4.0, dropout=0.1,
                 eps=1e-6, qk_norm=True, attn="cross", mlp="3d", norm="row"):
        super().__init__()
        self.d, self.r, self.H, self.nh = d, r, n_heads, d // n_heads
        self.eps, self.qk_norm = eps, qk_norm
        self.attn_kind, self.mlp_kind, self.norm_kind = attn, mlp, norm
        # ---- 注意力投影（全部是 d×d 单矩阵、所有行共享）----
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        for w in (self.q, self.k, self.v, self.o):
            nn.init.normal_(w.weight, std=d ** -0.5)
        nn.init.zeros_(self.o.weight)
        # 逐行 QKV 偏置：给"行身份"，形状 r×3d，与 r 线性
        self.row_qkv_bias = nn.Parameter(torch.zeros(1, r, 3 * d))
        nn.init.normal_(self.row_qkv_bias, std=0.02)
        # 行先验（软注意力的初值；content-independent）
        self.row_prior = nn.Parameter(torch.zeros(r))
        # ---- MLP ----
        h = int(round(mlp_ratio * d))
        if mlp in ("3d", "3dlin"):
            # 三维张量：B[i,j,m]，把一片 r×d 语义矩阵线性变换成另一片
            self.B = nn.Parameter(torch.zeros(r, r, d))
            nn.init.normal_(self.B, std=0.02)
            self.fc1 = nn.Linear(d, h, bias=False)
            self.fc2 = nn.Linear(h, d, bias=False)
            nn.init.normal_(self.fc1.weight, std=d ** -0.5)
            nn.init.zeros_(self.fc2.weight)
        else:
            self.fc1 = nn.Linear(d, h, bias=False)
            self.fc2 = nn.Linear(h, d, bias=False)
            nn.init.normal_(self.fc1.weight, std=d ** -0.5)
            nn.init.zeros_(self.fc2.weight)
        # ---- 归一化（两个子层各一个）----
        self.n1, self.n1p = make_norm(norm, r, d, eps)
        self.n2, self.n2p = make_norm(norm, r, d, eps)
        self.drop = nn.Dropout(dropout)

    # ---------------- 注意力 ----------------
    def _attn(self, x, causal):
        B, T, r, d = x.shape
        h = self.n1(x)
        bq, bk, bv = self.row_qkv_bias.chunk(3, dim=-1)      # (1,r,d)
        q = self.q(h) + bq
        k = self.k(h) + bk
        v = self.v(h) + bv
        if self.attn_kind == "row":
            # 旧实现：每行把 d 切 4 头，在 (B*r, H, T, nh) 上做标准注意力
            sh = (B, T, r, self.H, self.nh)
            q2 = q.view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, self.H, T, self.nh)
            k2 = k.view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, self.H, T, self.nh)
            v2 = v.view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, self.H, T, self.nh)
            if self.qk_norm:
                q2 = q2 / q2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                k2 = k2 / k2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            att = torch.matmul(q2, k2.transpose(-1, -2)) * self.nh ** -0.5
            if causal:
                m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
                att = att.masked_fill(m, float("-inf"))
            att = att.float().softmax(-1)
            ctx = torch.matmul(att.to(v2.dtype), v2)
            ctx = ctx.reshape(B, r, self.H, T, self.nh).permute(0, 3, 1, 2, 4)
            return ctx.reshape(B, T, r, d)
        # 跨行注意力（用户设计）
        if self.qk_norm:
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            inv = self.nh ** -0.5
        else:
            inv = d ** -0.5
        score = torch.einsum("bsim,btjm->bstij", q, k) * inv       # (B,s,t,i,j)
        score = score + self.row_prior[None, None, None, :, None]
        if causal:
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            score = score.masked_fill(mask[None, :, :, None, None], float("-inf"))
        att = score.float().softmax(-1)
        if causal:
            att = att / att.sum(-1, keepdim=True).clamp_min(1e-9)
            att = att.masked_fill(mask[None, :, :, None, None], 0.0)
        return torch.einsum("bstij,btjd->bsid", att.to(v.dtype), v)   # (B,T,r,d)

    # ---------------- MLP ----------------
    def _mlp(self, x):
        if self.mlp_kind == "base":
            h = self.n2(x)
            return self.fc2(F.gelu(self.fc1(h)))
        h = self.n2(x)
        if self.mlp_kind == "3d":
            # 三维张量逐通道跨行混合，**带激活**（关键）
            y = torch.einsum("btjd,ijd->btid", h, self.B)
            y = F.gelu(y)
            return self.fc2(F.gelu(self.fc1(y)))
        if self.mlp_kind == "3dlin":
            y = torch.einsum("btjd,ijd->btid", h, self.B)          # 不带激活
            return self.fc2(F.gelu(self.fc1(y)))
        raise ValueError(
            f"未知 mlp_kind={self.mlp_kind!r} (type={type(self.mlp_kind).__name__})")

    def forward(self, x, causal=False):
        x = x + self.drop(self.o(self._attn(x, causal)))
        x = x + self.drop(self._mlp(x))
        return x


class CrossMixTransformer(nn.Module):
    def __init__(self, vocab, d=256, r=4, n_blocks=2, n_heads=4, mlp_ratio=4.0,
                 dropout=0.1, qk_norm=True, attn="cross", mlp="3d", norm="row",
                 causal=False, row_scale=0.02, readout="mean"):
        super().__init__()
        self.vocab, self.d, self.r = vocab, d, r
        self.n_blocks, self.causal, self.readout = n_blocks, causal, readout
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.row_emb = nn.Parameter(torch.randn(r, d) * row_scale)
        self.blocks = nn.ModuleList([
            CrossBlock(d, r, n_heads=n_heads, mlp_ratio=mlp_ratio,
                       dropout=dropout, qk_norm=qk_norm, attn=attn, mlp=mlp,
                       norm=norm) for _ in range(n_blocks)])
        self.nf, self.nfp = make_norm(norm, r, d)
        self.eps = 1e-6

    def forward_rows(self, ids):
        x = self.tok(ids)[:, :, None, :] + \
            (self.row_emb * self.r ** -0.5)[None, None]
        st = []
        for blk in self.blocks:
            x = blk(x, causal=self.causal)
            st.append(x)
        x = self.nf(x)
        st.append(x)
        return st

    def forward(self, ids, return_states=False):
        st = self.forward_rows(ids)
        x = st[-1].mean(2)
        logits = torch.einsum("btd,vd->btv", x, self.tok.weight)
        return (logits, st) if return_states else logits


class CrossMixClassifier(nn.Module):
    def __init__(self, vocab, d=256, r=4, n_class=2, n_blocks=2, n_heads=4,
                 mlp_ratio=4.0, dropout=0.1, qk_norm=True, attn="cross",
                 mlp="3d", norm="row", readout="mean"):
        super().__init__()
        self.backbone = CrossMixTransformer(
            vocab, d=d, r=r, n_blocks=n_blocks, n_heads=n_heads,
            mlp_ratio=mlp_ratio, dropout=dropout, qk_norm=qk_norm, attn=attn,
            mlp=mlp, norm=norm, causal=False, readout=readout)
        self.readout = readout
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
        if return_states:
            return logits, rep, per_row
        return logits, rep
