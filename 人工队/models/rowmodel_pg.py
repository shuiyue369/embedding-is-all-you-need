# -*- coding: utf-8 -*-
"""带"逐行 gain"的模型 + 分类头（与 exp_final_lm.py 里同一套改动）。

逐行 gain 的来由见 exp_row_use.py 的注释：行共享权重时，
加性扰动会被归一化压掉，乘性 gain（每行一套，初始化 1.0）才让行有可分性。
额外参数 = r×d×3（每层两个 + 末端一个），r=16 时 12,288 个，占总量 0.5%。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from rowmodel import RowBlock, RowTransformer


class RowTransformerPG(RowTransformer):
    def __init__(self, *a, per_row_gain=False, gain_init=1.0, readout="sum",
                 readout_row_init=0.0, readout_rank=0, **kw):
        super().__init__(*a, **kw)
        self.per_row_gain = per_row_gain
        self.readout = readout
        self.readout_rank = readout_rank
        r, d = self.r, self.d
        if per_row_gain:
            for b in self.blocks:
                b.g1 = nn.Parameter(torch.full((r, d), gain_init))
                b.g2 = nn.Parameter(torch.full((r, d), gain_init))
            self.gf = nn.Parameter(torch.full((r, d), gain_init))
        # ---- 读出方式：把 r 行合成一个 d 维向量的不同做法 ----
        if readout == "learned":            # 每行一个可学标量权重（r 个参数）
            self.row_w = nn.Parameter(torch.ones(r) / r + readout_row_init)
        elif readout == "attn":             # query 对 r 行做注意力池化（d + r 个参数）
            self.row_q = nn.Parameter(torch.randn(d) * d ** -0.5)
            # 这一项是"行身份"：给每一行一个自己的读出偏置。
            # 没有它时，r 行的读出权重在初值是 1/r 完全均匀，
            # 训练也把它们推回均匀（实测 732 步后仍是 [0.125]*8），
            # 于是"矩阵压回向量"这一步把行差异平均掉了。
            self.row_bias = nn.Parameter(torch.randn(r) * readout_row_init)
        elif readout == "flatten_lowrank":
            # 把 r×d 摊平成 r·d 维，"所有行一起"线性压回一个 d 维向量。
            # 这是"矩阵 → 向量"最忠实也最贵的做法（r·d² 个参数），
            # 与"逐行投影再相加"（== 先平均再投影）的本质区别是：
            # 它不假设行的组合方式是"求和"，行的贡献可以各自不同。
            self.proj = nn.Linear(r * d, d, bias=False)
            nn.init.normal_(self.proj.weight, std=(r * d) ** -0.5)
        elif readout == "perrow":
            # 每一行各自一个小投影（d→d，行间共享这个投影，
            # 所以参数量仍是 d² 而不是 r·d²），但**是否共享**由 share_row_proj 控制；
            # 这里默认不共享，用 r 个小投影：r·d²。
            self.proj = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(r)])
            for p in self.proj:
                nn.init.normal_(p.weight, std=d ** -0.5)
        elif readout not in ("sum", "mean", "max", "maxabs"):
            raise ValueError(readout)

    def _row_weights(self, x):
        if self.readout == "learned":
            return self.row_w.softmax(0)[None, None, :]
        lg = torch.einsum("btrd,d->btr", x, self.row_q) * self.d ** -0.5
        if hasattr(self, "row_bias"):
            lg = lg + self.row_bias[None, None, :]
        return lg.float().softmax(-1).to(x.dtype)

    def _row_aggregate(self, x):
        """x: (B,T,r,d) -> (B,T,d)。这是"把矩阵压回向量"的那一步。

        尺度口径：所有读出头都输出"r 行的加权平均"量级的向量，
        所以彼此尺度可比，也与 r=1 时的标准 transformer 完全同尺度。
        （注意：行求和必须除以 **r** 不是 √r；除以 √r 会让 logits 放大 √r 倍。）

        readout 取值：
          sum / mean   线性：mean(x)；可证 sum/r ≡ mean
          max          **逐维取 r 行的最大值**（非线性！）
          maxabs       逐维取 |x| 最大的那一行（保留符号）
          flatten_lowr 把 r×d 摊平，用一个 (r·d)→d 的矩阵压回 d 维
          perrow       每行各自一个 d→d 小投影，再平均
          learned / attn  可学权重的加权平均（线性）
        """
        if self.readout in ("sum", "mean"):
            return x.mean(2)                       # sum/r ≡ mean
        if self.readout == "max":
            # 逐维跨行取最大值。它与"相加"的本质区别：
            # 相加/加权平均都是对行**线性**的，可以写成"先聚合再投影"，
            # 于是矩阵只能贡献"行平均"这一个方向；
            # max 对行非线性，矩阵的每一行都可能在不同维度上胜出，
            # 因此 r 行的差异**无法**被折叠成一个平均值。
            return x.amax(dim=2)
        if self.readout == "maxabs":
            # 逐维保留"绝对值最大"的那一个（带符号）
            idx = x.abs().argmax(dim=2, keepdim=True)
            return torch.gather(x, 2, idx).squeeze(2)
        if self.readout == "flatten_lowrank":
            B, T, r, d = x.shape
            return self.proj(x.reshape(B, T, r * d)) * self.r ** -0.5
        if self.readout == "perrow":
            B, T, r, d = x.shape
            z = torch.stack([self.proj[i](x[:, :, i]) for i in range(r)], dim=2)
            return z.mean(2)
        return (x * self._row_weights(x)[..., None]).sum(2)

    def _norm(self, x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * g[None, None]

    def forward_rows(self, ids):
        """返回逐层 + 末层的逐位置表示列表 [(B,T,r,d), ...]"""
        B, T = ids.shape
        r, d = self.r, self.d
        x = self.tok(ids)[:, :, None, :] + \
            (self.row_emb * self._row_perturb_mult())[None, None]
        states = []
        for blk in self.blocks:
            if self.per_row_gain:
                h = self._norm(x, blk.g1)
            else:
                h = RowBlock._rms(x, blk.g1, blk.eps)
            bq, bk, bv = blk.row_qkv_bias.chunk(3, dim=-1)
            sh = (B, T, r, blk.H, blk.nh)
            q = (blk.q(h) + bq).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
            k = (blk.k(h) + bk).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
            v = (blk.v(h) + bv).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, blk.H, T, blk.nh)
            if blk.qk_norm:
                q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            att = torch.matmul(q, k.transpose(-1, -2)) * blk.nh ** -0.5
            if self.causal:
                m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ids.device), 1)
                att = att.masked_fill(m, float("-inf"))
            att = att.float().softmax(-1)
            ctx = torch.matmul(att.to(v.dtype), v)
            ctx = ctx.reshape(B, r, blk.H, T, blk.nh).permute(0, 3, 1, 2, 4).reshape(B, T, r, d)
            x = x + blk.drop(blk.o(ctx))
            if self.per_row_gain:
                h2 = self._norm(x, blk.g2)
            else:
                h2 = RowBlock._rms(x, blk.g2, blk.eps)
            x = x + blk.drop(blk.fc2(F.gelu(blk.fc1(h2))))
            states.append(x)
        x = self._norm(x, self.gf) if self.per_row_gain else \
            RowBlock._rms(x, self.gf, self.eps)
        states.append(x)
        return states

    def forward(self, ids, return_states=False):
        # 注意：这里**不能**走父类的 forward —— 父类永远用"行求和"读出，
        # 那样 readout/row_q/row_bias 全都不会生效（这个 bug 曾让四种读出
        # 在 r=8 上给出完全相同的数字，差点得出错误结论）。
        states = self.forward_rows(ids)
        x = self._row_aggregate(states[-1])
        logits = torch.einsum("btd,vd->btv", x, self.tok.weight)
        return (logits, states) if return_states else logits


class RowClassifierPG(nn.Module):
    """r×d 语义矩阵 → 逐行池化 → 合成 d 维表示 → 线性分类头。

    readout 决定"怎么把 r 行压回一个 d 维向量"：
      mean   : 行平均（参数量 0，线性）
      sum    : 行求和再除 r（≡ mean）
      max    : 逐维取 r 行的最大值（参数量 0，**非线性**）
      maxabs : 逐维取 |x| 最大的那一行（参数量 0，非线性）
      learned: 每行一个可学标量权重（r 个参数，线性）
      attn   : 用可学 query 对 r 行做注意力池化（d + r 个参数）
      perrow : 不做池化——每行各自过一个 d→C 的线性头，最后对 r 个 logits 取平均
    """

    def __init__(self, vocab, d=256, r=1, n_class=2, per_row_gain=False,
                 n_blocks=2, n_heads=4, mlp_ratio=4.0, dropout=0.1, qk_norm=True,
                 readout_scale="inv_sqrt_r", readout="mean",
                 readout_row_init=0.0):
        super().__init__()
        self.backbone = RowTransformerPG(
            vocab, d=d, r=r, n_blocks=n_blocks, n_heads=n_heads,
            mlp_ratio=mlp_ratio, dropout=dropout, qk_norm=qk_norm, causal=False,
            readout_scale=readout_scale, per_row_gain=per_row_gain,
            readout="mean" if readout == "perrow" else readout,
            readout_row_init=readout_row_init)
        self.readout = readout
        self.cls = nn.Linear(d, n_class)
        nn.init.zeros_(self.cls.bias)
        nn.init.normal_(self.cls.weight, std=d ** -0.5)
        if readout == "learned":
            self.row_w = nn.Parameter(torch.ones(r) / r + readout_row_init)
        elif readout == "attn":
            self.row_q = nn.Parameter(torch.randn(d) * d ** -0.5)
            self.row_bias = nn.Parameter(torch.randn(r) * readout_row_init)

    @property
    def r(self):
        return self.backbone.r

    def aggregate(self, per_row):
        """per_row: (B,r,d) — 与 backbone 的读出方式保持一致"""
        rd = self.readout
        if rd in ("mean", "perrow"):
            return per_row.mean(1)
        if rd == "sum":
            return per_row.mean(1)                 # sum/r ≡ mean
        if rd == "max":
            return per_row.amax(dim=1)
        if rd == "maxabs":
            idx = per_row.abs().argmax(dim=1, keepdim=True)
            return torch.gather(per_row, 1, idx).squeeze(1)
        if rd == "learned":
            return (per_row * self.row_w.softmax(0)[None, :, None]).sum(1)
        if rd == "attn":
            lg = torch.einsum("brd,d->br", per_row, self.row_q) * self.backbone.d ** -0.5
            lg = lg + self.row_bias[None, :]
            w = lg.float().softmax(-1).to(per_row.dtype)
            return (per_row * w[..., None]).sum(1)
        raise ValueError(rd)

    def forward(self, ids, mask, return_states=False):
        B, T = ids.shape
        r, d = self.r, self.backbone.d
        states = self.backbone.forward_rows(ids)
        m = mask[:, :, None, None].to(states[0].dtype)
        per_row = [(s * m).sum(1) / m.sum(1).clamp_min(1.0) for s in states]  # (B,r,d)
        if self.readout == "perrow":
            # 每一行各自分类，再把 r 组 logits 取平均 —— 不做任何行池化
            lg = torch.einsum("brd,cd->brc", per_row[-1], self.cls.weight) \
                + self.cls.bias[None, None]
            logits = lg.mean(1)
            rep = per_row[-1].mean(1)
        else:
            rep = self.aggregate(per_row[-1])
            logits = self.cls(rep)
        if return_states:
            return logits, rep, per_row
        return logits, rep
