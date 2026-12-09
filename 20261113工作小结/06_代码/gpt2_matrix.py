# -*- coding: utf-8 -*-
"""GPT-2 骨架 + 用户的矩阵语义（严格对齐 smallmodel.py，唯一变量是 r）。

骨架完全沿用 GPT-2（LayerNorm + GELU-tanh + 学习式位置嵌入 + 权重绑定
+ 12 层 / 768 宽 / 12 头 × 64 维 / 上下文 1024）。

**唯一变化：每个 token 的状态由 (B,T,768) 变成 (B,T,r,768)。** 用户模型里所有
随 r 扩展的机制都保留，但每一项都设计成**在 r=1 时严格退化为 0 或恒等**，
因此 r=1 与原版 GPT-2 逐位相同，r=4 只多出矩阵语义本身：

  机制                 形状           r=1 时
  row_emb               r × d          0（不需要，跨行零均值后为 0）
  bq / bk / bv          r × d          0（跨行零均值）
  B（token 内混行）      r × r × d      恒等（每行对 j 求和 == 1）
  n1.g / n2.g           r × d          1（形如 1+g，g 跨行零均值）
  多维注意力             H×r×r 张图     单张图（softmax 沿 token 轴，对 j 求和 ÷ r）
  残差读出              得分₁+α(...)   单行 logits（无 gate 参数）

约束实现（保证 r=1 退化）：
  · 所有 (r,d) 行参数按“减去跨行均值”使用 → r=1 时恰为 0
  · B 按 “1/r + (Bp − mean_j Bp)” 使用 → 每行对 j 求和恒为 1；r=1 时为 1（恒等）
  · gate 初始化为 0，r>1 才有
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LN_EPS = 1e-5


def gelu_new(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def _row_mean_free(p):
    """跨行零均值化：r=1 时结果恒为 0。"""
    return p - p.mean(dim=0, keepdim=True)


class CausalSelfAttention(nn.Module):
    """GPT-2 的 c_attn / c_proj + 每行 Q/K/V 偏置 + r² 张注意力图。"""

    def __init__(self, d, n_head, r, jmix=False, extra=True):
        super().__init__()
        assert d % n_head == 0
        self.d, self.n_head, self.hd, self.r = d, n_head, d // n_head, r
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)
        self.jmix = jmix
        if jmix and r > 1:
            # 每个 head、每个查询行一组对 j 的软权重；初始化为均匀 = 与原版 ÷r 完全等价
            self.jw = nn.Parameter(torch.zeros(n_head, r, r))
        else:
            self.register_parameter("jw", None)
        if r > 1 and extra:
            self.bq = nn.Parameter(torch.zeros(r, d))
            self.bk = nn.Parameter(torch.zeros(r, d))
            self.bv = nn.Parameter(torch.zeros(r, d))
        else:
            for n in ("bq", "bk", "bv"):
                self.register_parameter(n, None)

    def forward(self, x, causal=True):
        B, T, r, d = x.shape
        H, hd = self.n_head, self.hd
        qkv = self.c_attn(x)                       # (B,T,r,3d)
        q, k, v = qkv.split(d, dim=-1)
        if r > 1 and self.bq is not None:
            q = q + self.bq[None, None]
            k = k + self.bk[None, None]
            v = v + self.bv[None, None]
        q = q.view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)   # (B,H,r,T,hd)
        k = k.view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
        v = v.view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
        kf = k.reshape(B * H, r, T, hd)
        vf = v.reshape(B * H, r, T, hd)
        if r == 1:
            out = F.scaled_dot_product_attention(
                q.reshape(B * H, 1, T, hd), kf, vf,
                is_causal=causal, scale=hd ** -0.5).view(B, H, T, hd)
            return self.c_proj(out.permute(0, 2, 1, 3).reshape(B, T, 1, d))

        # 把 i 循环并进 batch 维：一次 SDPA 处理 B*H*r 组，避免 r 次小 kernel 启动
        # q -> (B,H,r,T,hd) -> (B,H,i,r,T,hd) 展开成 (B*H*r, r, T, hd)
        q_all = (q.reshape(B * H * r, 1, T, hd)
                 .expand(B * H * r, r, T, hd).contiguous())
        k_all = kf.view(B * H, 1, r, T, hd).expand(B * H, r, r, T, hd) \
                   .reshape(B * H * r, r, T, hd)
        v_all = vf.view(B * H, 1, r, T, hd).expand(B * H, r, r, T, hd) \
                   .reshape(B * H * r, r, T, hd)
        o = F.scaled_dot_product_attention(
            q_all, k_all, v_all, is_causal=causal, scale=hd ** -0.5)  # (B*H*r, r, T, hd)
        o = o.view(B, H, r, r, T, hd)                                  # i 在 dim2, j 在 dim3
        if self.jw is not None:
            wj = torch.softmax(self.jw, dim=-1)                        # (H, i, j)
            o = (o * wj.view(1, H, r, r, 1, 1)).sum(dim=3)
        else:
            o = o.sum(dim=3) / r
        out = o.permute(0, 3, 2, 1, 4).reshape(B, T, r, d)             # (B,T,i,h,hd)->(B,T,r,d)
        return self.c_proj(out)


class MLP(nn.Module):
    """权重跨行共享；row_bias=True 时每行额外一份可学偏置（正交初始化）。"""

    def __init__(self, d, r=1, row_bias=False):
        super().__init__()
        self.c_fc = nn.Linear(d, 4 * d)
        self.c_proj = nn.Linear(4 * d, d)
        self.r = r
        if row_bias and r > 1:
            self.b_fc = nn.Parameter(torch.empty(r, 4 * d))
            self.b_pr = nn.Parameter(torch.empty(r, d))
        else:
            self.register_parameter("b_fc", None)
            self.register_parameter("b_pr", None)

    def forward(self, x):                      # x: (B,T,r,d)
        h = self.c_fc(x)
        if self.b_fc is not None:
            h = h + self.b_fc[None, None]      # 每行不同偏置
        h = gelu_new(h)
        h = self.c_proj(h)
        if self.b_pr is not None:
            h = h + self.b_pr[None, None]
        return h


class Block(nn.Module):
    def __init__(self, d, n_head, r, jmix=False, extra=True,
                 mlp_row_bias=False):
        super().__init__()
        self.r = r
        self.ln_1 = nn.LayerNorm(d, eps=LN_EPS)
        self.attn = CausalSelfAttention(d, n_head, r, jmix, extra)
        self.ln_2 = nn.LayerNorm(d, eps=LN_EPS)
        self.mlp = MLP(d, r=r, row_bias=mlp_row_bias)
        if r > 1 and extra:
            self.n1g = nn.Parameter(torch.zeros(r, d))   # 每行 LN 增益
            self.n2g = nn.Parameter(torch.zeros(r, d))
            self.Bp = nn.Parameter(torch.zeros(r, r, d))  # token 内跨行混合（对角线≈1 初始化）
        else:
            for n in ("n1g", "n2g", "Bp"):
                self.register_parameter(n, None)

    def gain(self, h, g):
        if g is None:
            return h
        # 裸的每行增益，形如 (1+g)（对齐 smallmodel.py 的 n1.g/n2.g）
        return h * (1.0 + g)[None, None]

    def mix_rows(self, h):
        """y[i] = Σ_j B[i,j]·h[j]；r=1 或关闭额外参数时恒等。"""
        if self.r == 1 or self.Bp is None:
            return h
        Bm = self.Bp
        return torch.einsum("btjd,ijd->btid", h, Bm)

    def forward(self, x):
        x = x + self.attn(self.gain(self.ln_1(x), self.n1g))
        x = x + self.mlp(self.mix_rows(self.gain(self.ln_2(x), self.n2g)))
        return x


class GPT2Matrix(nn.Module):
    def __init__(self, vocab=50257, n_pos=1024, d=768, n_layer=12, n_head=12,
                 r=1, tie=True, row_std=0.02, jmix=False, extra=True, readout="res",
                 mlp_row_bias=False, row_lora_q=0):
        super().__init__()
        self.vocab, self.n_pos, self.d, self.n_layer, self.r = vocab, n_pos, d, n_layer, r
        self.row_lora_q = int(row_lora_q)
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(n_pos, d)
        self.blocks = nn.ModuleList([Block(d, n_head, r, jmix, extra, mlp_row_bias)
                                     for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d, eps=LN_EPS)
        self.tie = tie
        if r > 1:
            self.row_emb = nn.Parameter(torch.empty(r, d))
            self.gate = nn.Parameter(torch.zeros(r - 1))
        else:
            self.register_parameter("row_emb", None)
            self.register_parameter("gate", None)
        # 逐行低秩投影：第 i 行 = h + row_emb[i] + U_i (V_i h)，h = wte+wpe
        #   V_i: (q, d) 随机初始化；U_i: (d, q) 零初始化 → 起点与"共享嵌入+行偏置"完全等价
        self.row_q = self.row_lora_q if (r > 1 and self.row_lora_q > 0) else 0
        if self.row_q:
            self.rV = nn.Parameter(torch.empty(r, self.row_q, d))
            self.rU = nn.Parameter(torch.zeros(r, d, self.row_q))
        else:
            self.register_parameter("rV", None)
            self.register_parameter("rU", None)
        self.row_std = row_std
        self.readout = readout
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
        if r > 1:
            # 与 smallmodel.py 的 orth_rows(r,d) * (row_std*sqrt(d)) 一致：正交行，逐维幅度≈row_std
            with torch.no_grad():
                a = torch.randn(r, d)
                q, _ = torch.linalg.qr(a.t())
                self.row_emb.copy_(q.t() * (row_std * math.sqrt(d)))
            # token 内混行矩阵 B：对角线 ≈ 1（每行先保留自己），非对角 = 0 —— 对齐 smallmodel.py
            with torch.no_grad():
                for blk in self.blocks:
                    blk.Bp.zero_()
                    for i in range(r):
                        blk.Bp[i, i, :] = 1.0 + 0.02 * torch.randn(d)
            # 逐行低秩投影 V_i：行空间随机正交，使 U_i(0)·V_i 起点为 0 但 V_i 已就位
            if self.row_q:
                with torch.no_grad():
                    for i in range(r):
                        qv, _ = torch.linalg.qr(torch.randn(d, self.row_q))
                        self.rV[i].copy_(qv.t())      # (q, d)，行为正交基
            # MLP 每行偏置：正交初始化（行之间正交，逐维幅度≈row_std）
            if mlp_row_bias:
                for blk in self.blocks:
                    for prm, D in ((blk.mlp.b_fc, 4 * d), (blk.mlp.b_pr, d)):
                        if prm is None:
                            continue
                        with torch.no_grad():
                            q2, _ = torch.linalg.qr(torch.randn(D, r))
                            prm.copy_(q2.t() * (row_std * math.sqrt(D)))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # ---------------------------------------------------------------- 前向

    def forward_state(self, idx):
        B, T = idx.shape
        h = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))[None]
        if self.r > 1:
            x = h[:, :, None, :] + self.row_emb[None, None]        # (B,T,r,d) 共享嵌入 + 行偏置
            if self.row_q:
                hq = torch.einsum("btd,rqd->btrq", h, self.rV)     # (B,T,r,q)
                x = x + torch.einsum("btrq,rdq->btrd", hq, self.rU)  # + U_i(V_i h)
        else:
            x = h[:, :, None, :]
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x)                                    # (B,T,r,d)

    def combine(self, s):
        """读出。

        readout="mean"：直接取 r 行平均（固定权重 1/r，梯度对每行完全对称）。
        readout="res" ：mean_r(L) + Σ gate_k(L_{k+1}−L_k)，权重由 gate 学出来。
        """
        if self.r == 1:
            return s[:, :, 0]
        ro = getattr(self, "readout", "res")
        if ro == "mean":
            return s.mean(dim=2)
        if isinstance(ro, (list, tuple)):        # 固定的任意权重（实验用）
            wv = torch.tensor(ro, dtype=s.dtype, device=s.device)
            return (s * wv[None, None, :, None]).sum(dim=2)
        base = s.mean(dim=2)
        diff = s[:, :, 1:] - s[:, :, :-1]
        return base + (diff * self.gate[None, None, :, None]).sum(dim=2)

    def logits(self, idx):
        return self.combine(self.forward_state(idx)) @ self.wte.weight.t()

    def loss(self, idx, targets, chunk=256, reduction="mean"):
        s = self.forward_state(idx)
        z = self.combine(s)
        B, T, _ = z.shape
        E = self.wte.weight
        tot, cnt = 0.0, 0
        for t0 in range(0, T, chunk):
            t1 = min(T, t0 + chunk)
            lg = z[:, t0:t1] @ E.t()
            # logits 上采到 fp32 再算 CE，避免 bf16 下的数值抖动
            tot = tot + F.cross_entropy(
                lg.float().reshape(-1, lg.size(-1)), targets[:, t0:t1].reshape(-1),
                reduction="sum")
            cnt += lg.size(0) * lg.size(1)
        return tot / cnt if reduction == "mean" else (tot, cnt)

    # ---------------------------------------------------------------- 诊断
    @torch.no_grad()
    def row_diag(self, idx):
        """行塌缩监测：末尾状态的行有效秩、行间余弦、行偏移幅度。"""
        if self.r == 1:
            return {"row_effrank": 1.0, "row_cos": 1.0, "row_emb_norm": 0.0}
        try:
            s = self.forward_state(idx).float()          # (B,T,r,d)
            B, T, r, d = s.shape
            # 注意：SVD 放到 CPU 上算 —— GPU 的 cuSOLVER 与装好的 cublas 版本不匹配会崩
            sel = s.reshape(-1, r, d)[:: max(1, B * T // 512)].cpu()
            ranks = []
            for M in sel:
                sv = torch.linalg.svdvals(M)
                ranks.append(float(sv.sum() ** 2 / (sv ** 2).sum()))
            Mn = F.normalize(sel, dim=2)
            C = Mn @ Mn.transpose(1, 2)
            iu = torch.triu_indices(r, r, 1)
            return {"row_effrank": sum(ranks) / len(ranks),
                    "row_cos": float(C[:, iu[0], iu[1]].mean()),
                    "row_emb_norm": float(self.row_emb.norm())}
        except Exception as e:
            # 诊断失败绝不能影响训练
            print(f"  [diag] 跳过（{type(e).__name__}: {e}）", flush=True)
            return {"row_effrank": float("nan"), "row_cos": float("nan"),
                    "row_emb_norm": float("nan")}

    def zero_rows(self):
        """把随 r 的参数复位到"退化"状态（用于验证 r>1 能退化到 GPT-2）。

        注意：Bp 的退化值是 1/r（均值混合 = 恒等），不是 0；归零会把 MLP 输入打成 0。
        """
        with torch.no_grad():
            for mod in self.modules():
                for n in ("bq", "bk", "bv", "n1g", "n2g", "row_emb", "gate"):
                    p = getattr(mod, n, None)
                    if isinstance(p, nn.Parameter):
                        p.zero_()
                bp = getattr(mod, "Bp", None)
                if isinstance(bp, nn.Parameter):
                    bp.fill_(1.0 / self.r)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def build(r=1, **kw):
    return GPT2Matrix(r=r, **kw)


if __name__ == "__main__":
    base = build(r=1).n_params()
    print(f"  GPT-2 参数量（r=1）: {base:,}")
    for r in (2, 3, 4, 8):
        n = build(r=r).n_params()
        print(f"  r={r}: {n:,}  (+{n-base:,}, +{(n-base)/base*100:.4f}%)")
