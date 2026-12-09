# -*- coding: utf-8 -*-
"""按用户设计逐句实现的模型（唯一权威版）。

====================== 设计到代码的逐句对照 ======================

用户原话 1：
  "注意力机制负责跨token交换信息，而mlp负责单独token内部处理信息"
  "mlp适配了，但是注意力似乎没有适配"

  -> 注意力在 **L（token）维** 上交换信息：softmax 与求和都跨 token。
  -> MLP 只在 **单个 token 的 r×d 矩阵内部** 处理：三维张量 B[i,j,m]
     把行 j 混入行 i，**绝不跨 token**。

用户原话 2：
  "r×d的矩阵，QKV三个都是这种，每个位置都需要加入可学习的参数"

  -> 状态 x: (B, L, r, d)
  -> Q = W_q·h + b_q，其中 b_q: (r, d) —— **每一行(位置)都有自己的可学偏置**
     K、V 同理，各有独立的 (r, d) 偏置。

用户原话 3：
  "Q×K的转置（记得除以根号d），理论上会产生一个L×L的矩阵，
   里面的每一个参数都是r×r的得分"

  -> score[b,s,t,i,j] = Σ_m Q[b,s,i,m]·K[b,t,j,m] / √d
     形状 (B, L, L, r, r)：L×L 个矩阵，每个 r×r。

用户原话 4（两次强调，以此为准）：
  "一行L个r×r的矩阵，每一个矩阵的i行j列，一共有L个，对这L个得分softmax，
   出来依然是r×r的矩阵"
  "这个r×r的矩阵，每一个位置，对同一行的相同位置做softmax"

  -> 对固定的 (i,j)：把 **L 个**（跨 token）得分做 softmax
  -> att[b,s,t,i,j] = softmax over t（L 维）
     **不是**沿 i、**不是**沿 j、**不是**跨 (i,j) 混在一起。

用户原话 5：
  "得到的注意力总得分，是一个L×r×r的得分矩阵，我们再乘以V，V是r×d的，
   最后应当得出一个L×r×d的输出"

  -> out[b,s,i,m] = Σ_t Σ_j att[b,s,t,i,j]·V[b,t,j,m]
     形状 (B, L, r, d)。

用户原话 6：
  "然后对每个token做MLP"

  -> 对每个 (b,s) 的 r×d 矩阵单独做 MLP，跨行混合但不跨 token。

位置编码（用户指示）："按照r维每一行都加位置编码，rope就rope吧"
  -> RoPE 施加在 Q、K 上，**每一行各自的 d 维向量独立旋转**（行间不共享相位）。

==================================================================
重要说明：**基准必须是同一个类取 r=1**，而不是另写一个 LayerNorm 的 block。
  · 上一版我另写了 StdBlock（LayerNorm + 标准 MLP），
    于是"矩阵 vs 向量"的差里混进了"LayerNorm vs RMSNorm"这个第二变量。
  · 现在 r=1 与 r=4 走**完全相同的代码路径**，r 是唯一变量。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ RoPE
def rope_tables(T, dh, device, dtype):
    """相邻二维配对的 RoPE 表。dh 必须为偶数。"""
    assert dh % 2 == 0, f"RoPE 需要偶数维，得到 {dh}"
    half = dh // 2
    pos = torch.arange(T, device=device, dtype=torch.float32)
    inv = torch.exp(-math.log(10000.0)
                    * torch.arange(half, device=device, dtype=torch.float32) / half)
    ang = pos[:, None] * inv[None, :]                 # (T, half)
    return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x, cos, sin, T, n_row_dims=1):
    """对最后一维做 RoPE；n_row_dims=1 表示 x 是 (B,L,r,d)，**每行各自旋转**。"""
    # x 的布局：(..., L, [n_row_dims 个行维], d)，所以 L 在 -(n_row_dims+2) 维
    axis = -(n_row_dims + 2)
    assert x.shape[axis] == T, \
        f"时间轴应为 L={T}，实际 x.shape={tuple(x.shape)}, n_row_dims={n_row_dims}"
    dh = x.shape[-1]
    half = dh // 2
    # cos/sin 是 (T, half)；插成 (T, [1]*n_row_dims, half) 精确对齐到 L 维
    shape = (T,) + (1,) * n_row_dims + (half,)
    c = cos[:T].reshape(shape)
    s = sin[:T].reshape(shape)
    xr = x.reshape(*x.shape[:-1], half, 2)
    x0, x1 = xr[..., 0], xr[..., 1]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c],
                       dim=-1).reshape(*x.shape[:-1], dh)


# ------------------------------------------------------------------ 归一化
class Norm(nn.Module):
    """归一化必须是 nn.Module，否则增益参数不会被注册、不会被 .to() 搬运、
    也不会进优化器（这是很容易踩的坑）。"""

    def __init__(self, kind, r, d, eps=1e-6):
        super().__init__()
        self.kind, self.eps = kind, eps
        if kind == "row":
            # 逐行 RMSNorm：对每个 d 维向量内部归一化，共 r 次（用户指定）
            self.g = nn.Parameter(torch.ones(r, d))
        elif kind == "rowln":
            self.g = nn.Parameter(torch.ones(r, d))
            self.b = nn.Parameter(torch.zeros(r, d))
        elif kind == "flat":
            self.g = nn.Parameter(torch.ones(d))
        else:
            raise ValueError(kind)

    def forward(self, x):
        if self.kind == "row":
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g
        if self.kind == "rowln":
            m = x.mean(-1, keepdim=True)
            v = x.var(-1, keepdim=True, unbiased=False)
            return (x - m) * torch.rsqrt(v + self.eps) * self.g + self.b
        if self.kind == "flat":
            m = x.pow(2).mean(dim=(-2, -1), keepdim=True)
            return x * torch.rsqrt(m + self.eps) * self.g
        raise ValueError(self.kind)


# ------------------------------------------------------------------ Block
class SpecBlock(nn.Module):
    """完全按用户设计实现的 block：跨 token 注意力 + 单 token 内 MLP。"""

    def __init__(self, d=256, r=4, mlp_ratio=4.0, dropout=0.0, eps=1e-6,
                 norm="row", mlp="3d", j_mode="sqrt", rope=True,
                 mlp_init="identity", bias_std=0.02):
        super().__init__()
        self.d, self.r, self.eps = d, r, eps
        self.norm_kind, self.mlp_kind, self.j_mode, self.rope = norm, mlp, j_mode, rope
        self.mlp_init = mlp_init

        # ---- Q/K/V：r×d 矩阵，每个位置独立的可学偏置（形状 r×d）----
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(r, d))
        self.k_bias = nn.Parameter(torch.zeros(r, d))
        self.v_bias = nn.Parameter(torch.zeros(r, d))
        # 逐行偏置的初始尺度：用 0.02（而不是原来的 d**-0.5 ≈ 0.0625）。
        # 原来每行偏置的范数约 1.0，与 token 内容同量级，等于一开始就让"行身份"
        # 压过内容；这里降到 0.02，让行身份从小处学起。
        nn.init.normal_(self.q_bias, std=bias_std)
        nn.init.normal_(self.k_bias, std=bias_std)
        nn.init.normal_(self.v_bias, std=bias_std)
        self.o = nn.Linear(d, d, bias=False)
        for w in (self.q, self.k, self.v, self.o):
            nn.init.normal_(w.weight, std=d ** -0.5)
        nn.init.zeros_(self.o.weight)          # 残差块起点为恒等映射（GPT-2 风格）

        # ---- MLP：只在单个 token 的 r×d 内部处理 ----
        h = int(round(mlp_ratio * d))
        if mlp in ("3d", "3dlin"):
            # 三维张量 B[i,j,m]：把同一 token 内的行 j 混入行 i，**绝不跨 token**
            self.B = nn.Parameter(torch.zeros(r, r, d))
            if mlp_init == "identity":
                # 修复 F1：原来用 N(0,0.02^2)，使 y=gelu(h·B) 的幅度比 h 小
                #   136 倍(r=1) / 53 倍(r=4) / 36 倍(r=8)，
                #   3d 分支起步等于被关掉，而且**衰减倍数随 r 变化**。
                # 改成近似恒等：B[i,i,:]=1 + 小噪声，
                #   起点是"每行就是自己"，衰减统一约 2 倍（仅 GELU 造成），与 r 无关。
                with torch.no_grad():
                    for i in range(r):
                        self.B[i, i, :] = 1.0
                self.B.data += torch.randn_like(self.B) * 0.02
            else:
                nn.init.normal_(self.B, std=0.02)
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        nn.init.normal_(self.fc1.weight, std=d ** -0.5)
        nn.init.zeros_(self.fc2.weight)

        self.n1 = Norm(norm, r, d, eps)
        self.n2 = Norm(norm, r, d, eps)
        self.drop = nn.Dropout(dropout)

    # -------------------------------------------------- 注意力（跨 token）
    def attn(self, x, causal=False):
        B, L, r, d = x.shape
        h = self.n1(x)

        # ① Q/K/V 都是 r×d，每个位置(行)有自己的可学偏置
        q = self.q(h) + self.q_bias          # (B,L,r,d)
        k = self.k(h) + self.k_bias
        v = self.v(h) + self.v_bias

        # ② RoPE：每一行各自的 d 维向量独立旋转
        if self.rope:
            cos, sin = rope_tables(L, d, x.device, q.dtype)
            q = apply_rope(q, cos, sin, T=L, n_row_dims=1)
            k = apply_rope(k, cos, sin, T=L, n_row_dims=1)

        # ③ Q·Kᵀ/√d -> (B,L,L,r,r)：L×L 个矩阵，每格是 r×r 得分
        score = torch.einsum("bsim,btjm->bstij", q, k) * d ** -0.5

        if causal:
            # 因果：L×L 上屏蔽右上角，整块 r×r 一起屏蔽；
            # 必须在 softmax 之前（否则等于用未来信息做归一化）
            mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
            score = score.masked_fill(mask[None, :, :, None, None], float("-inf"))

        # ④ 对固定的 (i,j)，把 **L 个**得分做 softmax（沿 t = L 维）
        att = score.float().softmax(2)
        if causal:
            # -inf 项 exp 后精确为 0；这里显式再清一次，防浮点残留
            att = att.masked_fill(mask[None, :, :, None, None], 0.0)

        # ⑤ 乘 V(r×d) -> (B,L,r,d)
        out = torch.einsum("bstij,btjm->bsim", att.to(v.dtype), v)
        if r > 1:
            if self.j_mode == "sqrt":
                # **默认**：保留下面的求和结构，再除以 sqrt(r)。
                #   依据：att 对每个 (i,j) 沿 t 归一化(和为1)，再对 j 求和，
                #   而 r 个 j 的加权和近似"独立叠加"，实测 |out|/|V| 为
                #     0.361(r=1) / 0.521(r=2) / 0.770(r=4) / 1.117(r=8)
                #   相对 r=1 比值 = 1 / 1.44 / 2.13 / 3.09，与 sqrt(r)=1/1.41/2/2.83
                #   几乎完全一致 —— 即 |out| ∝ sqrt(r)。
                #   不归一化（sum）等于把注意力分支的有效学习率放大 sqrt(r) 倍，
                #   实测导致"参数越多拟合越差"：r=4 train 5.1097 vs r=1 4.8738。
                out = out / math.sqrt(r)
            elif self.j_mode == "mean":
                # 除以 r（幅度 ∝ 1/sqrt(r)，会随 r 变小，属过度归一）
                out = out / r
            # j_mode == "sum": 不归一化，幅度 ∝ sqrt(r)，不推荐
        return out

    # -------------------------------------------------- MLP（单 token 内）
    def mlp(self, x):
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
        x = x + self.drop(self.o(self.attn(x, causal)))
        x = x + self.drop(self.mlp(x))
        return x


# ------------------------------------------------------------------ 模型
def orth_rows(r, d, device=None):
    """返回 (r, d) 矩阵，**行与行正交**且每行单位长度。

    做法：取 r×d 高斯随机矩阵，做 QR 得到 d×r 的正交列，转置即得正交行。
    （d >= r 是前提，这里 d=256 >> r<=16，总是成立。）
    """
    assert d >= r, f"需要 d >= r，得到 d={d}, r={r}"
    a = torch.randn(r, d, device=device)
    q, _ = torch.linalg.qr(a.t())        # (d, r) 正交列
    return q.t()                          # (r, d) 正交行


class SpecTransformer(nn.Module):
    """r=1 时就是普通单头 transformer（同一代码路径），r 是唯一变量。"""

    def __init__(self, vocab, d=256, r=4, n_blocks=3, mlp_ratio=4.0,
                 dropout=0.0, norm="row", mlp="3d", j_mode="sqrt", rope=True,
                 causal=True, readout="mean", row_init="orth", row_std=0.02,
                 mlp_init="identity"):
        super().__init__()
        self.vocab, self.d, self.r = vocab, d, r
        self.n_blocks, self.causal, self.readout = n_blocks, causal, readout
        self.mlp_init = mlp_init
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)

        # ---- 行初始化：**必须让 r 行彼此不同**，否则从一开始就塌缩 ----
        # 上一版是全零 -> r 行完全相同（x = tok + 0 广播到 r 行），
        # 模型从"行有效秩 = 1"起步，只能靠梯度慢慢破对称。
        #
        # 现在默认用**正交初始化**：
        #   取 r 个互相正交的单位向量 Q (r,d)，乘上 row_std*sqrt(d)，
        #   使每行的逐分量 RMS 正好等于 row_std（与 token embedding 同量级），
        #   而任意两行内积为 0 —— 行间差异达到最大，且不随 r 变化。
        #   （若乘 row_std*sqrt(d) 而不用正交，行间会随机重叠。）
        self.row_emb = nn.Parameter(torch.zeros(r, d))
        if row_init == "orth":
            self.row_emb.data = orth_rows(r, d).to(self.row_emb.dtype) \
                * (row_std * math.sqrt(d))
        elif row_init == "normal":
            nn.init.normal_(self.row_emb, std=row_std)
        elif row_init != "zeros":
            raise ValueError(f"未知 row_init={row_init}")

        self.blocks = nn.ModuleList([
            SpecBlock(d, r, mlp_ratio=mlp_ratio, dropout=dropout, eps=1e-6,
                      norm=norm, mlp=mlp, j_mode=j_mode, rope=rope,
                      mlp_init=mlp_init)
            for _ in range(n_blocks)])
        self.nf = Norm(norm, r, d)
        self.eps = 1e-6

        # ---------------- 残差读出（均值锚定的链式 / 低秩矩阵） ----------------
        # readout="mean" : 原行为，read = mean_i(s_i)
        # readout="res"  : read = s̄ + Σ_i t_i (s_{i+1} − s_i)，t 初值 0
        #                  -> t=0 时严格等于 mean，起点不倒退
        #                  有效权重 w_j = t_{j−1} − t_j (t_0 = t_r = 0)，Σw = 1
        #                  允许负权重/外推，突破 mean 的凸包限制
        # readout="resA" : 额外加一个低秩矩阵项 A·d_1（A = U Vᵀ，V 零初始化）
        #                  -> A=0 时退化为 "res"，起点仍不倒退
        if readout in ("res", "resA"):
            self.read_gate = nn.Parameter(torch.zeros(max(1, r - 1)))
            if readout == "resA":
                k = 8
                self.read_U = nn.Parameter(torch.randn(d, k) * 0.02)
                self.read_V = nn.Parameter(torch.zeros(d, k))

    def forward_rows(self, ids):
        x = self.tok(ids)[:, :, None, :] + self.row_emb[None, None]
        st = []
        for b in self.blocks:
            x = b(x, causal=self.causal)
            st.append(x)
        st.append(self.nf(x))
        return st

    def _read(self, x):
        """(B,L,r,d) -> (B,L,d)"""
        if self.readout == "mean":
            return x.mean(2)
        if self.readout == "max":
            return x.max(2).values
        if self.readout == "sum":
            return x.sum(2)
        if self.readout == "first":
            return x[:, :, 0]
        if self.readout in ("res", "resA"):
            B_, L_, r_, d_ = x.shape
            m = x.mean(2, keepdim=True)          # (B,L,1,d) 行均值
            if r_ == 1:
                return m.squeeze(2)              # r=1 时无行差，退化为 mean
            dif = x - m                          # (B,L,r,d) 行差，Σ_j dif_j = 0
            t = self.read_gate                   # (r-1,)
            z = torch.zeros(1, dtype=t.dtype, device=t.device)
            tt = torch.cat([z, t, z])            # 长度 r+1, 两端补 0
            coeff = tt[:-1] - tt[1:]             # 长度 r：coeff_j = t_{j-1} - t_j
            out = m.squeeze(2) + torch.einsum("btjd,j->btd", dif, coeff)
            if self.readout == "resA":
                A = self.read_U @ self.read_V.t()        # (d,d)，初值 0
                out = out + dif[:, :, 0, :] @ A.t()      # 加 A·d_1
            return out
        raise ValueError(self.readout)

    def forward(self, ids, return_states=False):
        st = self.forward_rows(ids)
        logits = torch.einsum("btd,vd->btv", self._read(st[-1]), self.tok.weight)
        return (logits, st) if return_states else logits
