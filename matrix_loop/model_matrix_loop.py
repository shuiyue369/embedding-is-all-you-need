# -*- coding: utf-8 -*-
"""矩阵语义模型 v3 —— 固定行基 + 秩一写入 + 循环思考 + 跨 token 潜状态反馈
================================================================================

形状约定（全文统一）
    B   batch                T   序列长度
    r   行数                 d   隐藏宽度（= 头数 n_head × 头维 hd）
    L   Block 数             K   外层连续计算轮数（n_rounds）
    V   词表

每个 token 的语义是一个 r×d 矩阵 H_t，而不是 1×d 向量。与旧版（gpt2_matrix_v2 里
wte 直接是 (V, r, d)）的关键差别是：新版的矩阵由「固定行基 R」+「token 向量的秩一
写入」构成，词嵌入回到 1×d，因此词表参数从 V·r·d 降到 V·d。

一轮（round k）的完整数据流：

    U_t^(k) = H_t^(k-1) + λ_k · a^T h_t + γ_k · N(H_(t-1)^(k-1))
    H_t^(k) = U_t^(k) + η_k · ( F_θ(U^(k))_t - U_t^(k) )

其中
    h_t       = wte[x_t] + wpe[t]                 (1×d)
    R         = 可学习行基                        (r×d)，H_t^(-1) = R
    a         = 1 + ã，ã 初始 0                   (r,)
    N         = 逐行 RMSNorm（只在跨 token 反馈入口用）
    F_θ       = L 层 pre-LN Block（多维注意力 + 逐行偏置 MLP）
    λ_0=1, η_0=1, γ_0=0                           第一轮退化为非循环架构

读出（只在最后一轮 K-1 之后做）：

    z_t = H_(t,0) + Σ_{i=1}^{r-1} ω_i (H_(t,i) - H_(t,i-1))
    logits_t = LN(z_t) W_vocab^T,  W_vocab = wte（权重绑定）

多维注意力（MDA）：对每个头 h、目标行 i、源行 j 各自一张沿 token 轴的 softmax，
把 r×r 张图对源行求平均后拼接所有头，再做输出投影。r=1 时严格退化为标准因果自注意力。

多维注意力与残差读出的写法沿用本地 server_snapshot/code/gpt2_matrix_r.py 的实现
（per-(i,j) 的 SDPA 循环、逐行偏置、gate 展开式读出），其余部分（行基、秩一写入、
循环、跨 token 反馈、截断反向、KV cache、推理步进）为重新实现。

用法：
    from model_matrix_loop import MatrixLoopConfig, MatrixLoopLM
    cfg = MatrixLoopConfig(vocab_size=6400, d=256, r=4, n_layer=4, n_head=4, n_rounds=2)
    model = MatrixLoopLM(cfg)
    out = model(idx, targets=targets)          # {"logits", "loss", ...}
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "MatrixLoopConfig",
    "MatrixLoopLM",
    "MatrixKVCache",
    "MultiDimAttention",
    "RowBiasMLP",
    "RowLayerNorm",
    "RowRMSNorm",
    "matrix_stats",
]


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------
@dataclass
class MatrixLoopConfig:
    vocab_size: int = 6400
    block_size: int = 512
    d: int = 256
    r: int = 4
    n_layer: int = 4
    n_head: int = 4
    n_rounds: int = 1                 # K：外层连续计算轮数
    mlp_mult: int = 4                 # MLP 隐层 = mlp_mult * d

    ln_eps: float = 1e-5
    rms_eps: float = 1e-6

    # ---- 读出 ----
    gate_init: float = -1.0           # <0 表示按 1 - (k+1)/r 初始化（平滑读出）
    final_norm: bool = False          # 规范 §7 只有 logits = z·W_vocab^T；开这个会多一层 LN（非规范）
    tie_embedding: bool = True        # logits = z @ wte^T

    # ---- 行基与秩一写入 ----
    # 行基初始化标准差。0 会让 r 行在初始化时完全对称（行间梯度也对称），
    # 训练中永远不会分开，等效于 r=1 —— 详见 DESIGN.md「行对称塌缩」。
    # 0 只用于验证「精确退化为广播基线」；实际训练建议 0.02。
    row_base_std: float = 0.02
    write_bias_init: float = 0.0      # a = 1 + ã，ã 初始 0

    # ---- 额外轮次的门控（k>=1）----
    # ---- 上限消融开关（初始化时都严格退化为当前模型）----
    write_mode: str = "rank1"         # "rank1" | "rowproj"（行特定低秩投影）
    write_rank: int = 64
    row_route: bool = False           # True: 学习 beta_ij 代替固定 1/r
    step_mod: bool = False            # U4: 每轮给 Block 的 LN 加时间步调制（初始 0）
    dyn_skip: bool = False            # U5: 每层一个内容相关的软跳过门（初始 = 不跳过）
    chunk_state: bool = False         # U6: 跨 512-token 块传递持久状态 S（初始注入为 0）
    readout_mode: str = "scalar"      # "scalar" | "linear"（每行一个 d x d 矩阵）
    write_once: bool = False          # True = 只有第 0 轮写 token，k>=1 的 λ 强制为 0
    row_bias_init: float = 0.0        # >0 时逐行偏置用 N(0, std) 初始化（打破行对称）
    extra_lam_init: float = 0.0       # λ_k
    extra_eta_init: float = 0.0       # η_k，0 表示额外轮次初始为恒等（no-op）
    extra_gamma_init: float = 0.0     # γ_k
    # 注意：反馈项即使 γ=0 也必须参与前向/反向，否则 γ 永远拿不到梯度、
    # 会一直停在 0（规范要求额外门控「初始为 0 或很小」，正是要靠梯度长出来）。

    # ---- 跨 token 反馈 ----
    feedback_window: int = 3          # 只保留最近 W 跳的反馈梯度；0 = 反馈全部 detach
    feedback_scale_init: float = 1.0  # RowRMSNorm 的逐行尺度 s_i 初值（1.0 或 "row_rms"）

    # ---- 其它 ----
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        assert self.d % self.n_head == 0, "d 必须能被 n_head 整除"
        return self.d // self.n_head

    @property
    def mlp_dim(self) -> int:
        return self.mlp_mult * self.d


# --------------------------------------------------------------------------------------
# 归一化
# --------------------------------------------------------------------------------------
class RowLayerNorm(nn.Module):
    """逐行 LayerNorm：每个位置、每一行各自在 d 维上归一化，行间不共享统计量。

    与 gpt2_matrix_r.py 中的实现一致：归一化本身用 F.layer_norm（autocast 下在 fp32
    计算），再乘逐行 (r, d) 的增益/偏置。
    """

    def __init__(self, r: int, d: int, eps: float = 1e-5):
        super().__init__()
        self.d = d
        self.eps = eps
        self.g = nn.Parameter(torch.ones(r, d))
        self.b = nn.Parameter(torch.zeros(r, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.layer_norm(x, (self.d,), None, None, self.eps)
        return (y * self.g + self.b).to(x.dtype)


class RowRMSNorm(nn.Module):
    """逐行 RMSNorm（只在跨 token 潜状态反馈入口使用）。

        N(H)_(i,:) = s_i · H_(i,:) / sqrt(mean_u H_(i,u)^2 + eps)

    只沿最后一维（每行的 d 维）归一化，不在 r 行之间做任何归一化。
    内部用 fp32 计算，避免 bf16 下均值/开方的精度损失。
    """

    def __init__(self, r: int, d: int, eps: float = 1e-6, init_scale=None):
        super().__init__()
        self.eps = eps
        if init_scale is None:
            init_scale = torch.ones(r)
        self.scale = nn.Parameter(torch.as_tensor(init_scale, dtype=torch.float32).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        shape = (1,) * (x.dim() - 2) + (self.scale.numel(), 1)
        return (y * self.scale.view(*shape)).to(out_dtype)


# --------------------------------------------------------------------------------------
# 多维注意力
# --------------------------------------------------------------------------------------
class MultiDimAttention(nn.Module):
    """r×r 张得分图的多维注意力。

    对每个头 h、目标行 i、源行 j：
        Q_(t,i)^(h) = X_(t,i) W_Q^(h) + b_(Q,i)^(h)        （W_Q 跨行共享，偏置逐行独立）
        K_(s,j)^(h), V_(s,j)^(h) 同理
        A_(t,s,i,j) = Q·K / sqrt(hd) + causal_mask
        P = softmax_s A                                     （严格沿 token 轴 s）
        Y_(t,i,j) = Σ_s P V_(s,j)
    Ȳ_(t,i) = (1/r) Σ_j Y_(t,i,j)，所有头拼接后 W_O + b_(O,i)。

    实现要点：
      * q/k/v 逐行切片后再调 SDPA，并且 contiguous()——否则 SDPA 会退化到 math 后端；
      * r² 个 (i,j) 组合各自一次 SDPA，torch 的 flash 后端不会物化 T×T 矩阵；
      * 训练时 is_causal=True；带 cache 推理时 q 长度为 1、is_causal=False。
    """

    def __init__(self, cfg: MatrixLoopConfig):
        super().__init__()
        self.r = cfg.r
        self.h = cfg.n_head
        self.hd = cfg.head_dim
        self.Wqkv = nn.Linear(cfg.d, 3 * cfg.d, bias=False)
        self.Wo = nn.Linear(cfg.d, cfg.d, bias=False)
        self.bq = nn.Parameter(torch.zeros(cfg.r, cfg.d))
        self.bk = nn.Parameter(torch.zeros(cfg.r, cfg.d))
        self.bv = nn.Parameter(torch.zeros(cfg.r, cfg.d))
        self.bo = nn.Parameter(torch.zeros(cfg.r, cfg.d))

    def forward(
        self,
        x: torch.Tensor,                            # (B, T, r, d)
        cache: Optional["MatrixKVCache"] = None,
        rnd: int = 0,
        layer: int = 0,
        start: int = 0,
        write: bool = False,
        route: Optional[torch.Tensor] = None,       # (r, r) 行路由 logits
    ) -> torch.Tensor:
        B, T, r, d = x.shape
        H, hd = self.h, self.hd

        qkv = self.Wqkv(x)                          # (B, T, r, 3d)
        q, k, v = qkv.split(d, dim=-1)
        q = (q + self.bq).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)   # (B, H, r, T, hd)
        k = (k + self.bk).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
        v = (v + self.bv).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)

        if cache is None:
            ks = [k[:, :, j].contiguous() for j in range(r)]
            vs = [v[:, :, j].contiguous() for j in range(r)]
            causal, attn_mask = True, None
        else:
            if write:
                cache.write(rnd, layer, start, k, v)
            ks, vs = cache.read(rnd, layer, start + T - 1)
            S = start + T
            if T == 1:
                # 单 token 解码：所有缓存 key 都在当前位之前
                causal, attn_mask = False, None
            elif start == 0:
                # 整段预填充：q 与 k 等长，三角掩码正好等价
                causal, attn_mask = True, None
            else:
                # 分段预填充：显式掩码 j <= i + start（等价于因果）
                causal = False
                attn_mask = torch.ones(T, S, dtype=torch.bool,
                                       device=x.device).tril(diagonal=start)

        outs = []
        beta = None
        if route is not None:
            beta = torch.softmax(route, dim=-1)                      # (r, r) 行路由
        for i in range(r):
            qi = q[:, :, i].contiguous()            # (B, H, T, hd)
            acc = None
            for j in range(r):
                o = F.scaled_dot_product_attention(qi, ks[j], vs[j],
                                                   attn_mask=attn_mask,
                                                   is_causal=causal)
                w = (1.0 / r) if beta is None else beta[i, j]
                acc = o * w if acc is None else acc + o * w
            outs.append(acc)

        y = torch.stack(outs, dim=2)                # (B, H, r, T, hd)
        y = y.permute(0, 3, 2, 1, 4).reshape(B, T, r, d)
        return self.Wo(y) + self.bo


# --------------------------------------------------------------------------------------
# MLP
# --------------------------------------------------------------------------------------
class RowBiasMLP(nn.Module):
    """MLP 权重跨行共享，偏置逐行独立（b1_i ∈ R^{4d}，b2_i ∈ R^{d}）。"""

    def __init__(self, cfg: MatrixLoopConfig):
        super().__init__()
        d, m, r = cfg.d, cfg.mlp_dim, cfg.r
        self.W1 = nn.Linear(d, m, bias=False)
        self.W2 = nn.Linear(m, d, bias=False)
        self.b1 = nn.Parameter(torch.zeros(r, m))
        self.b2 = nn.Parameter(torch.zeros(r, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.W1(x) + self.b1)          # 精确 GELU（规范 §5）
        return self.W2(h) + self.b2


# --------------------------------------------------------------------------------------
# Block
# --------------------------------------------------------------------------------------
class MatrixBlock(nn.Module):
    """pre-LN 残差 Block：U = X + MDA(LN1(X))，Y = U + MLP(LN2(U))。"""

    def __init__(self, cfg: MatrixLoopConfig):
        super().__init__()
        self.dropout = float(cfg.dropout)
        self.ln1 = RowLayerNorm(cfg.r, cfg.d, cfg.ln_eps)
        self.attn = MultiDimAttention(cfg)
        self.ln2 = RowLayerNorm(cfg.r, cfg.d, cfg.ln_eps)
        self.mlp = RowBiasMLP(cfg)

    def forward(self, x, cache=None, rnd=0, layer=0, start=0, write=False, route=None,
                mod=None, gate=None):
        y = self._inner(x, cache, rnd, layer, start, write, route, mod)
        if gate is None:
            return y
        delta, w, c = gate
        pool = x.mean(dim=(1, 2))                       # (B, d)
        alpha = 1.0 + delta * torch.tanh((pool * w).sum(-1) + c)   # (B,)
        return x + alpha.view(-1, 1, 1, 1) * (y - x)

    def _inner(self, x, cache, rnd, layer, start, write, route, mod):
        p = self.dropout
        if mod is not None:
            g1, b1, g2, b2 = mod
            h1 = (self.ln1(x) * (1.0 + g1) + b1)
        else:
            h1 = self.ln1(x)
        a = self.attn(h1, cache=cache, rnd=rnd, layer=layer,
                      start=start, write=write, route=route)
        x = x + (F.dropout(a, p, self.training) if p > 0 else a)
        h2 = (self.ln2(x) * (1.0 + g2) + b2) if mod is not None else self.ln2(x)
        m = self.mlp(h2)
        x = x + (F.dropout(m, p, self.training) if p > 0 else m)
        return x


# --------------------------------------------------------------------------------------
# KV cache
# --------------------------------------------------------------------------------------
class MatrixKVCache:
    """按 (轮次 k, 层 l) 分开的 KV cache。

    每一轮都完整跑一遍 L 层 Block，因此每一轮都有自己的 K/V 历史；同一轮内，位置 t
    只能看到 s<=t 的 K/V。容量是标准 Transformer 的 K 倍（再乘 r 行）。
    """

    def __init__(self, cfg: MatrixLoopConfig, batch: int, max_len: int,
                 device=None, dtype=None):
        self.cfg = cfg
        self.batch = batch
        self.max_len = max_len
        self.device = device
        self.dtype = dtype
        self.k: List[List[Optional[torch.Tensor]]] = [
            [None] * cfg.n_layer for _ in range(cfg.n_rounds)]
        self.v: List[List[Optional[torch.Tensor]]] = [
            [None] * cfg.n_layer for _ in range(cfg.n_rounds)]
        self.length = 0

    def _alloc(self, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shape = (self.batch, self.max_len, self.cfg.r, self.cfg.d)
        dev = self.device if self.device is not None else k.device
        dt = self.dtype if self.dtype is not None else k.dtype
        return (torch.zeros(shape, device=dev, dtype=dt),
                torch.zeros(shape, device=dev, dtype=dt))

    def write(self, rnd: int, layer: int, start: int,
              k: torch.Tensor, v: torch.Tensor) -> None:
        # k, v: (B, H, r, T, hd) -> (B, T, r, d)
        B, H, r, T, hd = k.shape
        if self.k[rnd][layer] is None:
            self.k[rnd][layer], self.v[rnd][layer] = self._alloc(k)
        kk = k.permute(0, 3, 2, 1, 4).reshape(B, T, r, H * hd)
        vv = v.permute(0, 3, 2, 1, 4).reshape(B, T, r, H * hd)
        self.k[rnd][layer][:, start:start + T] = kk
        self.v[rnd][layer][:, start:start + T] = vv
        self.length = max(self.length, start + T)

    def read(self, rnd: int, layer: int, end: int):
        """返回 (ks, vs)：长度 r 的列表，每个元素 (B, H, S, hd)，S = end+1。"""
        S = end + 1
        H, hd, r = self.cfg.n_head, self.cfg.head_dim, self.cfg.r
        kk = self.k[rnd][layer][:, :S]
        vv = self.v[rnd][layer][:, :S]
        B = kk.shape[0]
        kk = kk.view(B, S, r, H, hd).permute(0, 3, 2, 1, 4).contiguous()
        vv = vv.view(B, S, r, H, hd).permute(0, 3, 2, 1, 4).contiguous()
        return ([kk[:, :, j].contiguous() for j in range(r)],
                [vv[:, :, j].contiguous() for j in range(r)])

    def memory_bytes(self) -> int:
        n = 0
        for t in self.k:
            for x in t:
                if x is not None:
                    n += x.numel() * x.element_size()
        for t in self.v:
            for x in t:
                if x is not None:
                    n += x.numel() * x.element_size()
        return n


# --------------------------------------------------------------------------------------
# 主模型
# --------------------------------------------------------------------------------------
class MatrixLoopLM(nn.Module):
    def __init__(self, cfg: MatrixLoopConfig):
        super().__init__()
        self.cfg = cfg
        K = cfg.n_rounds
        assert K >= 1

        self.wte = nn.Embedding(cfg.vocab_size, cfg.d)
        self.wpe = nn.Embedding(cfg.block_size, cfg.d)

        # 固定行基与秩一写入系数
        self.row_base = nn.Parameter(torch.zeros(cfg.r, cfg.d))
        self.write_bias = nn.Parameter(torch.full((cfg.r,), float(cfg.write_bias_init)))
        # U1：行特定低秩投影 P_i = I + U_i V_i（V 零初始化 -> 初始严格等于秩一写入）
        if cfg.write_mode == "rowproj":
            self.write_u = nn.Parameter(torch.randn(cfg.r, cfg.d, cfg.write_rank) * 0.02)
            self.write_v = nn.Parameter(torch.zeros(cfg.r, cfg.write_rank, cfg.d))
        # U2：可学习行路由 beta_ij，init 1/r
        if cfg.row_route:
            self.row_beta = nn.Parameter(torch.full((cfg.r, cfg.r), 1.0 / cfg.r))
        # U4：每个循环轮的 LN 调制（零初始化 -> 严格等于原模型）
        if cfg.step_mod:
            for nm in ("step_g1", "step_b1", "step_g2", "step_b2"):
                setattr(self, nm, nn.Parameter(
                    torch.zeros(cfg.n_rounds, cfg.r, cfg.d)))
        # U5：每层软跳过门 alpha = 1 + delta * tanh(w·pool(x) + c)，delta=0 -> 严格等价
        # U6：跨块状态注入系数 psi_i，初始 0 -> 严格等价
        if cfg.chunk_state:
            self.state_psi = nn.Parameter(torch.zeros(cfg.r))
        if cfg.dyn_skip:
            self.skip_delta = nn.Parameter(torch.zeros(cfg.n_layer))
            self.skip_w = nn.Parameter(torch.randn(cfg.n_layer, cfg.d) * 0.02)
            self.skip_c = nn.Parameter(torch.zeros(cfg.n_layer))


        # 跨 token 反馈入口的逐行 RMSNorm；scale 的具体取值在 _init_custom 里设定
        self.feedback_norm = RowRMSNorm(cfg.r, cfg.d, cfg.rms_eps,
                                        init_scale=torch.ones(cfg.r))

        self.blocks = nn.ModuleList([MatrixBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d, eps=cfg.ln_eps) if cfg.final_norm else nn.Identity()
        self.lm_head = None if cfg.tie_embedding else nn.Linear(cfg.d, cfg.vocab_size, bias=False)

        # 只保留最后一轮的词表读出；ω 是残差读出的 r-1 个系数
        self.gates = nn.Parameter(self._default_gates(cfg))
        # U3：完整线性读出 A_i，init = w_i * I（严格等于标量读出）
        if cfg.readout_mode == "linear":
            w0 = self.readout_weights().detach()
            A = torch.zeros(cfg.r, cfg.d, cfg.d)
            for i in range(cfg.r):
                A[i] = torch.eye(cfg.d) * w0[i]
            self.read_A = nn.Parameter(A)

        # 额外轮次（k>=1）的标量门控
        if K > 1:
            self.lam_extra = nn.Parameter(torch.full((K - 1,), float(cfg.extra_lam_init)))
            self.eta_extra = nn.Parameter(torch.full((K - 1,), float(cfg.extra_eta_init)))
            self.gamma_extra = nn.Parameter(torch.full((K - 1,), float(cfg.extra_gamma_init)))

        self.apply(self._init_module)
        self._init_custom()
        self.num_params = sum(p.numel() for p in self.parameters())

    # ---------------- 初始化 ----------------
    @staticmethod
    def _default_gates(cfg: MatrixLoopConfig) -> torch.Tensor:
        if cfg.r <= 1:
            return torch.zeros(0)
        if cfg.gate_init < 0:
            # ω_i = 1 - i/r  ->  展开后每行权重相等 (=1/r)
            return torch.tensor([1.0 - (i + 1) / cfg.r for i in range(cfg.r - 1)])
        return torch.full((cfg.r - 1,), float(cfg.gate_init))

    def _init_module(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _init_custom(self):
        cfg = self.cfg
        nn.init.normal_(self.wpe.weight, mean=0.0, std=0.01)
        if cfg.row_base_std > 0:
            nn.init.normal_(self.row_base, mean=0.0, std=cfg.row_base_std)
        else:
            nn.init.zeros_(self.row_base)

        # 反馈 Norm 的逐行尺度：float，或 "row_rms"（取行基各行的 RMS）
        s = cfg.feedback_scale_init
        with torch.no_grad():
            if isinstance(s, str):
                if s != "row_rms":
                    raise ValueError(f"不支持的 feedback_scale_init={s!r}")
                self.feedback_norm.scale.copy_(
                    (self.row_base.norm(dim=-1) / math.sqrt(cfg.d)).clamp_min(1e-2))
            else:
                self.feedback_norm.scale.fill_(float(s))

        # 逐行偏置随机初始化（可选：打破 r 行的完全对称）
        if cfg.row_bias_init > 0:
            for m in self.modules():
                if isinstance(m, MatrixBlock):
                    nn.init.normal_(m.attn.bq, mean=0.0, std=cfg.row_bias_init)
                    nn.init.normal_(m.attn.bk, mean=0.0, std=cfg.row_bias_init)
                    nn.init.normal_(m.attn.bv, mean=0.0, std=cfg.row_bias_init)
                    nn.init.normal_(m.attn.bo, mean=0.0, std=cfg.row_bias_init)
                    nn.init.normal_(m.mlp.b1, mean=0.0, std=cfg.row_bias_init)
                    nn.init.normal_(m.mlp.b2, mean=0.0, std=cfg.row_bias_init)

        # 残差输出投影按 1/sqrt(2L) 缩放，和 GPT-2 的初始化一致
        scaled = 0.02 / math.sqrt(2 * max(1, cfg.n_layer))
        for name, p in self.named_parameters():
            if name.endswith("Wo.weight") or name.endswith("W2.weight"):
                nn.init.normal_(p, mean=0.0, std=scaled)

    # ---------------- 基本量 ----------------
    def write_coef(self) -> torch.Tensor:
        """a = 1 + ã，形状 (r,)。不做 softmax。"""
        return 1.0 + self.write_bias

    def readout_weights(self) -> torch.Tensor:
        """把残差读出展开成逐行权重 w（Σ w_i = 1）。

        z = H_0 + Σ_{i>=1} ω_i (H_i - H_(i-1)) = Σ_i w_i H_i
        w_0 = 1-ω_1, w_i = ω_i-ω_{i+1}, w_{r-1} = ω_{r-1}
        """
        r = self.cfg.r
        if r == 1:
            return torch.ones(1, device=self.gates.device, dtype=self.gates.dtype)
        g = self.gates
        ws = [1.0 - g[0]]
        for i in range(1, r - 1):
            ws.append(g[i - 1] - g[i])
        ws.append(g[r - 2])
        return torch.stack(ws)          # 可导，能直接接进 loss

    def readout(self, H: torch.Tensor) -> torch.Tensor:
        """残差读出：H (..., r, d) -> z (..., d)。"""
        r = self.cfg.r
        if self.cfg.readout_mode == "linear":
            # z = Σ_i H_i A_i^T（A_i 初始化 = w_i I，严格等于标量读出）
            z = torch.einsum("...rd,rde->...e", H, self.read_A)
            return z
        z = H[..., 0, :]
        if r == 1:
            return z
        g = self.gates
        for i in range(1, r):
            z = z + g[i - 1] * (H[..., i, :] - H[..., i - 1, :])
        return z

    # ---------------- 位移工具 ----------------
    @staticmethod
    def _shift(x: torch.Tensor) -> torch.Tensor:
        """沿 token 轴右移一位，位置 0 用 0 填充：返回 [0, x_0, ..., x_{T-2}]。"""
        return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)

    @staticmethod
    def _shift_depth(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(x[:1]), x[:-1]], dim=0)

    def _run_blocks(self, x, cache=None, rnd=0, start=0, write=False):
        route = self.row_beta if self.cfg.row_route else None
        mod = None
        if self.cfg.step_mod:
            mod = (self.step_g1[rnd], self.step_b1[rnd],
                   self.step_g2[rnd], self.step_b2[rnd])
        for i, blk in enumerate(self.blocks):
            gate = None
            if self.cfg.dyn_skip:
                gate = (self.skip_delta[i], self.skip_w[i], self.skip_c[i])
            x = blk(x, cache=cache, rnd=rnd, layer=i, start=start, write=write,
                    route=route, mod=mod, gate=gate)
        return x

    def loop_gates(self, k: int):
        """返回第 k 轮的 (λ_k, η_k, γ_k)。第一轮固定为 (1, 1, 0)。"""
        if k == 0:
            device = self.row_base.device
            one = torch.ones((), device=device, dtype=self.row_base.dtype)
            zero = torch.zeros((), device=device, dtype=self.row_base.dtype)
            return one, one, zero
        return (self.lam_extra[k - 1], self.eta_extra[k - 1], self.gamma_extra[k - 1])

    # ---------------- 前向 ----------------
    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        cache: Optional[MatrixKVCache] = None,
        start: int = 0,
        state: Optional[torch.Tensor] = None,
        feedback_window: Optional[int] = None,
        return_states: bool = False,
        return_stats: bool = False,
        loss_reduction: str = "mean",
    ):
        cfg = self.cfg
        B, T = idx.shape
        assert T + start <= cfg.block_size, "序列超出 block_size"
        if cache is not None and start > 0 and T > 1:
            # 分段预填充会丢掉上一段末尾的跨 token 反馈状态（K>1 时结果会静默错误）
            raise NotImplementedError(
                "分段预填充请逐 token 调用 _step；整段预填充请一次传完整 prompt")

        W = cfg.feedback_window if feedback_window is None else int(feedback_window)

        pos = torch.arange(start, start + T, device=idx.device)
        h = self.wte(idx) + self.wpe(pos).unsqueeze(0)            # (B, T, d)
        if cfg.write_mode == "rowproj":
            hv = torch.einsum("btd,rmd->btrm", h, self.write_v)      # (B,T,r,rank)
            corr = torch.einsum("btrm,rdm->btrd", hv, self.write_u)  # (B,T,r,d)
            write = torch.einsum("r,btrd->btrd", self.write_coef(),
                                 h.unsqueeze(2) + corr)
        else:
            write = torch.einsum("r,btd->btrd", self.write_coef(), h)

        H = self.row_base.view(1, 1, cfg.r, cfg.d).expand(B, T, cfg.r, cfg.d)
        depth = torch.zeros(T, dtype=torch.long, device=idx.device)  # 每位置反馈链长度

        states = [] if return_states else None
        for k in range(cfg.n_rounds):
            lam, eta, gam = self.loop_gates(k)

            if cfg.write_once and k > 0:
                lam = lam * 0.0
            U = H + lam * write
            if state is not None and cfg.chunk_state and k == 0:
                U = U + self.state_psi.view(1, 1, -1, 1) * state.unsqueeze(1)

            # 跨 token 潜状态反馈：位置 t 读位置 t-1 在上一轮的状态
            # 反馈链只在 k>=1 的轮次上推进（第 0 轮没有反馈，不算一跳）；
            # 推进与 γ 是否为 0 无关，避免训练中 γ 穿过 0 时 W 的语义漂移。
            if k > 0:
                nd = self._shift_depth(depth) + 1
                depth = nd
                prev = self.feedback_norm(self._shift(H))
                if self.training and k > W:
                    # 链长 nd_t = min(k, t)；k>W 时只有 t<=W 的位置还允许回传
                    allow = (torch.arange(T, device=idx.device) <= W)
                    prev = torch.where(allow.view(1, T, 1, 1), prev, prev.detach())
                U = U + gam * prev

            Fout = self._run_blocks(U, cache=cache, rnd=k, start=start,
                                    write=cache is not None)
            H = U + eta * (Fout - U)
            if return_states:
                states.append(H)

        z = self.readout(H)                                        # (B, T, d)
        z = self.ln_f(z)
        logits = F.linear(z, self.wte.weight) if cfg.tie_embedding else self.lm_head(z)

        out = {"logits": logits, "H": H}
        if cfg.chunk_state:
            out["state"] = H.mean(dim=1)          # (B, r, d) 作为下一块的持久状态
        if states is not None:
            out["states"] = states
        if targets is not None:
            out["loss"] = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                ignore_index=-100, reduction=loss_reduction)
        if return_stats:
            out["stats"] = matrix_stats(H)
        if cache is not None:
            out["cache_len"] = cache.length
        return out

    # ---------------- 推理 ----------------
    def _step(self, tok: torch.Tensor, pos: int,
              prev_states: List[torch.Tensor],
              cache: MatrixKVCache):
        """单 token 一步：tok (B,) int64，pos 是它在序列里的绝对位置。"""
        cfg = self.cfg
        B = tok.shape[0]
        h = self.wte(tok) + self.wpe(torch.tensor([pos], device=tok.device))  # (B, d)
        write = torch.einsum("r,bd->brd", self.write_coef(), h)               # (B, r, d)

        cur: List[torch.Tensor] = []
        for k in range(cfg.n_rounds):
            lam, eta, gam = self.loop_gates(k)
            if k == 0:
                U = self.row_base.unsqueeze(0) + lam * write
            else:
                U = cur[k - 1] + lam * write
                U = U + gam * self.feedback_norm(prev_states[k - 1].unsqueeze(1)).squeeze(1)
            Fout = self._run_blocks(U.unsqueeze(1), cache=cache, rnd=k,
                                    start=pos, write=True)
            cur.append(U + eta * (Fout[:, 0] - U))

        H = cur[-1]                                       # (B, r, d) —— 只用最后一轮的状态
        z = self.readout(H.unsqueeze(1))[:, 0]
        z = self.ln_f(z)
        logits = F.linear(z, self.wte.weight) if self.cfg.tie_embedding else self.lm_head(z)
        return logits, cur

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 32,
                 temperature: float = 1.0, top_k: Optional[int] = None,
                 eos_id: Optional[int] = None):
        """贪心/采样生成。先并行预填充 prompt，再逐 token 走 cache 步进。

        返回 (out_idx, cache)，out_idx 含 prompt。
        """
        was_training = self.training
        self.eval()
        cfg = self.cfg
        B, T0 = idx.shape
        assert T0 + max_new_tokens <= cfg.block_size
        cache = MatrixKVCache(cfg, B, T0 + max_new_tokens,
                              device=idx.device, dtype=self.wte.weight.dtype)

        out = self.forward(idx, cache=cache, start=0, return_states=True)
        logits = out["logits"][:, -1]
        prev_states = [out["states"][k][:, -1] for k in range(cfg.n_rounds)]

        outs = [idx]
        for step in range(max_new_tokens):
            nxt = self._sample(logits, temperature, top_k)        # (B,)
            outs.append(nxt.unsqueeze(1))
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
            logits, prev_states = self._step(nxt, T0 + step, prev_states, cache)

        self.train(was_training)
        return torch.cat(outs, dim=1), cache

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k: Optional[int]):
        if temperature <= 0:
            return logits.argmax(dim=-1)
        logits = logits / temperature
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(1)

    # ---------------- 报表 ----------------
    def param_breakdown(self) -> dict:
        groups = {
            "wte": self.wte.weight.numel(),
            "wpe": self.wpe.weight.numel(),
            "row_base": self.row_base.numel(),
            "write_coef": self.write_bias.numel(),
            "feedback_norm": sum(p.numel() for p in self.feedback_norm.parameters()),
            "blocks": sum(p.numel() for b in self.blocks for p in b.parameters()),
            "ln_f": sum(p.numel() for p in self.ln_f.parameters())
            if not isinstance(self.ln_f, nn.Identity) else 0,
            "readout_gates": self.gates.numel(),
            "loop_gates": (self.lam_extra.numel() + self.eta_extra.numel()
                           + self.gamma_extra.numel()) if self.cfg.n_rounds > 1 else 0,
            "lm_head": 0 if self.lm_head is None else sum(p.numel() for p in self.lm_head.parameters()),
        }
        groups["total"] = sum(p.numel() for p in self.parameters())
        return groups

    def extra_repr(self) -> str:
        c = self.cfg
        return (f"V={c.vocab_size} d={c.d} r={c.r} L={c.n_layer} H={c.n_head} "
                f"K={c.n_rounds} mlp={c.mlp_dim} params={self.num_params/1e6:.3f}M")


# --------------------------------------------------------------------------------------
# 诊断工具
# --------------------------------------------------------------------------------------
@torch.no_grad()
def matrix_stats(H: torch.Tensor) -> dict:
    """H: (B, T, r, d) -> 主干状态范数 / 行间余弦 / 行有效秩。"""
    B, T, r, d = H.shape
    rn = H.norm(dim=-1)                                   # (B, T, r)
    hn = F.normalize(H.float(), dim=-1)
    cos = torch.einsum("btrd,btsd->btrs", hn, hn)         # (B, T, r, r)
    if r > 1:
        off = (cos.sum((-1, -2)) - r) / (r * (r - 1))
    else:
        off = torch.zeros((), device=H.device)
    s = torch.linalg.svdvals(H.float())                   # (B, T, r)
    p = s.pow(2) / s.pow(2).sum(-1, keepdim=True).clamp_min(1e-12)
    erank = torch.exp(-(p * p.clamp_min(1e-12).log()).sum(-1))   # (B, T)
    return {
        "row_norm_mean": rn.mean(),
        "row_norm_max": rn.max(),
        "row_norm_std_across_rows": rn.std(dim=-1).mean() if r > 1 else torch.zeros((), device=H.device),
        "row_cos_offdiag": off.mean(),
        "effective_rank": erank.mean(),
        "row_norm_by_pos": rn.mean(dim=(0, 2)),           # (T,)
        "effective_rank_by_pos": erank.mean(dim=0),       # (T,)
    }
