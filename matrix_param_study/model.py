# -*- coding: utf-8 -*-
"""
矩阵参数 GPT：把标准 GPT 的每个标量参数 w 换成 2x2 矩阵 W，用 det(W) 变回标量。

规则（与实验设计一一对应）：
  1) 词嵌入 / 位置嵌入：E[v,d] 是 2x2 矩阵，查表时取 det -> 标量向量。
  2) QKV、输出投影、MLP 的 fc/proj：权重 W[o,i] 是 2x2，前向时取 det(W) 再做普通 matmul。
  3) LayerNorm 的 gain：每个通道一个 2x2，取 det 作为 gain（初始 det≈1）。
  4) 读出（tied embedding）：logit[v] = det( sum_d h[d] * E[v,d] )，
     即先把 d 个 2x2 矩阵加权求和（仍是 2x2），最后取行列式成标量，再做正常 softmax。
  5) 中间所有非线性（GELU、softmax、LayerNorm）都在标量上计算。

参数初始化（matrix 模式）：
  - 默认 "iid"：四个元素 iid N(0, s^2)，s 由目标 det 标准差反解（Var(det)=2 s^4），
    使初始有效权重 det(W) 的标准差等于 init_std（默认 0.02，与 nanoGPT 一致）。
  - 可选 "schur"：W = [[w, e1], [e2, 1]]，det = w - e1*e2 ≈ w，初始时与标量基线同分布，
    更稳、更利于做「只改参数化」的对照；但矩阵结构带有先验。

标量模式（matrix=False）完全走 nn.Linear / nn.Embedding，用于复现基线。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- 2x2 determinant
def det2(w: torch.Tensor) -> torch.Tensor:
    """w: (..., 2, 2) -> (...)，逐 2x2 块求行列式（手写，比 torch.linalg.det 快且省显存）。"""
    return w[..., 0, 0] * w[..., 1, 1] - w[..., 0, 1] * w[..., 1, 0]


def _entry_std_from_det_std(det_std: float) -> float:
    """iid N(0, s^2) 的 2x2 矩阵：det = ad - bc，Var(det) = 2 s^4，故 s = sqrt(det_std / sqrt(2))。"""
    return math.sqrt(max(float(det_std), 0.0) / math.sqrt(2.0))


class MatrixLinear(nn.Module):
    """标量权重 w[o,i] 被存成 W[o,i,:,:]（2x2），前向用 det(W) 参与普通线性层计算。"""

    def __init__(self, in_features: int, out_features: int, det_std: float = 0.02,
                 bias: bool = False, init: str = "iid"):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.det_std = float(det_std)
        self.init = init
        self.weight = nn.Parameter(torch.empty(out_features, in_features, 2, 2))
        if bias:
            # 注意：bias 仍是标量参数（nanoGPT 的 shakespeare 配方 bias=False，不会触发）
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            if self.init == "iid":
                self.weight.normal_(0.0, _entry_std_from_det_std(self.det_std))
            elif self.init == "schur":
                self.weight.normal_(0.0, 0.01)
                self.weight[..., 0, 0].normal_(0.0, self.det_std)
                self.weight[..., 1, 1].fill_(1.0)
            else:
                raise ValueError("unknown init: %r" % (self.init,))

    def effective_weight(self) -> torch.Tensor:
        return det2(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)

    def extra_repr(self) -> str:
        return "in_features=%d, out_features=%d, matrix=2x2, init=%s, det_std=%g" % (
            self.in_features, self.out_features, self.init, self.det_std)


class MatrixEmbedding(nn.Module):
    """查表：E[num, dim] 的每个元素是 2x2，查表后取 det -> [.., dim] 标量向量。

    注意：嵌入矩阵同时是读出头，读出用的是未取 det 的原始 2x2。若这里用 "schur"
    （[[w,e],[e,1]]），LN 之后 sum_d h[d] ≈ 0 会让读出矩阵的第二行≈0、初始 logits≈0。
    因此嵌入层固定用 iid 初始化；"schur" 只作用于线性层。
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, det_std: float = 0.02):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.det_std = float(det_std)
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, 2, 2))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.normal_(0.0, _entry_std_from_det_std(self.det_std))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return F.embedding(idx, det2(self.weight))


class MatrixLayerNorm(nn.Module):
    """LayerNorm 的 gain 也变成 2x2：gain[d] = det(W[d])，初始 det ≈ 1。"""

    def __init__(self, ndim: int, eps: float = 1e-5, jitter: float = 0.01):
        super().__init__()
        self.ndim = int(ndim)
        self.eps = float(eps)
        self.jitter = float(jitter)
        self.weight = nn.Parameter(torch.empty(ndim, 2, 2))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.normal_(0.0, self.jitter)
            self.weight[:, 0, 0].add_(1.0)
            self.weight[:, 1, 1].add_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.size(-1),), det2(self.weight), None, self.eps)


# ---------------------------------------------------------------- factories
def make_linear(cfg, in_features: int, out_features: int, std: float) -> nn.Module:
    if cfg.matrix:
        return MatrixLinear(in_features, out_features, det_std=std,
                            bias=cfg.bias, init=cfg.init)
    lin = nn.Linear(in_features, out_features, bias=cfg.bias)
    nn.init.normal_(lin.weight, mean=0.0, std=std)
    if cfg.bias:
        nn.init.zeros_(lin.bias)
    return lin


def make_embedding(cfg, num_embeddings: int, embedding_dim: int, std: float) -> nn.Module:
    if cfg.matrix:
        return MatrixEmbedding(num_embeddings, embedding_dim, det_std=std)
    emb = nn.Embedding(num_embeddings, embedding_dim)
    nn.init.normal_(emb.weight, mean=0.0, std=std)
    return emb


def make_ln(cfg, ndim: int) -> nn.Module:
    if cfg.matrix:
        return MatrixLayerNorm(ndim)
    return nn.LayerNorm(ndim, bias=False)


# ---------------------------------------------------------------- modules
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.resid_std = cfg.init_std / math.sqrt(2.0 * cfg.n_layer)
        self.c_attn = make_linear(cfg, cfg.n_embd, 3 * cfg.n_embd, cfg.init_std)
        self.c_proj = make_linear(cfg, cfg.n_embd, cfg.n_embd, self.resid_std)
        self.attn_dropout = float(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        resid_std = cfg.init_std / math.sqrt(2.0 * cfg.n_layer)
        self.c_fc = make_linear(cfg, cfg.n_embd, 4 * cfg.n_embd, cfg.init_std)
        self.c_proj = make_linear(cfg, 4 * cfg.n_embd, cfg.n_embd, resid_std)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.gelu(x, approximate="tanh")
        return self.dropout(self.c_proj(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = make_ln(cfg, cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = make_ln(cfg, cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPTConfig:
    def __init__(self, block_size=256, vocab_size=65, n_layer=4, n_head=4, n_embd=128,
                 dropout=0.0, bias=False, matrix=True, init="iid", init_std=0.02,
                 readout_scale="sqrt_d"):
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        self.bias = bias
        self.matrix = matrix
        self.init = init
        self.init_std = init_std
        self.readout_scale = readout_scale


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.readout_scale in ("sqrt_d", "none")
        self.cfg = cfg
        self.block_size = cfg.block_size
        self.tok_emb = make_embedding(cfg, cfg.vocab_size, cfg.n_embd, cfg.init_std)
        self.pos_emb = make_embedding(cfg, cfg.block_size, cfg.n_embd, cfg.init_std)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = make_ln(cfg, cfg.n_embd)

    # ---- readout -----------------------------------------------------------
    def _readout_logits(self, h: torch.Tensor) -> torch.Tensor:
        """logit[b,t,v] = det( sum_d h[b,t,d] * E[v,d,:,:] )，再（可选）除以 sqrt(d)。"""
        E = self.tok_emb.weight  # [V, d, 2, 2]
        # 等价于一次 [B*T, d] x [d, V*4] 的 GEMM，V 很小（65），开销可忽略
        m = torch.einsum("btd,vdij->btvij", h, E)
        logits = det2(m)  # [B, T, V]
        if self.cfg.readout_scale == "sqrt_d":
            logits = logits / math.sqrt(h.size(-1))
        return logits

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.size()
        assert T <= self.block_size, "sequence length %d > block_size %d" % (T, self.block_size)
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        if self.cfg.matrix:
            logits = self._readout_logits(x)
        else:
            logits = F.linear(x, self.tok_emb.weight)  # tied head
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-1)
        return logits, loss

    # ---- misc --------------------------------------------------------------
    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel() + self.pos_emb.weight.numel()
        return n

    @torch.no_grad()
    def effective_weight_stats(self, max_items: int = 5):
        """调试：打印若干层 det(W) 的统计量（初始时应接近 init_std）。"""
        out = {}
        for name, mod in self.named_modules():
            if isinstance(mod, (MatrixLinear,)):
                w = mod.effective_weight().detach()
                out[name] = (w.mean().item(), w.std().item(), w.min().item(), w.max().item())
        return out
