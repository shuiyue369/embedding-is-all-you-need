# -*- coding: utf-8 -*-
"""Model implementations for the MiniMind 200M-token comparison.

Five formal arms: baseline, d8, d16, d8_iso_param (staged repeats [2,2,6,2])
and d8_deep24 (staged repeats [1,1,1,21]).  The core SemanticConvBlock is
unchanged; only the width/repeat schedule is parameterised.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_TYPES = (
    "transformer_baseline",
    "semantic_conv_d8",
    "semantic_conv_d16",
    "semantic_conv_d8_iso_param",
    "semantic_conv_d8_deep24",
    "semantic_conv_d8_gradual8",
    "semantic_conv_d8_multichannel",
    "semantic_conv_d8_multichannel_minimal",
    "conv_compression_transformer",
    "conv_compress_transformer",
    "conv_compress_transformer12",
    "mlp_compress_transformer",
)
MINIMAL_TYPES = ("semantic_conv_d8_multichannel_minimal",)
MULTICHANNEL_TYPES = ("semantic_conv_d8_multichannel",)
CCT_TYPES = ("conv_compression_transformer",)
CC_TYPES = ("conv_compress_transformer",)
CC12_TYPES = ("conv_compress_transformer12",)
MLP_TYPES = ("mlp_compress_transformer",)
PYRAMID_TYPES = tuple(t for t in MODEL_TYPES[1:] if t not in MINIMAL_TYPES and t not in CCT_TYPES and t not in CC_TYPES and t not in CC12_TYPES and t not in MLP_TYPES)
STAGED_REPEATS = {
    "semantic_conv_d8_iso_param": (2, 2, 6, 2),
    "semantic_conv_d8_deep24": (1, 1, 1, 21),
    "semantic_conv_d8_gradual8": (2, 2, 2, 2),
}


def ffn_hidden(w: int) -> int:
    """round((8/3) * w) to the nearest multiple of 64, minimum 64."""
    return max(64, int(math.floor((8.0 / 3.0) * w / 64.0 + 0.5)) * 64)


def num_heads_for(w: int, head_dim: int = 64) -> int:
    if w % head_dim != 0:
        raise ValueError(f"width {w} is not divisible by head_dim {head_dim}")
    return w // head_dim


@dataclass
class ModelConfig:
    model_type: str
    vocab_size: int
    d_model: int = 1024
    num_layers: int = 12
    context_length: int = 1024
    head_dim: int = 64
    rope_theta: float = 10000.0
    bottleneck: Optional[int] = None
    conv_kernel_size: int = 3
    stage_repeats: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        if self.model_type not in MODEL_TYPES:
            raise ValueError(f"unknown model_type {self.model_type}")
        if self.model_type in MINIMAL_TYPES:
            self.conv_kernel_size = 2
        if self.model_type in CCT_TYPES:
            if self.d_model != 1024:
                raise ValueError("CCT requires d_model=1024")
            if self.num_layers != 12:
                raise ValueError("CCT requires 12 layers")
            if self.bottleneck is None:
                self.bottleneck = 128
            if self.bottleneck != 128:
                raise ValueError("CCT requires bottleneck=128")
        if self.model_type in CC_TYPES:
            if self.d_model != 1024:
                raise ValueError("CC requires d_model=1024")
            if self.num_layers != 8:
                raise ValueError("CC requires 8 layers")
            if self.bottleneck is None:
                self.bottleneck = 512
            if self.bottleneck != 512:
                raise ValueError("CC requires bottleneck=512")
        if self.model_type in CC12_TYPES:
            if self.d_model != 1024:
                raise ValueError("CC12 requires d_model=1024")
            if self.num_layers != 12:
                raise ValueError("CC12 requires 12 layers")
            if self.bottleneck is None:
                self.bottleneck = 256
            if self.bottleneck != 256:
                raise ValueError("CC12 requires bottleneck=256")
        if self.model_type in MLP_TYPES:
            if self.d_model != 1024:
                raise ValueError("MLP-compress requires d_model=1024")
            if self.num_layers != 8:
                raise ValueError("MLP-compress requires 8 layers")
            if self.bottleneck is None:
                self.bottleneck = 512
            if self.bottleneck != 512:
                raise ValueError("MLP-compress requires bottleneck=512")
        if self.d_model % self.head_dim != 0:
            raise ValueError("d_model must be divisible by head_dim")
        if (self.model_type in CCT_TYPES or self.model_type in CC_TYPES
                or self.model_type in CC12_TYPES or self.model_type in MLP_TYPES):
            pass
        elif self.model_type in ("semantic_conv_d8", "semantic_conv_d8_iso_param",
                                 "semantic_conv_d8_deep24", "semantic_conv_d8_gradual8",
                                 "semantic_conv_d8_multichannel",
                                 "semantic_conv_d8_multichannel_minimal"):
            expected = self.d_model // 8
            if self.bottleneck is None:
                self.bottleneck = expected
            if self.bottleneck != expected:
                raise ValueError(f"d8-family requires bottleneck={expected}, got {self.bottleneck}")
        elif self.model_type == "semantic_conv_d16":
            expected = self.d_model // 16
            if self.bottleneck is None:
                self.bottleneck = expected
            if self.bottleneck != expected:
                raise ValueError(f"d16 requires bottleneck={expected}, got {self.bottleneck}")
        else:
            self.bottleneck = self.d_model
        if self.bottleneck is None or self.bottleneck < 1:
            raise ValueError("invalid bottleneck")
        if self.model_type in STAGED_REPEATS:
            if self.stage_repeats is None:
                self.stage_repeats = STAGED_REPEATS[self.model_type]
            if tuple(self.stage_repeats) != STAGED_REPEATS[self.model_type]:
                raise ValueError(
                    f"{self.model_type} requires stage_repeats={STAGED_REPEATS[self.model_type]}, "
                    f"got {self.stage_repeats}"
                )
            if len(self.stage_repeats) != 4:
                raise ValueError("stage_repeats must have four stages")
            if sum(self.stage_repeats) != self.num_layers:
                raise ValueError(
                    f"num_layers={self.num_layers} != sum(stage_repeats)={sum(self.stage_repeats)}"
                )
        elif self.stage_repeats is not None:
            raise ValueError("stage_repeats is only valid for staged model types")

    def width_plan(self) -> Dict[str, List[int]]:
        if (self.model_type in CC_TYPES or self.model_type in CC12_TYPES
                or self.model_type in MLP_TYPES):
            ins = [1024 - 64 * i for i in range(self.num_layers)]
            outs = [d - 64 for d in ins]
            return {
                "d_in": ins,
                "d_conv": list(ins),
                "d_out": outs,
                "m": [d // 64 for d in ins],
                "conv_channels": [d - 64 for d in ins],
                "readout_width": outs[-1],
            }
        if self.model_type in CCT_TYPES:
            widths = [1024] * 4 + [512] * 4 + [256] * 4
            return {
                "d_in": widths,
                "d_conv": widths,
                "d_out": widths,
                "m": [16] * 12,
                "conv_channels": widths,
                "readout_width": 128,
            }
        if self.model_type == "transformer_baseline":
            d = [self.d_model] * self.num_layers
            return {
                "d_in": d,
                "d_conv": list(d),
                "d_out": list(d),
                "m": [1] * self.num_layers,
                "conv_channels": list(d),
                "readout_width": self.d_model,
            }
        b = int(self.bottleneck)
        ins: List[int] = []
        outs: List[int] = []
        if self.stage_repeats is not None:
            stage_widths = [self.d_model, self.d_model // 2, self.d_model // 4, b]
            if any(w < b for w in stage_widths):
                raise ValueError("stage width below bottleneck")
            for si, (width, repeats) in enumerate(zip(stage_widths, self.stage_repeats)):
                for j in range(repeats):
                    ins.append(width)
                    if si < len(stage_widths) - 1 and j == repeats - 1:
                        outs.append(stage_widths[si + 1])
                    else:
                        outs.append(width)
        else:
            d = self.d_model
            for _ in range(self.num_layers):
                ins.append(d)
                d = max(d // 2, b)
                outs.append(d)
        if outs[-1] != b:
            raise ValueError(
                f"pyramid schedule ends at {outs[-1]}, not b={b}; check the schedule"
            )
        if self.model_type in MULTICHANNEL_TYPES:
            m = []
            for d in ins:
                if self.d_model % d != 0:
                    raise ValueError(f"d_model={self.d_model} is not divisible by d={d}")
                m.append(self.d_model // d)
            conv_channels = [d * x for d, x in zip(ins, m)]
            if any(c != self.d_model for c in conv_channels):
                raise ValueError(f"multichannel conv widths must all be {self.d_model}: {conv_channels}")
        else:
            m = [1] * len(ins)
            conv_channels = list(ins)
        if self.model_type in MINIMAL_TYPES:
            d_conv = [self.d_model] * len(ins)
            m = []
            for d in ins:
                if self.d_model % d != 0:
                    raise ValueError(f"d_model={self.d_model} is not divisible by d={d}")
                m.append(self.d_model // d)
            conv_channels = [d * x for d, x in zip(ins, m)]
            if any(c != self.d_model for c in conv_channels):
                raise ValueError(f"minimal conv widths must all be {self.d_model}: {conv_channels}")
        else:
            d_conv = [2 * x for x in ins]
        return {
            "d_in": ins,
            "d_conv": d_conv,
            "d_out": outs,
            "m": m,
            "conv_channels": conv_channels,
            "readout_width": b,
        }

    def expected_schedule(self) -> Tuple[List[int], List[int]]:
        """Literal schedules required by the experiment specification."""
        if self.model_type == "semantic_conv_d8":
            return (
                [1024, 512, 256, 128, 128, 128, 128, 128, 128, 128, 128, 128],
                [512, 256, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            )
        if self.model_type == "semantic_conv_d16":
            return (
                [1024, 512, 256, 128, 64, 64, 64, 64, 64, 64, 64, 64],
                [512, 256, 128, 64, 64, 64, 64, 64, 64, 64, 64, 64],
            )
        if self.model_type == "semantic_conv_d8_iso_param":
            return (
                [1024, 1024, 512, 512, 256, 256, 256, 256, 256, 256, 128, 128],
                [1024, 512, 512, 256, 256, 256, 256, 256, 256, 128, 128, 128],
            )
        if self.model_type == "semantic_conv_d8_deep24":
            return (
                [1024, 512, 256] + [128] * 21,
                [512, 256, 128] + [128] * 21,
            )
        if self.model_type == "semantic_conv_d8_gradual8":
            return (
                [1024, 1024, 512, 512, 256, 256, 128, 128],
                [1024, 512, 512, 256, 256, 128, 128, 128],
            )
        if self.model_type in ("semantic_conv_d8_multichannel", "semantic_conv_d8_multichannel_minimal"):
            return (
                [1024, 512, 256, 128, 128, 128, 128, 128, 128, 128, 128, 128],
                [512, 256, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            )
        if self.model_type in CCT_TYPES:
            widths = [1024] * 4 + [512] * 4 + [256] * 4
            return widths, widths
        if (self.model_type in CC_TYPES or self.model_type in CC12_TYPES
                or self.model_type in MLP_TYPES):
            ins = [1024 - 64 * i for i in range(self.num_layers)]
            return ins, [d - 64 for d in ins]
        return ([self.d_model] * self.num_layers, [self.d_model] * self.num_layers)

    def expected_multipliers(self) -> List[int]:
        if (self.model_type in CC_TYPES or self.model_type in CC12_TYPES
                or self.model_type in MLP_TYPES):
            return [d // 64 for d in self.width_plan()["d_in"]]
        if self.model_type in CCT_TYPES:
            return [16] * 12
        if self.model_type in ("semantic_conv_d8_multichannel",
                               "semantic_conv_d8_multichannel_minimal"):
            return [1, 2, 4] + [8] * 9
        return [1] * self.num_layers


def mac_per_sequence(cfg: ModelConfig) -> Dict[str, object]:
    """Analytical forward MAC estimate for one 1024-token sequence.

    baseline block: 4*L*d^2 + 2*L^2*d + 3*L*d*ffn_hidden(d)
    pyramid block : L*k*d + L*d*D + 4*L*D^2 + 2*L^2*D
                    + 3*L*D*ffn_hidden(D) + L*D*d_out
                    + (L*d*d_out if d_out != d else 0)
    head: L*vocab*readout_width
    Ignores RMSNorm, RoPE, softmax, GELU/silu elementwise terms and bias adds.
    """
    plan = cfg.width_plan()
    L = cfg.context_length
    rows: List[Dict[str, int]] = []
    total = 0
    if cfg.model_type == "transformer_baseline":
        for d in plan["d_in"]:
            h = ffn_hidden(d)
            attn = 4 * L * d * d + 2 * L * L * d
            ffn = 3 * L * d * h
            block = attn + ffn
            rows.append({"d_in": d, "d_conv": d, "d_out": d, "m": 1,
                         "conv_channels": d, "ffn": h,
                         "attention": attn, "ffn_macs": ffn, "total": block})
            total += block
    elif cfg.model_type in MINIMAL_TYPES:
        for d, D, d_out, m in zip(plan["d_in"], plan["d_conv"], plan["d_out"], plan["m"]):
            h = ffn_hidden(D)
            conv_in = d * m
            conv = L * cfg.conv_kernel_size * conv_in
            attn = 4 * L * D * D + 2 * L * L * D
            ffn = 3 * L * D * h
            out_proj = L * D * d_out
            res_proj = L * d * d_out if d != d_out else 0
            block = conv + attn + ffn + out_proj + res_proj
            rows.append({"d_in": d, "d_conv": D, "d_out": d_out, "m": m,
                         "conv_channels": conv_in, "ffn": h,
                         "conv": conv, "attention": attn, "ffn_macs": ffn,
                         "out_proj": out_proj, "res_proj": res_proj, "total": block})
            total += block
    elif (cfg.model_type in CC_TYPES or cfg.model_type in CC12_TYPES
          or cfg.model_type in MLP_TYPES):
        for i, d in enumerate(plan["d_in"]):
            d_out = plan["d_out"][i]
            conv_w = d - 64
            if cfg.model_type in MLP_TYPES:
                conv, conv_proj = 0, 0
            else:
                conv = L * 65 * conv_w
                conv_proj = L * conv_w * d
            attn = 4 * L * d * d + 2 * L * L * d
            shrink = L * d * d_out
            block = conv + conv_proj + attn + shrink
            rows.append({"d_in": d, "d_conv": d, "d_out": d_out, "m": d // 64,
                         "conv_channels": conv_w, "ffn": 0, "conv": conv,
                         "attention": attn, "ffn_macs": 0,
                         "out_proj": 0, "res_proj": 0, "total": block})
            total += block
    elif cfg.model_type in CCT_TYPES:
        for d in plan["d_in"]:
            h = ffn_hidden(d)
            qkv = 3 * L * d * d
            qk = 2 * L * L * d
            av = 2 * L * L * d
            attn_o = L * d * d
            vconv = L * d * cfg.conv_kernel_size
            mlp = 3 * L * d * h
            out_proj = L * d * d
            block = qkv + qk + av + attn_o + vconv + mlp + out_proj
            rows.append({"d_in": d, "d_conv": d, "d_out": d, "m": 16,
                         "conv_channels": d, "ffn": h, "conv": vconv,
                         "attention": qkv + qk + av + attn_o, "ffn_macs": mlp,
                         "out_proj": out_proj, "res_proj": 0, "total": block})
            total += block
        total += L * 1024 * 512 + L * 512 * 256 + L * 256 * 128
    else:
        for d, D, d_out, m in zip(plan["d_in"], plan["d_conv"], plan["d_out"], plan["m"]):
            h = ffn_hidden(D)
            conv_in = d * m
            conv = L * cfg.conv_kernel_size * conv_in
            expand = L * conv_in * D
            attn = 4 * L * D * D + 2 * L * L * D
            ffn = 3 * L * D * h
            out_proj = L * D * d_out
            res_proj = L * d * d_out if d != d_out else 0
            block = conv + expand + attn + ffn + out_proj + res_proj
            rows.append({"d_in": d, "d_conv": D, "d_out": d_out, "m": m,
                         "conv_channels": conv_in, "ffn": h,
                         "conv": conv, "expand": expand, "attention": attn,
                         "ffn_macs": ffn, "out_proj": out_proj,
                         "res_proj": res_proj, "total": block})
            total += block
    readout = L * cfg.vocab_size * plan["readout_width"]
    total += readout
    return {
        "blocks": rows,
        "readout": readout,
        "total_per_sequence": total,
        "per_token": total // max(1, L),
        "context_length": L,
        "note": "forward MAC estimate; ignores RMSNorm, RoPE, softmax, GELU and bias adds",
    }


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_len: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self.max_len = max_len
        self.head_dim = head_dim

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        L = q.shape[-2]
        if L > self.max_len:
            raise ValueError(f"sequence length {L} exceeds RoPE cache {self.max_len}")
        cos = self.cos_cached[:L].to(dtype=q.dtype)[None, None, :, :]
        sin = self.sin_cached[:L].to(dtype=q.dtype)[None, None, :, :]
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class CausalAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int):
        super().__init__()
        if num_heads * head_dim != dim:
            raise ValueError("num_heads * head_dim must equal dim")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = rope(q, k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, head_dim: int):
        super().__init__()
        self.d_model = d_model
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalAttention(d_model, num_heads, head_dim)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden(d_model))
        self.num_params = sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope)
        x = x + self.ffn(self.norm2(x))
        return x


class PyramidBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int, head_dim: int, kernel_size: int = 3,
                 kernel_multiplier: int = 1):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.D = 2 * d_in
        self.kernel_size = kernel_size
        self.m = int(kernel_multiplier)
        self.conv_channels = d_in * self.m
        self.heads = num_heads_for(self.D, head_dim)
        self.head_dim = head_dim

        self.norm1 = RMSNorm(d_in)
        self.dwconv = nn.Conv1d(
            d_in, self.conv_channels, kernel_size, groups=d_in, bias=False, padding=0
        )
        self.expand = nn.Linear(self.conv_channels, self.D, bias=False)

        self.norm2 = RMSNorm(self.D)
        self.attn = CausalAttention(self.D, self.heads, head_dim)
        self.norm3 = RMSNorm(self.D)
        self.ffn = SwiGLU(self.D, ffn_hidden(self.D))

        self.out_proj = nn.Linear(self.D, d_out, bias=False)
        self.res_proj = nn.Identity() if d_out == d_in else nn.Linear(d_in, d_out, bias=False)
        self.num_params = sum(p.numel() for p in self.parameters())

    def forward(self, h: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        r = self.norm1(h)
        y = r.transpose(1, 2)
        y = F.pad(y, (self.kernel_size - 1, 0))
        y = self.dwconv(y).transpose(1, 2)
        c = F.gelu(self.expand(y))
        a = c + self.attn(self.norm2(c), rope)
        u = a + self.ffn(self.norm3(a))
        return self.res_proj(h) + self.out_proj(u)


class _BaseLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.activation_checkpoint = False
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.norm_f = None
        self.out_weight = None

    def set_activation_checkpoint(self, enabled: bool) -> None:
        self.activation_checkpoint = bool(enabled)

    def _apply_blocks(self, x: torch.Tensor, blocks: nn.ModuleList) -> torch.Tensor:
        for block in blocks:
            if self.activation_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, self.rope, use_reentrant=False)
            else:
                x = block(x, self.rope)
        return x

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm_f(x)
        return x @ self.out_weight.t()

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        raise NotImplementedError

class MinimalMultichannelBlock(nn.Module):
    """12-layer minimal variant: conv -> GELU -> 1024-wide attention/FFN.

    There is no expand and no D=2d working width.  The conv output itself is
    the attention/FFN feature stream.
    """
    def __init__(self, d_in: int, d_out: int, width: int = 1024,
                 heads: int = 16, head_dim: int = 64,
                 ffn_hidden_width: int = 2752, kernel_size: int = 2):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.width = width
        self.m = width // d_in
        self.conv_channels = d_in * self.m
        self.heads = heads
        self.head_dim = head_dim
        self.ffn_hidden = ffn_hidden_width
        self.kernel_size = kernel_size
        assert self.conv_channels == width

        self.norm1 = RMSNorm(d_in)
        self.dwconv = nn.Conv1d(d_in, width, kernel_size, groups=d_in, bias=False, padding=0)
        self.norm2 = RMSNorm(width)
        self.attn = CausalAttention(width, heads, head_dim)
        self.norm3 = RMSNorm(width)
        self.ffn = SwiGLU(width, ffn_hidden_width)
        self.out_proj = nn.Linear(width, d_out, bias=False)
        self.res_proj = nn.Identity() if d_in == d_out else nn.Linear(d_in, d_out, bias=False)
        self.num_params = sum(p.numel() for p in self.parameters())
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.dwconv.weight, std=1.0 / math.sqrt(self.kernel_size))
        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(self.width))
        if isinstance(self.res_proj, nn.Linear):
            nn.init.normal_(self.res_proj.weight, std=1.0 / math.sqrt(self.d_in))
        for lin in (self.ffn.w1, self.ffn.w3, self.ffn.w2):
            nn.init.normal_(lin.weight, std=0.02)

    def forward(self, h: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        r = self.norm1(h)
        y = r.transpose(1, 2)
        y = F.pad(y, (self.kernel_size - 1, 0))
        z = self.dwconv(y).transpose(1, 2)   # [B,L,1024]
        c = F.gelu(z)                        # no expand
        a = c + self.attn(self.norm2(c), rope)
        u = a + self.ffn(self.norm3(a))
        return self.res_proj(h) + self.out_proj(u)


class SemanticConvMultichannelMinimal(_BaseLM):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        if cfg.bottleneck is None:
            raise ValueError("bottleneck is required")
        plan = cfg.width_plan()
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.context_length, cfg.rope_theta)
        self.blocks = nn.ModuleList(
            [
                MinimalMultichannelBlock(d_in, d_out)
                for d_in, d_out in zip(plan["d_in"], plan["d_out"])
            ]
        )
        self.norm_f = RMSNorm(int(cfg.bottleneck))
        self.out_weight = nn.Parameter(torch.empty(cfg.vocab_size, int(cfg.bottleneck)))
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.out_weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = self.tok_emb(idx)
        x = self._apply_blocks(x, self.blocks)
        logits = self._head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, self.cfg.vocab_size),
                                   targets.reshape(-1))
        return logits, loss


class TransformerBaseline(_BaseLM):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.context_length, cfg.rope_theta)
        nh = num_heads_for(cfg.d_model, cfg.head_dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.d_model, nh, cfg.head_dim) for _ in range(cfg.num_layers)]
        )
        self.norm_f = RMSNorm(cfg.d_model)
        self.out_weight = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.out_weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = self.tok_emb(idx)
        x = self._apply_blocks(x, self.blocks)
        logits = self._head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, self.cfg.vocab_size), targets.reshape(-1))
        return logits, loss


class SemanticConvPyramid(_BaseLM):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        if cfg.bottleneck is None:
            raise ValueError("bottleneck is required")
        plan = cfg.width_plan()
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.context_length, cfg.rope_theta)
        self.blocks = nn.ModuleList(
            [
                PyramidBlock(d_in, d_out, cfg.head_dim, cfg.conv_kernel_size,
                             kernel_multiplier=m)
                for d_in, d_out, m in zip(plan["d_in"], plan["d_out"], plan["m"])
            ]
        )
        self.norm_f = RMSNorm(int(cfg.bottleneck))
        self.out_weight = nn.Parameter(torch.empty(cfg.vocab_size, int(cfg.bottleneck)))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        # Variance-preserving projections across the changing widths.
        for block in self.blocks:
            nn.init.normal_(block.expand.weight, std=1.0 / math.sqrt(block.conv_channels))
            nn.init.normal_(block.out_proj.weight, std=1.0 / math.sqrt(block.D))
            if isinstance(block.res_proj, nn.Linear):
                nn.init.normal_(block.res_proj.weight, std=1.0 / math.sqrt(block.d_in))
            nn.init.normal_(block.dwconv.weight, std=1.0 / math.sqrt(block.kernel_size))
        nn.init.normal_(self.out_weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = self.tok_emb(idx)
        x = self._apply_blocks(x, self.blocks)
        logits = self._head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, self.cfg.vocab_size), targets.reshape(-1))
        return logits, loss


class PerHeadVConv(nn.Module):
    """One independent 1-D kernel per attention head, along head_dim."""
    def __init__(self, heads: int, head_dim: int, kernel_size: int = 3):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(heads, heads, kernel_size, groups=heads,
                              padding=kernel_size // 2, bias=False)
        nn.init.normal_(self.conv.weight, std=1.0 / (kernel_size ** 0.5))

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        B, H, L, hd = v.shape
        z = v.permute(0, 2, 1, 3).reshape(B * L, H, hd)
        z = self.conv(z)
        return z.reshape(B, L, H, hd).permute(0, 2, 1, 3).contiguous()


class CCTAttention(nn.Module):
    """Causal MHA returning per-head weighted V, before any output projection."""
    def __init__(self, d: int, heads: int, head_dim: int):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding):
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        q, k = rope(q, k)
        weighted_v = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        attn_out = self.o_proj(weighted_v.transpose(1, 2).contiguous().view(B, L, D))
        return attn_out, weighted_v


class CCTBlock(nn.Module):
    def __init__(self, d: int, heads: int = 16, kernel_size: int = 3):
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d={d} not divisible by heads={heads}")
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.kernel_size = kernel_size
        self.ffn_hidden = ffn_hidden(d)

        self.norm1 = RMSNorm(d)
        self.attn = CCTAttention(d, heads, self.head_dim)
        self.vconv = PerHeadVConv(heads, self.head_dim, kernel_size)
        self.norm2 = RMSNorm(d)
        self.mlp = SwiGLU(d, self.ffn_hidden)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.num_params = sum(p.numel() for p in self.parameters())
        self._init_weights()

    def _init_weights(self) -> None:
        for lin in (self.attn.q_proj, self.attn.k_proj, self.attn.v_proj,
                    self.attn.o_proj, self.mlp.w1, self.mlp.w3, self.mlp.w2):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=1.0 / (self.d ** 0.5))

    def forward(self, h: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        r = self.norm1(h)
        attn_out, v = self.attn(r, rope)         # standard attention + weighted V
        z = self.vconv(v)                        # per-head feature conv
        z = z.transpose(1, 2).reshape(h.shape[0], h.shape[1], self.d)
        c = F.gelu(z)
        u = self.mlp(self.norm2(c))              # feature MLP only, no attention
        return h + attn_out + self.out_proj(u)


class CCTCompression(nn.Module):
    """One-layer trunk compression d -> d/2."""
    def __init__(self, d_in: int):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_in // 2
        self.norm = RMSNorm(d_in)
        self.proj = nn.Linear(d_in, self.d_out, bias=False)
        nn.init.normal_(self.proj.weight, std=1.0 / (d_in ** 0.5))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(h))


class ConvolutionalCompressionTransformer(nn.Module):
    """Convolutional Compression Transformer (CCT).

    12 blocks: 4 at 1024, 4 at 512, 4 at 256; 16 heads everywhere.
    Each block does one per-head V feature convolution, then a SwiGLU MLP
    (no post-conv attention).  Trunk compression d->d/2 happens between stages.
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.context_length = cfg.context_length
        self.widths = [1024] * 4 + [512] * 4 + [256] * 4
        self.heads = 16
        self.head_dims = [d // self.heads for d in (1024, 512, 256)]
        self.ropes = nn.ModuleList([
            RotaryEmbedding(hd, cfg.context_length, cfg.rope_theta) for hd in self.head_dims
        ])
        self.tok_emb = nn.Embedding(cfg.vocab_size, 1024)
        self.blocks = nn.ModuleList([
            CCTBlock(d, heads=self.heads, kernel_size=cfg.conv_kernel_size) for d in self.widths
        ])
        self.compressions = nn.ModuleList([
            CCTCompression(1024), CCTCompression(512), CCTCompression(256)
        ])
        self.norm_f = RMSNorm(128)
        self.out_weight = nn.Parameter(torch.empty(cfg.vocab_size, 128))
        self.activation_checkpoint = False
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.out_weight, std=0.02)

    def set_activation_checkpoint(self, enabled: bool) -> None:
        self.activation_checkpoint = bool(enabled)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        h = self.tok_emb(idx)
        for stage in range(3):
            rope = self.ropes[stage]
            for j in range(4):
                h = self.blocks[stage * 4 + j](h, rope)
            h = self.compressions[stage](h)
        h = self.norm_f(h)
        logits = h @ self.out_weight.t()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, self.vocab_size),
                                   targets.reshape(-1))
        return logits, loss


class ConvCompressBlock(nn.Module):
    def __init__(self, d: int, conv_kernel: int = 65, head_dim: int = 64):
        super().__init__()
        if d % head_dim != 0:
            raise ValueError(f"d={d} not divisible by head_dim={head_dim}")
        self.d = d
        self.conv_kernel = conv_kernel
        self.width_step = conv_kernel - 1
        self.conv_width = d - self.width_step
        self.head_dim = head_dim
        self.heads = d // head_dim
        self.d_out = d - self.width_step

        self.norm1 = RMSNorm(d)
        self.conv = nn.Conv1d(1, 1, conv_kernel, stride=1, padding=0, bias=False)
        self.conv_proj = nn.Linear(self.conv_width, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.attn = CausalAttention(d, self.heads, head_dim)
        self.norm3 = RMSNorm(d)
        self.shrink = nn.Linear(d, self.d_out, bias=False)
        self.num_params = sum(p.numel() for p in self.parameters())
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.conv.weight, std=1.0 / (self.conv_kernel ** 0.5))
        nn.init.normal_(self.conv_proj.weight, std=1.0 / (self.conv_width ** 0.5))
        nn.init.normal_(self.shrink.weight, std=1.0 / (self.d ** 0.5))

    def forward(self, h: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        B, L, d = h.shape
        r = self.norm1(h)
        z = r.reshape(B * L, 1, d)
        z = self.conv(z)
        z = z.reshape(B, L, self.conv_width)
        c = h + self.conv_proj(F.gelu(z))
        a = c + self.attn(self.norm2(c), rope)
        return self.shrink(self.norm3(a))


class ConvCompressTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.context_length = cfg.context_length
        self.num_layers = cfg.num_layers
        self.conv_kernel = 65
        self.width_step = 64
        self.head_dim = 64
        self.in_widths = [1024 - self.width_step * i for i in range(cfg.num_layers)]
        self.out_widths = [d - self.width_step for d in self.in_widths]
        self.final_width = self.out_widths[-1]
        self.rope = RotaryEmbedding(self.head_dim, cfg.context_length, cfg.rope_theta)
        self.tok_emb = nn.Embedding(cfg.vocab_size, 1024)
        self.blocks = nn.ModuleList([
            ConvCompressBlock(d, self.conv_kernel, self.head_dim) for d in self.in_widths
        ])
        self.norm_f = RMSNorm(self.final_width)
        self.out_weight = nn.Parameter(torch.empty(cfg.vocab_size, self.final_width))
        self.activation_checkpoint = False
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.out_weight, std=0.02)

    def set_activation_checkpoint(self, enabled: bool) -> None:
        self.activation_checkpoint = bool(enabled)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        h = self.tok_emb(idx)
        for block in self.blocks:
            h = block(h, self.rope)
        h = self.norm_f(h)
        logits = h @ self.out_weight.t()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, self.vocab_size),
                                   targets.reshape(-1))
        return logits, loss


class MLPCompressBlock(nn.Module):
    def __init__(self, d: int, head_dim: int = 64):
        super().__init__()
        if d % head_dim != 0:
            raise ValueError(f"d={d} not divisible by head_dim={head_dim}")
        self.d = d
        self.head_dim = head_dim
        self.heads = d // head_dim
        self.d_out = d - 64
        self.norm1 = RMSNorm(d)
        self.attn = CausalAttention(d, self.heads, head_dim)
        self.norm2 = RMSNorm(d)
        self.shrink = nn.Linear(d, self.d_out, bias=False)
        self.num_params = sum(p.numel() for p in self.parameters())
        nn.init.normal_(self.shrink.weight, std=1.0 / (d ** 0.5))

    def forward(self, h: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        a = h + self.attn(self.norm1(h), rope)
        return self.shrink(self.norm2(a))


class MLPCompressTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.context_length = cfg.context_length
        self.in_widths = [1024 - 64 * i for i in range(cfg.num_layers)]
        self.out_widths = [d - 64 for d in self.in_widths]
        self.final_width = self.out_widths[-1]
        self.head_dim = 64
        self.rope = RotaryEmbedding(self.head_dim, cfg.context_length, cfg.rope_theta)
        self.tok_emb = nn.Embedding(cfg.vocab_size, 1024)
        self.blocks = nn.ModuleList([MLPCompressBlock(d, self.head_dim) for d in self.in_widths])
        self.norm_f = RMSNorm(self.final_width)
        self.out_weight = nn.Parameter(torch.empty(cfg.vocab_size, self.final_width))
        self.activation_checkpoint = False
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.out_weight, std=0.02)

    def set_activation_checkpoint(self, enabled: bool) -> None:
        self.activation_checkpoint = bool(enabled)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        h = self.tok_emb(idx)
        for block in self.blocks:
            h = block(h, self.rope)
        h = self.norm_f(h)
        logits = h @ self.out_weight.t()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, self.vocab_size),
                                   targets.reshape(-1))
        return logits, loss


def build_model(cfg: ModelConfig, activation_checkpoint: bool = False) -> nn.Module:
    if cfg.model_type == "transformer_baseline":
        model = TransformerBaseline(cfg)
    elif cfg.model_type in CCT_TYPES:
        model = ConvolutionalCompressionTransformer(cfg)
    elif cfg.model_type in CC_TYPES or cfg.model_type in CC12_TYPES:
        model = ConvCompressTransformer(cfg)
    elif cfg.model_type in MLP_TYPES:
        model = MLPCompressTransformer(cfg)
    elif cfg.model_type in MINIMAL_TYPES:
        model = SemanticConvMultichannelMinimal(cfg)
    elif cfg.model_type in PYRAMID_TYPES:
        model = SemanticConvPyramid(cfg)
    else:
        raise ValueError(cfg.model_type)
    model.set_activation_checkpoint(activation_checkpoint)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def param_table(model: nn.Module, cfg: ModelConfig) -> List[Dict[str, int]]:
    plan = cfg.width_plan()
    rows = []
    for i, block in enumerate(model.blocks):
        if cfg.model_type == "transformer_baseline":
            D = cfg.d_model
            d_out = cfg.d_model
            heads = block.attn.num_heads
            m = 1
            conv_channels = D
            ffn_w = ffn_hidden(D)
        elif cfg.model_type in MINIMAL_TYPES:
            D = block.width
            d_out = block.d_out
            heads = block.heads
            m = block.m
            conv_channels = block.conv_channels
            ffn_w = block.ffn_hidden
        elif cfg.model_type in CCT_TYPES:
            D = block.d
            d_out = block.d
            heads = block.heads
            m = block.heads
            conv_channels = block.d
            ffn_w = block.ffn_hidden
        elif (cfg.model_type in CC_TYPES or cfg.model_type in CC12_TYPES
              or cfg.model_type in MLP_TYPES):
            D = block.d
            d_out = block.d_out
            heads = block.heads
            m = block.heads
            conv_channels = getattr(block, "conv_width", block.d)
            ffn_w = 0
        else:
            D = block.D
            d_out = block.d_out
            heads = block.heads
            m = block.m
            conv_channels = block.conv_channels
            ffn_w = ffn_hidden(D)
        rows.append({
            "layer": i,
            "d_in": plan["d_in"][i],
            "m": m,
            "conv_channels": conv_channels,
            "d_conv": D,
            "d_out": d_out,
            "heads": heads,
            "head_dim": cfg.head_dim,
            "ffn_hidden": ffn_w,
            "params": int(block.num_params),
        })
    return rows


# ---------------------------------------------------------------------------
# Correctness checks
# ---------------------------------------------------------------------------

def _manual_left_causal_conv(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    # x: [B, L, C]; out: [B, L, C*m], per-input-channel contiguous kernels.
    B, L, d = x.shape
    m = conv.out_channels // d
    k = conv.kernel_size[0]
    weight = conv.weight[:, 0, :]  # [d*m, k]
    xp = F.pad(x, (0, 0, k - 1, 0))  # pad L dimension only
    xr = xp.repeat_interleave(m, dim=-1)  # [B, L+k-1, d*m]
    out = torch.zeros(B, L, d * m, device=x.device, dtype=x.dtype)
    for t in range(k):
        out = out + xr[:, t:t + L, :] * weight[:, t].view(1, 1, -1)
    return out


def check_cct_model(cfg: ModelConfig, device: torch.device, seq_len: int = 64, seed: int = 7) -> int:
    torch.manual_seed(seed)
    model = build_model(cfg).to(device)
    model.eval()
    checks: List[str] = []

    def ok(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            raise AssertionError(f"[FAIL] {name} {detail}")
        checks.append(name)
        print(f"  [check] OK  {name}", flush=True)

    ok("CCT has 12 blocks", len(model.blocks) == 12)
    ok("CCT has 3 trunk compressions", len(model.compressions) == 3)
    ok("CCT head count is 16", model.heads == 16)
    ok("CCT final width is 128", model.norm_f.weight.numel() == 128)
    ok("CCT readout is [vocab,128]", model.out_weight.shape == (cfg.vocab_size, 128))

    widths = [1024] * 4 + [512] * 4 + [256] * 4
    for i, block in enumerate(model.blocks):
        d = block.d
        hd = block.head_dim
        ok(f"block{i} width", d == widths[i])
        ok(f"block{i} 16 heads", block.heads == 16 and block.attn.heads == 16)
        ok(f"block{i} head_dim=d/16", hd == d // 16)
        ok(f"block{i} qkv shape", block.attn.q_proj.in_features == d
           and block.attn.q_proj.out_features == d
           and block.attn.v_proj.out_features == d)
        ok(f"block{i} standard attention o_proj", block.attn.o_proj.in_features == d
           and block.attn.o_proj.out_features == d)
        ok(f"block{i} per-head V conv", block.vconv.conv.in_channels == 16
           and block.vconv.conv.out_channels == 16
           and block.vconv.conv.groups == 16
           and block.vconv.conv.kernel_size == (3,)
           and block.vconv.conv.padding == (1,))
        ok(f"block{i} no expand/no D=2d", not hasattr(block, "expand") and not hasattr(block, "D"))
        ok(f"block{i} SwiGLU width", block.mlp.w1.in_features == d
           and block.mlp.w1.out_features == ffn_hidden(d))
        ok(f"block{i} out_proj shape", block.out_proj.in_features == d
           and block.out_proj.out_features == d)

    for i, comp in enumerate(model.compressions):
        ok(f"compression{i} input/output", comp.d_in == (1024, 512, 256)[i]
           and comp.d_out == (512, 256, 128)[i])

    x = torch.randint(0, cfg.vocab_size, (1, seq_len), device=device)
    with torch.no_grad():
        logits, _ = model(x)
    ok("logits shape", tuple(logits.shape) == (1, seq_len, cfg.vocab_size))

    # The V convolution acts on each token's feature axis, so it must preserve
    # [B,H,L,hd] and produce one independent filter per head.
    v = torch.randn(2, 16, 8, 64, device=device)
    with torch.no_grad():
        z = model.blocks[0].vconv(v)
    ok("V conv shape", tuple(z.shape) == tuple(v.shape))
    ok("V conv per-head independence",
       model.blocks[0].vconv.conv.groups == model.blocks[0].vconv.conv.in_channels)

    j = seq_len // 2
    x2 = x.clone()
    x2[0, j] = (x[0, j] + 1) % cfg.vocab_size
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    ok("no future leak", torch.allclose(l1[:, :j], l2[:, :j], atol=1e-5, rtol=1e-5))
    ok("position j changes", not torch.allclose(l1[:, j], l2[:, j], atol=1e-7, rtol=1e-7))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [check] {len(checks)} checks passed for {cfg.model_type}", flush=True)
    return len(checks)


def check_cc_model(cfg: ModelConfig, device: torch.device, seq_len: int = 64, seed: int = 7) -> int:
    torch.manual_seed(seed)
    model = build_model(cfg).to(device)
    model.eval()
    checks: List[str] = []

    def ok(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            raise AssertionError(f"[FAIL] {name} {detail}")
        checks.append(name)
        print(f"  [check] OK  {name}", flush=True)

    n = cfg.num_layers
    final_width = 1024 - 64 * n
    ok(f"CC has {n} blocks", len(model.blocks) == n)
    ok(f"CC final width {final_width}", model.norm_f.weight.numel() == final_width)
    ok(f"CC readout [vocab,{final_width}]",
       model.out_weight.shape == (cfg.vocab_size, final_width))
    expected_in = [1024 - 64 * i for i in range(n)]
    for i, block in enumerate(model.blocks):
        d = block.d
        conv_w = d - 64
        ok(f"block{i} input width", d == expected_in[i])
        ok(f"block{i} conv kernel 65/no padding", block.conv.kernel_size == (65,)
           and block.conv.stride == (1,) and block.conv.padding == (0,))
        ok(f"block{i} conv output d-64", block.conv_width == conv_w)
        ok(f"block{i} conv 1->1 per token", block.conv.in_channels == 1
           and block.conv.out_channels == 1)
        ok(f"block{i} conv MLP back to d", block.conv_proj.in_features == conv_w
           and block.conv_proj.out_features == d)
        ok(f"block{i} heads=d/64", block.heads == d // 64 and block.head_dim == 64)
        ok(f"block{i} standard attention o_proj", block.attn.o_proj.in_features == d
           and block.attn.o_proj.out_features == d)
        ok(f"block{i} shrink d->d-64", block.shrink.in_features == d
           and block.shrink.out_features == d - 64)
        ok(f"block{i} no expand/D=2d", not hasattr(block, "expand") and not hasattr(block, "D"))

    x = torch.randint(0, cfg.vocab_size, (1, seq_len), device=device)
    with torch.no_grad():
        logits, _ = model(x)
    ok("logits shape", tuple(logits.shape) == (1, seq_len, cfg.vocab_size))

    h = torch.randn(2, 16, 1024, device=device)
    with torch.no_grad():
        y = model.blocks[0](h, model.rope)
    ok("block data flow 1024->960", tuple(y.shape) == (2, 16, 960))

    x2 = x.clone()
    j = seq_len // 2
    x2[0, j] = (x[0, j] + 1) % cfg.vocab_size
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    ok("no future leak", torch.allclose(l1[:, :j], l2[:, :j], atol=1e-5, rtol=1e-5))
    ok("position j changes", not torch.allclose(l1[:, j], l2[:, j], atol=1e-7, rtol=1e-7))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [check] {len(checks)} checks passed for {cfg.model_type}", flush=True)
    return len(checks)


def check_mlp_compress_model(cfg: ModelConfig, device: torch.device, seq_len: int = 64,
                              seed: int = 7) -> int:
    torch.manual_seed(seed)
    model = build_model(cfg).to(device)
    model.eval()
    checks: List[str] = []

    def ok(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            raise AssertionError(f"[FAIL] {name} {detail}")
        checks.append(name)
        print(f"  [check] OK  {name}", flush=True)

    ok("MLP-compress has 8 blocks", len(model.blocks) == 8)
    ok("MLP-compress final width 512", model.norm_f.weight.numel() == 512)
    ok("MLP-compress readout [vocab,512]", model.out_weight.shape == (cfg.vocab_size, 512))
    expected_in = [1024 - 64 * i for i in range(8)]
    for i, block in enumerate(model.blocks):
        d = block.d
        ok(f"block{i} input width", d == expected_in[i])
        ok(f"block{i} heads=d/64", block.heads == d // 64 and block.head_dim == 64)
        ok(f"block{i} standard attention o_proj", block.attn.o_proj.in_features == d
           and block.attn.o_proj.out_features == d)
        ok(f"block{i} MLP shrink d->d-64", block.shrink.in_features == d
           and block.shrink.out_features == d - 64)
        ok(f"block{i} no conv", not hasattr(block, "conv") and not hasattr(block, "vconv"))

    x = torch.randint(0, cfg.vocab_size, (1, seq_len), device=device)
    with torch.no_grad():
        logits, _ = model(x)
    ok("logits shape", tuple(logits.shape) == (1, seq_len, cfg.vocab_size))

    h = torch.randn(2, 16, 1024, device=device)
    with torch.no_grad():
        y = model.blocks[0](h, model.rope)
    ok("block data flow 1024->960", tuple(y.shape) == (2, 16, 960))

    x2 = x.clone()
    j = seq_len // 2
    x2[0, j] = (x[0, j] + 1) % cfg.vocab_size
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    ok("no future leak", torch.allclose(l1[:, :j], l2[:, :j], atol=1e-5, rtol=1e-5))
    ok("position j changes", not torch.allclose(l1[:, j], l2[:, j], atol=1e-7, rtol=1e-7))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [check] {len(checks)} checks passed for {cfg.model_type}", flush=True)
    return len(checks)


def check_model(cfg: ModelConfig, device: torch.device, seq_len: int = 64, seed: int = 7) -> int:
    if cfg.model_type in CCT_TYPES:
        return check_cct_model(cfg, device, seq_len, seed)
    if cfg.model_type in CC_TYPES or cfg.model_type in CC12_TYPES:
        return check_cc_model(cfg, device, seq_len, seed)
    if cfg.model_type in MLP_TYPES:
        return check_mlp_compress_model(cfg, device, seq_len, seed)
    torch.manual_seed(seed)
    model = build_model(cfg).to(device)
    model.eval()
    plan = cfg.width_plan()
    checks: List[str] = []

    def ok(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            raise AssertionError(f"[FAIL] {name} {detail}")
        checks.append(name)
        print(f"  [check] OK  {name}", flush=True)

    if cfg.model_type in PYRAMID_TYPES or cfg.model_type in MINIMAL_TYPES:
        exp_in, exp_out = cfg.expected_schedule()
        ok("schedule d_in matches spec", plan["d_in"] == exp_in, f"{plan['d_in']}")
        ok("schedule d_out matches spec", plan["d_out"] == exp_out, f"{plan['d_out']}")
        ok("kernel multipliers match spec", plan["m"] == cfg.expected_multipliers(), f"{plan['m']}")
        if cfg.model_type in MINIMAL_TYPES:
            ok("no D=2d working width", plan["d_conv"] == [1024] * cfg.num_layers)
            ok("minimal conv width is 1024 everywhere", plan["conv_channels"] == [1024] * cfg.num_layers)
        else:
            ok("schedule d_conv = 2*d_in", plan["d_conv"] == [2 * x for x in exp_in])
        if cfg.model_type in MULTICHANNEL_TYPES or cfg.model_type in MINIMAL_TYPES:
            ok("conv width is 1024 everywhere", plan["conv_channels"] == [1024] * cfg.num_layers)
            ok("first layer is m=1", plan["m"][0] == 1 and plan["conv_channels"][0] == plan["d_in"][0])

    x = torch.randint(0, cfg.vocab_size, (1, seq_len), device=device)
    block_inputs = {}
    attn_inputs = {}
    handles = []
    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_pre_hook(
            lambda _m, args, i=i: block_inputs.__setitem__(i, tuple(args[0].shape))))
        attn_mod = block.attn
        handles.append(attn_mod.register_forward_pre_hook(
            lambda _m, args, i=i: attn_inputs.__setitem__(i, tuple(args[0].shape))))
    with torch.no_grad():
        logits, _ = model(x)
    for h in handles:
        h.remove()

    ok("logits shape", tuple(logits.shape) == (1, seq_len, cfg.vocab_size))
    ok("final readout width", model.out_weight.shape == (cfg.vocab_size, plan["readout_width"]))
    if cfg.model_type in PYRAMID_TYPES or cfg.model_type in MINIMAL_TYPES:
        ok("final norm width = b", model.norm_f.weight.numel() == cfg.bottleneck)
        ok("no 1024-dim final hidden path", model.norm_f.weight.numel() != cfg.d_model or cfg.bottleneck == cfg.d_model)

    for i, block in enumerate(model.blocks):
        d_in = plan["d_in"][i]
        D = plan["d_conv"][i]
        d_out = plan["d_out"][i]
        ok(f"block{i} input width", block_inputs[i][-1] == d_in, f"{block_inputs[i]} vs {d_in}")
        ok(f"block{i} attention input width D_l", attn_inputs[i][-1] == D)
        if cfg.model_type in PYRAMID_TYPES:
            m = plan["m"][i]
            conv_channels = plan["conv_channels"][i]
            ok(f"block{i} qkv input D_l", block.attn.q_proj.in_features == D and block.attn.q_proj.out_features == D)
            ok(f"block{i} multiplier", block.m == m and block.conv_channels == conv_channels)
            ok(f"block{i} depthwise conv groups=d", block.dwconv.groups == d_in
               and block.dwconv.in_channels == d_in and block.dwconv.out_channels == conv_channels)
            ok(f"block{i} expand input is d*m", block.expand.in_features == conv_channels and block.expand.out_features == D)
            ok(f"block{i} out_proj shape", block.out_proj.in_features == D and block.out_proj.out_features == d_out)
            if d_in == d_out:
                ok(f"block{i} residual Identity", isinstance(block.res_proj, nn.Identity))
            else:
                ok(f"block{i} residual Linear", isinstance(block.res_proj, nn.Linear)
                   and block.res_proj.in_features == d_in and block.res_proj.out_features == d_out)
        elif cfg.model_type in MINIMAL_TYPES:
            m = plan["m"][i]
            conv_channels = plan["conv_channels"][i]
            ok(f"block{i} qkv input 1024", block.attn.q_proj.in_features == 1024 and block.attn.q_proj.out_features == 1024)
            ok(f"block{i} multiplier", block.m == m and block.conv_channels == conv_channels)
            ok(f"block{i} conv groups=d", block.dwconv.groups == d_in
               and block.dwconv.in_channels == d_in and block.dwconv.out_channels == conv_channels)
            ok(f"block{i} no expand", not hasattr(block, "expand"))
            ok(f"block{i} no D=2d path", block.width == 1024 and D == 1024)
            ok(f"block{i} heads/ffn fixed", block.attn.num_heads == 16 and block.ffn_hidden == 2752)
            ok(f"block{i} out_proj shape", block.out_proj.in_features == 1024 and block.out_proj.out_features == d_out)
            if d_in == d_out:
                ok(f"block{i} residual Identity", isinstance(block.res_proj, nn.Identity))
            else:
                ok(f"block{i} residual Linear", isinstance(block.res_proj, nn.Linear)
                   and block.res_proj.in_features == d_in and block.res_proj.out_features == d_out)
        else:
            ok(f"block{i} width 1024", d_in == 1024 and D == 1024)
            ok(f"block{i} heads 16", block.attn.num_heads == 16)

    # End-to-end future leak test.
    je = seq_len // 2
    x2 = x.clone()
    x2[0, je] = (x[0, je] + 1) % cfg.vocab_size
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    ok("no future leak", torch.allclose(l1[:, :je], l2[:, :je], atol=1e-5, rtol=1e-5))
    ok("position j changes", not torch.allclose(l1[:, je], l2[:, je], atol=1e-7, rtol=1e-7))

    if cfg.model_type in PYRAMID_TYPES or cfg.model_type in MINIMAL_TYPES:
        conv_blocks = [0, 1] if (cfg.model_type in MULTICHANNEL_TYPES or cfg.model_type in MINIMAL_TYPES) else [0]
        lc = min(seq_len, 32)
        for bi in conv_blocks:
            conv = model.blocks[bi].dwconv
            d_b = plan["d_in"][bi]
            m_b = plan["m"][bi]
            z = torch.randn(1, lc, d_b, device=device)
            with torch.no_grad():
                y = conv(F.pad(z.transpose(1, 2), (conv.kernel_size[0] - 1, 0))).transpose(1, 2)
                manual = _manual_left_causal_conv(conv, z)
            ok(f"block{bi} left-padded causal conv formula",
               torch.allclose(y, manual, atol=1e-5, rtol=1e-4))
            ok(f"block{bi} conv output is [B,L,d*m]", tuple(y.shape) == (1, lc, d_b * m_b))
            j = lc // 2
            z2 = z.clone()
            z2[:, j, :] += 0.5
            with torch.no_grad():
                y1 = conv(F.pad(z.transpose(1, 2), (conv.kernel_size[0] - 1, 0))).transpose(1, 2)
                y2 = conv(F.pad(z2.transpose(1, 2), (conv.kernel_size[0] - 1, 0))).transpose(1, 2)
            ok(f"block{bi} conv prefix invariant", torch.allclose(y1[:, :j], y2[:, :j], atol=1e-6, rtol=0))

    attn = model.blocks[0].attn
    D0 = plan["d_conv"][0]
    la = min(seq_len, 16)
    za = torch.randn(1, la, D0, device=device)
    j = la // 2
    za2 = za.clone()
    za2[:, j, :] += 0.5
    with torch.no_grad():
        o1 = attn(za, model.rope)
        o2 = attn(za2, model.rope)
    ok("attention is causal", attn.is_causal is True)
    ok("attention prefix invariant", torch.allclose(o1[:, :j], o2[:, :j], atol=1e-6, rtol=0))
    ok("attention j changes", not torch.allclose(o1[:, j], o2[:, j], atol=1e-7, rtol=1e-7))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [check] {len(checks)} checks passed for {cfg.model_type}", flush=True)
    return len(checks)
