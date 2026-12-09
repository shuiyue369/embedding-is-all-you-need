#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SemanticConvPyramid: a character-level language-model experiment.

Architecture (every block, in this exact order)
-----------------------------------------------
    H_l  [B, L, d_l]
      -> LayerNorm
      -> causal depthwise Conv1d(kernel_size=3, groups=d_l, left padding only)
      -> Linear(d_l -> D_l) + GELU          # D_l = expansion_ratio * d_l
      -> C_l [B, L, D_l]                    # the convolutional semantic features
      -> A_l = C_l + Dropout(CausalMHA(LayerNorm(C_l)))     # attention inside D_l
      -> U_l = A_l + Dropout(FFN(LayerNorm(A_l)))           # MLP inside D_l
      -> O_l = Linear(D_l -> d_{l+1})(U_l)
      -> H_{l+1} = ResidualProj_l(H_l) + Dropout(O_l)
    ...
    final H_N (width b) -> H_N @ E_out.T      # E_out: [vocab, b], no 256-dim head

Variants
--------
    semantic_pyramid   : the full model above; widths shrink d0/2 -> ... -> b
    full_conv          : same blocks, but every d_l = d_model, D_l = 2*d_model,
                         and the standard d_model-dimensional readout
    full_conv_readout  : full_conv body, then Linear(d_model -> b) and a
                         separate [vocab, b] output embedding

Only PyTorch + matplotlib are required.  torch.compile is never used.

Example (Windows):
    python semantic_conv_pyramid.py --checks_only --data_path input.txt
    python semantic_conv_pyramid.py --smoke_all  --data_path input.txt --overwrite
    python semantic_conv_pyramid.py --model semantic_pyramid --readout_width 16 --run_name sp_b16 --data_path input.txt
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:  # pragma: no cover - only on machines without matplotlib
    HAS_MATPLOTLIB = False


VARIANTS = ("semantic_pyramid", "full_conv", "full_conv_readout")

SUMMARY_FIELDS = [
    "run", "model", "readout_width",
    "params_total", "params_blocks", "params_embedding", "params_readout",
    "forward_macs_per_sequence", "forward_macs_per_token",
    "compute_ratio_vs_full_conv",
    "best_val_loss", "best_step", "final_val_loss", "final_step",
    "tokens_seen", "elapsed_sec", "tokens_per_second", "peak_mem_mb",
    "amp_dtype", "device", "timestamp",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    variant: str
    vocab_size: int
    context_length: int = 128
    d_model: int = 256
    num_layers: int = 6
    readout_width: int = 16
    expansion_ratio: int = 2
    ffn_ratio: int = 4
    kernel_size: int = 3
    dropout: float = 0.1

    def width_plan(self) -> Tuple[List[int], List[int], int, int]:
        """Return (block input widths, block output widths, readout in, readout out)."""
        if self.variant == "full_conv":
            ins = [self.d_model] * self.num_layers
            outs = [self.d_model] * self.num_layers
            readout_in, readout_out = self.d_model, self.d_model
        elif self.variant == "full_conv_readout":
            ins = [self.d_model] * self.num_layers
            outs = [self.d_model] * self.num_layers
            readout_in, readout_out = self.d_model, self.readout_width
        elif self.variant == "semantic_pyramid":
            ins, outs = [], []
            d = self.d_model
            for _ in range(self.num_layers):
                ins.append(d)
                d = max(d // 2, self.readout_width)
                outs.append(d)
            if outs[-1] != self.readout_width:
                raise ValueError(
                    f"semantic_pyramid schedule ends at width {outs[-1]}, not b={self.readout_width}. "
                    f"Increase --num_layers so the final state really is the low-dimensional bottleneck."
                )
            readout_in, readout_out = outs[-1], outs[-1]
        else:
            raise ValueError(f"Unknown variant: {self.variant}")
        return ins, outs, readout_in, readout_out

    def conv_widths(self) -> List[int]:
        ins, _, _, _ = self.width_plan()
        return [d * self.expansion_ratio for d in ins]


@dataclass
class TrainConfig:
    data_path: str
    out_root: str = "runs"
    context_length: int = 128
    batch_size: int = 16
    grad_accumulation: int = 2
    max_steps: int = 1500
    eval_interval: int = 100
    eval_batches: int = 50
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42
    log_interval: int = 25
    generate_chars: int = 200
    temperature: float = 0.8
    top_k: int = 50
    smoke: bool = False

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.grad_accumulation * self.context_length


@dataclass
class DataBundle:
    train_ids: torch.Tensor
    val_ids: torch.Tensor
    itos: List[str]
    stoi: Dict[str, int]
    split_index: int
    source_path: str

    @property
    def train_chars(self) -> int:
        return int(self.train_ids.numel())

    @property
    def val_chars(self) -> int:
        return int(self.val_ids.numel())


@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor]
    infos: List[Dict[str, Any]]
    final_width: int


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is False.")
    return device


def resolve_amp(request: str, device: torch.device) -> Tuple[Optional[torch.dtype], bool]:
    """Return (autocast dtype, use_grad_scaler)."""
    if device.type != "cuda" or request == "none":
        return None, False
    if request == "bf16":
        return torch.bfloat16, False
    if request == "fp16":
        return torch.float16, True
    # auto
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def autocast_context(dtype: Optional[torch.dtype]):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def make_grad_scaler(enabled: bool):
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (TypeError, AttributeError):  # older torch
        return torch.cuda.amp.GradScaler(enabled=True)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def peak_mem_mb(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device=device) / (1024.0 ** 2)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def choose_heads(dim: int, target_head_dim: int = 32, min_head_dim: int = 8) -> Tuple[int, int]:
    """Pick a divisor head count whose head_dim is as close as possible to 32."""
    best = None  # (score, num_heads, head_dim)
    for heads in range(1, dim + 1):
        if dim % heads != 0:
            continue
        head_dim = dim // heads
        if head_dim < min_head_dim:
            continue
        score = abs(head_dim - target_head_dim)
        if best is None or score < best[0] or (score == best[0] and heads > best[1]):
            best = (score, heads, head_dim)
    if best is None:
        return 1, dim
    return best[1], best[2]


def lr_at_step(step: int, max_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * float(step) / float(warmup_steps)
    if max_steps <= warmup_steps:
        return min_lr
    progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(path: str, seed: int = 42) -> DataBundle:
    del seed  # data split is deterministic; seed only matters for sampling
    source = Path(path)
    if not source.is_file():
        raise SystemExit(f"Data file not found: {source.resolve()}")
    text = source.read_text(encoding="utf-8")
    if len(text) < 1000:
        raise SystemExit(f"Data file is too small ({len(text)} chars): {source}")

    split = int(len(text) * 0.90)
    train_text, val_text = text[:split], text[split:]
    if len(val_text) < 2:
        raise SystemExit("Validation split is empty; provide a larger text file.")

    # The character table is built from the training split only.
    itos = sorted(set(train_text))
    stoi = {ch: i for i, ch in enumerate(itos)}
    missing = sorted(set(val_text) - set(itos))
    if missing:
        preview = ", ".join(repr(c) for c in missing[:20])
        raise ValueError(
            f"{len(missing)} validation characters are absent from the training vocabulary: {preview}. "
            f"Refusing to silently map them to an unknown id."
        )

    train_ids = torch.tensor([stoi[c] for c in train_text], dtype=torch.long)
    val_ids = torch.tensor([stoi[c] for c in val_text], dtype=torch.long)
    return DataBundle(
        train_ids=train_ids,
        val_ids=val_ids,
        itos=itos,
        stoi=stoi,
        split_index=split,
        source_path=str(source.resolve()),
    )


def build_starts(n_tokens: int, context_length: int, batch_size: int, num_batches: int, seed: int) -> torch.Tensor:
    high = int(n_tokens) - int(context_length)
    if high <= 0:
        raise ValueError(f"Split has {n_tokens} tokens, too short for context_length={context_length}.")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, high, (num_batches, batch_size), generator=generator, dtype=torch.long)


def make_batch(ids: torch.Tensor, starts: torch.Tensor, context_length: int) -> Tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.arange(context_length, dtype=torch.long)
    pos = starts.unsqueeze(1) + offsets.unsqueeze(0)
    return ids[pos], ids[pos + 1]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class CausalDepthwiseConv1d(nn.Module):
    """Depthwise Conv1d with (kernel_size - 1) zeros on the left and no right padding."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        self.channels = channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            stride=1,
            padding=0,          # manual, left-only padding below
            dilation=1,
            groups=channels,
            bias=True,
        )
        nn.init.normal_(self.conv.weight, mean=0.0, std=1.0 / math.sqrt(kernel_size))
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C] -> conv expects [B, C, L]
        y = x.transpose(1, 2)
        y = F.pad(y, (self.kernel_size - 1, 0))
        y = self.conv(y)
        return y.transpose(1, 2)


class CausalSelfAttention(nn.Module):
    """Pre-LN is applied by the block; this module performs strict causal MHA in D dims."""

    def __init__(self, dim: int, num_heads: int, head_dim: int, dropout: float):
        super().__init__()
        if num_heads * head_dim != dim:
            raise ValueError(f"num_heads * head_dim ({num_heads} * {head_dim}) != dim ({dim})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.is_causal = True
        self.attn_dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.zeros_(self.qkv.bias)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, dim = x.shape
        if dim != self.dim:
            raise ValueError(f"attention expected dim {self.dim}, got {dim}")
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # is_causal=True is a strict lower-triangular mask (query t sees keys <= t).
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, dim)
        return self.proj(y)


class SemanticConvBlock(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        d_in: int,
        d_out: int,
        d_conv: int,
        num_heads: int,
        head_dim: int,
        kernel_size: int,
        ffn_ratio: int,
        dropout: float,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_in = d_in
        self.d_out = d_out
        self.D = d_conv

        self.norm1 = nn.LayerNorm(d_in)
        self.dwconv = CausalDepthwiseConv1d(d_in, kernel_size)
        self.expand = nn.Linear(d_in, d_conv, bias=True)

        self.norm2 = nn.LayerNorm(d_conv)
        self.attn = CausalSelfAttention(d_conv, num_heads, head_dim, dropout)

        self.norm3 = nn.LayerNorm(d_conv)
        hidden = ffn_ratio * d_conv
        self.ffn = nn.Sequential(
            nn.Linear(d_conv, hidden, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_conv, bias=True),
        )

        self.out_proj = nn.Linear(d_conv, d_out, bias=True)
        if d_in == d_out:
            self.res_proj = nn.Identity()
        else:
            self.res_proj = nn.Linear(d_in, d_out, bias=True)

        self.dropout = nn.Dropout(dropout)
        self._init_weights()
        self.num_params = count_parameters(self)

    def _init_weights(self) -> None:
        # Variance-preserving projections: the residual stream keeps its scale
        # while widths shrink, and the expanded conv features start at ~unit scale.
        nn.init.normal_(self.expand.weight, std=1.0 / math.sqrt(self.d_in))
        nn.init.zeros_(self.expand.bias)

        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(self.D))
        nn.init.zeros_(self.out_proj.bias)

        if isinstance(self.res_proj, nn.Linear):
            nn.init.normal_(self.res_proj.weight, std=1.0 / math.sqrt(self.d_in))
            nn.init.zeros_(self.res_proj.bias)

        nn.init.normal_(self.ffn[0].weight, std=0.02)
        nn.init.zeros_(self.ffn[0].bias)
        nn.init.normal_(self.ffn[3].weight, std=0.02)
        nn.init.zeros_(self.ffn[3].bias)

    def forward(self, h: torch.Tensor, collect_info: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
        r = self.norm1(h)
        conv_out = self.dwconv(r)
        c = F.gelu(self.expand(conv_out))          # [B, L, D]

        attn_in = self.norm2(c)
        a = c + self.dropout(self.attn(attn_in))   # [B, L, D]

        u = a + self.dropout(self.ffn(self.norm3(a)))  # [B, L, D]
        o = self.out_proj(u)                       # [B, L, d_out]
        h_next = self.res_proj(h) + self.dropout(o)

        info: Dict[str, Any] = {}
        if collect_info:
            info = {
                "layer": self.layer_idx,
                "d_in": self.d_in,
                "d_conv": self.D,
                "d_out": self.d_out,
                "heads": self.attn.num_heads,
                "head_dim": self.attn.head_dim,
                "h_in_shape": list(h.shape),
                "conv_out_shape": list(conv_out.shape),
                "c_shape": list(c.shape),
                "attn_in_shape": list(attn_in.shape),
                "a_shape": list(a.shape),
                "u_shape": list(u.shape),
                "h_out_shape": list(h_next.shape),
                "params": self.num_params,
            }
        return h_next, info


class LowRankReadout(nn.Module):
    """logits = LinearProjectionIfNeeded(H) @ E_out.T,  E_out: [vocab, readout_dim]."""

    def __init__(self, d_in: int, d_out: int, vocab_size: int):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        if d_in == d_out:
            self.proj = nn.Identity()
        else:
            self.proj = nn.Linear(d_in, d_out, bias=False)
            nn.init.normal_(self.proj.weight, std=0.02)
        self.weight = nn.Parameter(torch.empty(vocab_size, d_out))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.proj(h)
        return h @ self.weight.t()


class SemanticConvPyramid(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        ins, outs, readout_in, readout_out = cfg.width_plan()
        if ins[0] != cfg.d_model:
            raise ValueError("The first block input width must equal d_model.")
        self.ins = ins
        self.outs = outs

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

        blocks: List[SemanticConvBlock] = []
        for layer_idx, (d_in, d_out) in enumerate(zip(ins, outs)):
            d_conv = d_in * cfg.expansion_ratio
            heads, head_dim = choose_heads(d_conv)
            blocks.append(
                SemanticConvBlock(
                    layer_idx=layer_idx,
                    d_in=d_in,
                    d_out=d_out,
                    d_conv=d_conv,
                    num_heads=heads,
                    head_dim=head_dim,
                    kernel_size=cfg.kernel_size,
                    ffn_ratio=cfg.ffn_ratio,
                    dropout=cfg.dropout,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.readout = LowRankReadout(readout_in, readout_out, cfg.vocab_size)
        self.readout_in = readout_in
        self.readout_out = readout_out
        self.num_params = count_parameters(self)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        collect_info: bool = False,
    ) -> ModelOutput:
        batch, seq_len = idx.shape
        if seq_len > self.cfg.context_length:
            raise ValueError(f"sequence length {seq_len} exceeds context_length {self.cfg.context_length}")
        pos = torch.arange(seq_len, device=idx.device)
        h = self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)

        infos: List[Dict[str, Any]] = []
        for block in self.blocks:
            h, info = block(h, collect_info=collect_info)
            if collect_info:
                infos.append(info)

        final_width = int(h.shape[-1])
        logits = self.readout(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, self.cfg.vocab_size), targets.reshape(-1))
        return ModelOutput(logits=logits, loss=loss, infos=infos, final_width=final_width)


# ---------------------------------------------------------------------------
# Parameter / compute accounting
# ---------------------------------------------------------------------------

def estimate_macs(cfg: ModelConfig) -> Dict[str, Any]:
    """Analytical forward-MAC estimate for one sequence.

    Counted terms per block: depthwise conv, d->D expansion, QKV+attn-out
    projections (4*L*D^2), attention matrix (2*L^2*D), FFN (8*L*D^2),
    D->d_out output projection, and the cross-layer residual projection.
    The final readout projection (if any) and the [vocab, readout] matmul are
    counted too.  LayerNorm, GELU, softmax, dropout and bias adds are ignored.
    These are estimates, not hardware-precise FLOPs.
    """
    ins, outs, readout_in, readout_out = cfg.width_plan()
    L = cfg.context_length
    block_rows: List[Dict[str, int]] = []
    total = 0
    for d_in, d_out in zip(ins, outs):
        D = d_in * cfg.expansion_ratio
        conv = L * cfg.kernel_size * d_in
        expand = L * d_in * D
        attn = 4 * L * D * D + 2 * L * L * D
        ffn = 8 * L * D * D
        out_proj = L * D * d_out
        res_proj = L * d_in * d_out if d_in != d_out else 0
        block_total = conv + expand + attn + ffn + out_proj + res_proj
        block_rows.append(
            {
                "d_in": d_in,
                "d_conv": D,
                "d_out": d_out,
                "conv": conv,
                "expand": expand,
                "attention": attn,
                "ffn": ffn,
                "out_proj": out_proj,
                "res_proj": res_proj,
                "total": block_total,
            }
        )
        total += block_total

    readout_proj = L * readout_in * readout_out if readout_in != readout_out else 0
    readout_matmul = L * readout_out * cfg.vocab_size
    total += readout_proj + readout_matmul
    return {
        "total_per_sequence": total,
        "per_token": total // max(1, L),
        "blocks": block_rows,
        "readout_projection": readout_proj,
        "readout_matmul": readout_matmul,
        "context_length": L,
        "note": "Analytical MAC estimate; ignores LayerNorm, GELU, softmax, dropout and bias adds.",
    }


def full_conv_reference_macs(cfg: ModelConfig) -> int:
    return int(estimate_macs(replace(cfg, variant="full_conv"))["total_per_sequence"])


def build_layer_table(model: SemanticConvPyramid, mac: Dict[str, Any]) -> List[Dict[str, int]]:
    rows = []
    for i, block in enumerate(model.blocks):
        rows.append(
            {
                "layer": i,
                "d_in": block.d_in,
                "d_conv": block.D,
                "d_out": block.d_out,
                "heads": block.attn.num_heads,
                "head_dim": block.attn.head_dim,
                "params": block.num_params,
                "macs": int(mac["blocks"][i]["total"]),
            }
        )
    return rows


def print_model_summary(
    model: SemanticConvPyramid,
    cfg: ModelConfig,
    layer_table: List[Dict[str, int]],
    mac: Dict[str, Any],
    ratio: float,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> None:
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print("=" * 104, flush=True)
    print(f"variant={cfg.variant}  d_model={cfg.d_model}  layers={cfg.num_layers}  "
          f"b(readout)={model.readout_out}  device={dev_name}  amp={amp_dtype if amp_dtype else 'fp32'}", flush=True)
    print("-" * 104, flush=True)
    print(f"{'layer':>5} {'d_in':>6} {'D_l':>6} {'d_out':>6} {'heads':>6} {'head_dim':>9} "
          f"{'params':>13} {'MACs/seq':>15}", flush=True)
    for row in layer_table:
        print(f"{row['layer']:>5} {row['d_in']:>6} {row['d_conv']:>6} {row['d_out']:>6} "
              f"{row['heads']:>6} {row['head_dim']:>9} {row['params']:>13,} {row['macs']:>15,}", flush=True)
    emb_params = count_parameters(model.tok_emb) + count_parameters(model.pos_emb)
    readout_params = count_parameters(model.readout)
    print("-" * 104, flush=True)
    print(f"embeddings: {emb_params:,}   readout({model.readout_in}->{model.readout_out}): {readout_params:,}   "
          f"total: {model.num_params:,}", flush=True)
    print(f"estimated forward MACs / sequence: {mac['total_per_sequence']:,} "
          f"({mac['per_token']:,} per token)   ratio vs full_conv: {ratio:.4f}x", flush=True)
    print("=" * 104, flush=True)


# ---------------------------------------------------------------------------
# Correctness checks
# ---------------------------------------------------------------------------

def run_self_checks(cfg: ModelConfig, device: torch.device, seed: int = 1234) -> int:
    """Shape, width, causality and future-leakage checks. Raises AssertionError on failure."""
    torch.manual_seed(seed)
    model = SemanticConvPyramid(cfg).to(device)
    model.eval()
    ins, outs, readout_in, readout_out = cfg.width_plan()
    checks: List[str] = []

    def ok(name: str, condition: bool, detail: str = "") -> None:
        if not condition:
            raise AssertionError(f"[FAIL] {name} {detail}")
        checks.append(name)
        print(f"  [check] OK  {name}", flush=True)

    seq_len = min(cfg.context_length, 128)
    x = torch.randint(0, cfg.vocab_size, (2, seq_len), device=device)

    block_inputs: Dict[int, Tuple[int, ...]] = {}
    attn_inputs: Dict[int, Tuple[int, ...]] = {}
    handles = []
    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_pre_hook(
            lambda _m, args, i=i: block_inputs.__setitem__(i, tuple(args[0].shape))))
        handles.append(block.attn.register_forward_pre_hook(
            lambda _m, args, i=i: attn_inputs.__setitem__(i, tuple(args[0].shape))))

    with torch.no_grad():
        out = model(x, collect_info=True)
    for handle in handles:
        handle.remove()

    ok("layer count", len(out.infos) == cfg.num_layers, f"{len(out.infos)} != {cfg.num_layers}")

    for i, info in enumerate(out.infos):
        block = model.blocks[i]
        d_in, d_out = ins[i], outs[i]
        D = d_in * cfg.expansion_ratio
        ok(f"block{i} input width schedule", info["d_in"] == d_in and info["h_in_shape"][-1] == d_in,
           f"info={info['h_in_shape']} expected d_in={d_in}")
        ok(f"block{i} hook sees schedule input", block_inputs.get(i, (None, None, None))[-1] == d_in)
        ok(f"block{i} conv feature width D_l", info["d_conv"] == D and info["c_shape"][-1] == D,
           f"c={info['c_shape']} expected D={D}")
        ok(f"block{i} attention runs inside D_l", info["attn_in_shape"][-1] == D and block.attn.qkv.in_features == D,
           f"attn_in={info['attn_in_shape']} qkv_in={block.attn.qkv.in_features}")
        ok(f"block{i} attention hook width", attn_inputs.get(i, (None, None, None))[-1] == D)
        ok(f"block{i} output width schedule", info["d_out"] == d_out and info["h_out_shape"][-1] == d_out,
           f"h_out={info['h_out_shape']} expected d_out={d_out}")
        if i + 1 < len(out.infos):
            ok(f"block{i}->block{i+1} compressed hand-off",
               out.infos[i + 1]["h_in_shape"] == info["h_out_shape"] and block_inputs[i + 1] == tuple(info["h_out_shape"]))
        ok(f"block{i} expand shape", block.expand.in_features == d_in and block.expand.out_features == D)
        ok(f"block{i} out_proj shape", block.out_proj.in_features == D and block.out_proj.out_features == d_out)
        ok(f"block{i} ffn stays in D_l",
           block.ffn[0].in_features == D and block.ffn[0].out_features == cfg.ffn_ratio * D and
           block.ffn[3].in_features == cfg.ffn_ratio * D and block.ffn[3].out_features == D)
        if d_in == d_out:
            ok(f"block{i} residual is Identity", isinstance(block.res_proj, nn.Identity))
        else:
            ok(f"block{i} residual is learned Linear",
               isinstance(block.res_proj, nn.Linear) and
               block.res_proj.in_features == d_in and block.res_proj.out_features == d_out)

    ok("final hidden width", out.final_width == outs[-1], f"{out.final_width} != {outs[-1]}")
    ok("readout weight is [vocab, readout_out]", tuple(model.readout.weight.shape) == (cfg.vocab_size, readout_out))
    if cfg.variant == "semantic_pyramid":
        ok("pyramid final state really is b", out.final_width == cfg.readout_width)
    if cfg.variant in ("semantic_pyramid", "full_conv_readout"):
        ok("low-dimensional E_out is really used", model.readout.weight.shape[1] == cfg.readout_width)
    ok("logits shape", tuple(out.logits.shape) == (2, seq_len, cfg.vocab_size))

    # --- depthwise convolution: exact causal formula and perturbation test ---
    conv = model.blocks[0].dwconv
    ok("conv has no symmetric padding", tuple(conv.conv.padding) == (0,) and conv.conv.kernel_size[0] == cfg.kernel_size)
    ok("conv is depthwise", conv.conv.groups == ins[0] and conv.conv.in_channels == ins[0] == conv.conv.out_channels)
    lc = min(seq_len, 32)
    z = torch.randn(1, lc, ins[0], device=device)
    with torch.no_grad():
        y = conv(z)
    k = conv.kernel_size
    w = conv.conv.weight[:, 0, :]  # [C, k]
    xp = F.pad(z.transpose(1, 2), (k - 1, 0))
    manual = conv.conv.bias.view(1, 1, -1).expand(1, lc, -1).clone()
    for t in range(k):
        manual = manual + xp[:, :, t:t + lc].transpose(1, 2) * w[:, t].view(1, 1, -1)
    ok("conv equals explicit left-padded causal conv", torch.allclose(y, manual, atol=1e-5, rtol=1e-4))

    j = lc // 2
    z2 = z.clone()
    z2[:, j, :] += 0.5
    with torch.no_grad():
        y2 = conv(z2)
    ok("conv prefix unaffected by future token", torch.allclose(y[:, :j], y2[:, :j], atol=1e-6, rtol=1e-6))
    ok("conv current position is affected", not torch.allclose(y[:, j], y2[:, j], atol=1e-7, rtol=1e-7))

    # --- attention causality ---
    attn = model.blocks[0].attn
    ok("attention declared causal", attn.is_causal is True)
    la = min(seq_len, 16)
    za = torch.randn(1, la, attn.dim, device=device)
    ja = la // 2
    za2 = za.clone()
    za2[:, ja, :] += 0.5
    with torch.no_grad():
        oa = attn(za)
        oa2 = attn(za2)
    ok("attention prefix unaffected by future token", torch.allclose(oa[:, :ja], oa2[:, :ja], atol=1e-6, rtol=1e-6))
    ok("attention current position is affected", not torch.allclose(oa[:, ja], oa2[:, ja], atol=1e-7, rtol=1e-7))

    # --- end-to-end future-information leak test ---
    je = seq_len // 2
    xe = torch.randint(0, cfg.vocab_size, (1, seq_len), device=device)
    xe2 = xe.clone()
    xe2[0, je] = (xe[0, je] + 1) % cfg.vocab_size
    with torch.no_grad():
        o1 = model(xe)
        o2 = model(xe2)
    ok("no future leak: logits before j are unchanged",
       torch.allclose(o1.logits[:, :je], o2.logits[:, :je], atol=1e-5, rtol=1e-5))
    ok("logits at j react to token j",
       not torch.allclose(o1.logits[:, je], o2.logits[:, je], atol=1e-7, rtol=1e-7))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [check] {len(checks)} checks passed for {cfg.variant} (b={readout_out})", flush=True)
    return len(checks)


# ---------------------------------------------------------------------------
# Training / evaluation / generation
# ---------------------------------------------------------------------------

def evaluate_loss(
    model: SemanticConvPyramid,
    batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    amp_dtype: Optional[torch.dtype],
) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in batches:
            with autocast_context(amp_dtype):
                out = model(x, y)
            total += float(out.loss.detach())
    if was_training:
        model.train()
    return total / max(1, len(batches))


@torch.no_grad()
def generate_text(
    model: SemanticConvPyramid,
    prompt_ids: Sequence[int],
    num_chars: int,
    context_length: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> List[int]:
    model.eval()
    device = next(model.parameters()).device
    if len(prompt_ids) == 0:
        prompt_ids = [0]
    idx = torch.tensor(list(prompt_ids), dtype=torch.long, device=device).unsqueeze(0)
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    for _ in range(num_chars):
        cond = idx[:, -context_length:]
        out = model(cond)
        logits = out.logits[:, -1, :].float()
        if temperature <= 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k and top_k < logits.shape[-1]:
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat([idx, next_id], dim=1)
    return [int(t) for t in idx[0].tolist()]


def save_checkpoint(path: Path, model: SemanticConvPyramid, cfg: ModelConfig, step: int, val_loss: float) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": asdict(cfg),
            "step": int(step),
            "val_loss": float(val_loss),
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # torch < 2.6
        return torch.load(path, map_location=device)


def write_summary_row(run_dir: Path, row: Dict[str, Any]) -> None:
    with open(run_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(row)


def default_run_name(cfg: ModelConfig) -> str:
    _, _, _, readout_out = cfg.width_plan()
    if cfg.variant == "full_conv":
        return "full_conv"
    return f"{cfg.variant}_b{readout_out}"


def run_experiment(
    mcfg: ModelConfig,
    tcfg: TrainConfig,
    args: argparse.Namespace,
    bundle: Optional[DataBundle] = None,
) -> Dict[str, Any]:
    set_seed(tcfg.seed)
    device = select_device(args.device)
    if bundle is None:
        bundle = load_data(tcfg.data_path, tcfg.seed)

    ins, outs, readout_in, readout_out = mcfg.width_plan()
    run_name = args.run_name or default_run_name(mcfg)
    if tcfg.smoke and not run_name.startswith("smoke_"):
        run_name = "smoke_" + run_name

    run_dir = Path(tcfg.out_root) / run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        if args.overwrite:
            shutil.rmtree(run_dir)
        else:
            raise SystemExit(f"Run directory already exists: {run_dir}. Use --overwrite or --run_name.")
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "vocab.json").write_text(
        json.dumps({"itos": bundle.itos, "stoi": bundle.stoi}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    amp_dtype, use_scaler = resolve_amp(args.amp, device)
    print(f"\n[run] {run_name} -> {run_dir}", flush=True)
    print(f"[data] {bundle.source_path} | train {bundle.train_chars:,} chars | val {bundle.val_chars:,} chars | "
          f"vocab {len(bundle.itos)} | split_index {bundle.split_index:,}", flush=True)
    print(f"[device] {device} | amp={amp_dtype if amp_dtype else 'fp32'} | grad_scaler={use_scaler}", flush=True)

    model = SemanticConvPyramid(mcfg).to(device)
    mac = estimate_macs(mcfg)
    ref_macs = full_conv_reference_macs(mcfg)
    ratio = mac["total_per_sequence"] / float(ref_macs)
    layer_table = build_layer_table(model, mac)
    print_model_summary(model, mcfg, layer_table, mac, ratio, device, amp_dtype)

    print("[self-check] running shape / causality / leakage checks ...", flush=True)
    n_checks = run_self_checks(mcfg, device=device)
    set_seed(tcfg.seed)  # checks consume RNG; restore the seed before training
    n_params = count_parameters(model)
    n_params_blocks = sum(count_parameters(b) for b in model.blocks)
    n_params_emb = count_parameters(model.tok_emb) + count_parameters(model.pos_emb)
    n_params_readout = count_parameters(model.readout)

    config_dump = {
        "run_name": run_name,
        "model": asdict(mcfg),
        "train": asdict(tcfg),
        "args": vars(args),
        "width_plan": {
            "d_in": ins,
            "d_conv": mcfg.conv_widths(),
            "d_out": outs,
            "readout_in": readout_in,
            "readout_out": readout_out,
        },
        "layers": layer_table,
        "params_total": n_params,
        "params_blocks": n_params_blocks,
        "params_embedding": n_params_emb,
        "params_readout": n_params_readout,
        "forward_macs": mac,
        "forward_macs_per_sequence": int(mac["total_per_sequence"]),
        "forward_macs_per_step": int(mac["total_per_sequence"]) * tcfg.batch_size,
        "full_conv_reference_macs": int(ref_macs),
        "compute_ratio_vs_full_conv": ratio,
        "self_checks_passed": n_checks,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "amp_dtype": str(amp_dtype) if amp_dtype else "fp32",
        "torch_version": torch.__version__,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "data": {
            "path": bundle.source_path,
            "split_index": bundle.split_index,
            "train_chars": bundle.train_chars,
            "val_chars": bundle.val_chars,
            "vocab_size": len(bundle.itos),
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config_dump, ensure_ascii=False, indent=2), encoding="utf-8")

    decay_params, no_decay_params = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": tcfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=tcfg.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    scaler = make_grad_scaler(use_scaler)
    print(f"[optim] parameters with decay: {sum(p.numel() for p in decay_params):,}; "
          f"without decay: {sum(p.numel() for p in no_decay_params):,}", flush=True)

    if len(bundle.train_ids) <= tcfg.context_length + 1:
        raise ValueError("Training split is too short for the requested context_length.")
    if len(bundle.val_ids) <= tcfg.context_length + 1:
        raise ValueError("Validation split is too short for the requested context_length.")

    train_starts = build_starts(
        len(bundle.train_ids), tcfg.context_length, tcfg.batch_size,
        tcfg.max_steps * tcfg.grad_accumulation, tcfg.seed,
    )
    val_starts = build_starts(
        len(bundle.val_ids), tcfg.context_length, tcfg.batch_size,
        tcfg.eval_batches, tcfg.seed + 1,
    )
    val_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for i in range(tcfg.eval_batches):
        x, y = make_batch(bundle.val_ids, val_starts[i], tcfg.context_length)
        val_batches.append((x.to(device), y.to(device)))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    metrics_f = open(run_dir / "metrics.jsonl", "w", encoding="utf-8")
    history: List[Dict[str, Any]] = []

    def log_row(row: Dict[str, Any]) -> None:
        history.append(row)
        metrics_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        metrics_f.flush()

    best_val = float("inf")
    best_step = 0
    tokens_seen = 0
    last_val = float("nan")
    train_elapsed = 0.0

    t_start = time.perf_counter()
    try:
        # step 0 evaluation
        val0 = evaluate_loss(model, val_batches, amp_dtype)
        sync_device(device)
        elapsed = time.perf_counter() - t_start
        last_val = val0
        best_val, best_step = val0, 0
        row0 = {
            "step": 0,
            "train_loss": None,
            "val_loss": val0,
            "learning_rate": 0.0,
            "tokens_seen": 0,
            "elapsed_sec": elapsed,
            "tokens_per_second": None,
            "peak_mem_mb": peak_mem_mb(device),
            "params_total": n_params,
            "forward_macs_per_seq": int(mac["total_per_sequence"]),
            "grad_norm": None,
            "phase": "init_eval",
        }
        log_row(row0)
        save_checkpoint(run_dir / "best.pt", model, mcfg, 0, val0)
        print(f"step     0 | val {val0:.4f} | tokens 0 | {elapsed:.1f}s | peak {peak_mem_mb(device)}", flush=True)

        for step in range(1, tcfg.max_steps + 1):
            model.train()
            lr = lr_at_step(step, tcfg.max_steps, tcfg.warmup_steps, tcfg.lr, tcfg.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            train_loss_sum = 0.0
            for micro in range(tcfg.grad_accumulation):
                starts = train_starts[(step - 1) * tcfg.grad_accumulation + micro]
                x, y = make_batch(bundle.train_ids, starts, tcfg.context_length)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with autocast_context(amp_dtype):
                    out = model(x, y)
                loss = out.loss
                train_loss_sum += float(loss.detach())
                scaled = loss / tcfg.grad_accumulation
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()

            if scaler is not None:
                scaler.unscale_(optimizer)
                grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
                optimizer.step()

            tokens_seen += tcfg.batch_size * tcfg.grad_accumulation * tcfg.context_length
            train_loss = train_loss_sum / tcfg.grad_accumulation
            if not math.isfinite(train_loss):
                raise RuntimeError(f"Non-finite training loss at step {step}: {train_loss}")

            do_eval = (step % tcfg.eval_interval == 0) or (step == tcfg.max_steps)
            val_loss = None
            if do_eval:
                val_loss = evaluate_loss(model, val_batches, amp_dtype)
                last_val = val_loss
                if val_loss < best_val - 1e-9:
                    best_val, best_step = val_loss, step
                    save_checkpoint(run_dir / "best.pt", model, mcfg, step, val_loss)
                model.train()

            sync_device(device)
            elapsed = time.perf_counter() - t_start
            grad_norm = float(grad_norm_t) if grad_norm_t is not None else None
            if grad_norm is not None and not math.isfinite(grad_norm):
                grad_norm = None
            row = {
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": lr,
                "tokens_seen": tokens_seen,
                "elapsed_sec": elapsed,
                "tokens_per_second": tokens_seen / elapsed if elapsed > 0 else None,
                "peak_mem_mb": peak_mem_mb(device),
                "params_total": n_params,
                "forward_macs_per_seq": int(mac["total_per_sequence"]),
                "grad_norm": grad_norm,
                "phase": "train",
            }
            log_row(row)

            if step % tcfg.log_interval == 0 or do_eval:
                val_text = f"{val_loss:.4f}" if val_loss is not None else "  -   "
                tps = tokens_seen / elapsed if elapsed > 0 else 0.0
                mem = peak_mem_mb(device)
                mem_text = f"{mem:,.0f}MB" if mem is not None else "CPU"
                print(f"step {step:5d} | train {train_loss:.4f} | val {val_text} | lr {lr:.2e} | "
                      f"{tps:,.0f} tok/s | {elapsed:6.1f}s | peak {mem_text}", flush=True)

        train_elapsed = time.perf_counter() - t_start
        peak = peak_mem_mb(device)
    except torch.cuda.OutOfMemoryError:
        print("\n[OOM] CUDA ran out of memory. Keep the model architecture, widths, convolution and "
              "context_length unchanged; lower --batch_size and raise --grad_accumulation by the same "
              "factor to keep the effective batch size.\n", flush=True)
        raise
    finally:
        metrics_f.close()

    save_checkpoint(run_dir / "final.pt", model, mcfg, tcfg.max_steps, last_val)

    # Qualitative sample from the best checkpoint (never a substitute for val loss).
    best = load_checkpoint(run_dir / "best.pt", device)
    model.load_state_dict(best["model_state"])
    prompt = "ROMEO:"
    prompt_ids = [bundle.stoi[ch] for ch in prompt if ch in bundle.stoi]
    if len(prompt_ids) < 2:
        prompt_ids = [bundle.stoi[bundle.itos[0]]] * 4
    gen_ids = generate_text(
        model, prompt_ids, tcfg.generate_chars, tcfg.context_length,
        tcfg.temperature, tcfg.top_k, tcfg.seed + 7,
    )
    gen_text = "".join(bundle.itos[i] for i in gen_ids)
    (run_dir / "samples.txt").write_text(
        f"prompt: {prompt!r}\n"
        f"temperature: {tcfg.temperature}  top_k: {tcfg.top_k}  chars: {tcfg.generate_chars}\n"
        f"best_step: {best['step']}  best_val_loss: {best['val_loss']:.6f}\n"
        f"{'-' * 70}\n{gen_text}\n",
        encoding="utf-8",
    )
    print(f"\n[sample] best step {best['step']} | val {best['val_loss']:.4f}", flush=True)
    print(gen_text[:240].replace("\n", "\\n"), flush=True)

    summary = {
        "run": run_name,
        "model": mcfg.variant,
        "readout_width": readout_out,
        "params_total": n_params,
        "params_blocks": n_params_blocks,
        "params_embedding": n_params_emb,
        "params_readout": n_params_readout,
        "forward_macs_per_sequence": int(mac["total_per_sequence"]),
        "forward_macs_per_token": int(mac["per_token"]),
        "compute_ratio_vs_full_conv": ratio,
        "best_val_loss": best_val,
        "best_step": best_step,
        "final_val_loss": last_val,
        "final_step": tcfg.max_steps,
        "tokens_seen": tokens_seen,
        "elapsed_sec": train_elapsed,
        "tokens_per_second": tokens_seen / train_elapsed if train_elapsed > 0 else None,
        "peak_mem_mb": peak,
        "amp_dtype": str(amp_dtype) if amp_dtype else "fp32",
        "device": str(device),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    write_summary_row(run_dir, summary)

    try:
        aggregate_results(Path(tcfg.out_root), no_plots=args.no_plots)
    except Exception as exc:  # aggregation must not destroy a finished run
        print(f"[warn] aggregation failed: {exc}", flush=True)

    print(f"[done] {run_name} | best val {best_val:.4f} @ step {best_step} | "
          f"final val {last_val:.4f} | {summary['tokens_per_second'] or 0:,.0f} tok/s | "
          f"peak {peak if peak is not None else 'CPU'} MB", flush=True)

    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# Aggregation and plots
# ---------------------------------------------------------------------------

def _read_first_csv_row(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                return row
    except Exception:
        return None
    return None


def aggregate_results(out_root: Path, no_plots: bool = False) -> None:
    if not out_root.exists():
        return
    run_dirs = sorted([d for d in out_root.iterdir() if d.is_dir() and (d / "metrics.jsonl").exists()])
    if not run_dirs:
        return

    rows: List[Dict[str, Any]] = []
    curves: List[Tuple[str, List[int], List[float], List[float]]] = []
    labels_seen: Dict[str, int] = {}

    for run_dir in run_dirs:
        summary = _read_first_csv_row(run_dir / "summary.csv")
        if summary is None:
            continue
        rows.append(summary)
        try:
            cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            variant = cfg["model"]["variant"]
            readout_out = cfg["width_plan"]["readout_out"]
        except Exception:
            variant, readout_out = summary.get("model", "?"), summary.get("readout_width", "?")
        label = f"{variant} | b={readout_out}"
        labels_seen[label] = labels_seen.get(label, 0) + 1
        if labels_seen[label] > 1:
            label = f"{label} | {run_dir.name}"

        steps: List[int] = []
        vals: List[float] = []
        times: List[float] = []
        with open(run_dir / "metrics.jsonl", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("val_loss") is None:
                    continue
                steps.append(int(row["step"]))
                vals.append(float(row["val_loss"]))
                times.append(float(row["elapsed_sec"]))
        if steps:
            curves.append((label, steps, vals, times))

    if rows:
        with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    if no_plots or not curves:
        return
    if not HAS_MATPLOTLIB:
        print("[warn] matplotlib not available; summary.csv was written but PNG plots were skipped.", flush=True)
        return

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for label, steps, vals, _ in curves:
        ax.plot(steps, vals, marker="o", markersize=2.8, linewidth=1.4, label=label)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("validation loss")
    ax.set_title("Validation loss vs. step (Tiny Shakespeare, char-level)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_root / "val_loss_vs_step.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for label, _, vals, times in curves:
        ax.plot(times, vals, marker="o", markersize=2.8, linewidth=1.4, label=label)
    ax.set_xlabel("actual elapsed training time (seconds)")
    ax.set_ylabel("validation loss")
    ax.set_title("Validation loss vs. actual elapsed time")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_root / "val_loss_vs_elapsed.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Semantic convolutional width-pyramid character language model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_path", type=str, default="input.txt")
    p.add_argument("--out_root", type=str, default="runs")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--model", choices=VARIANTS, default="semantic_pyramid")
    p.add_argument("--readout_width", type=int, default=16, help="b for pyramid / full_conv_readout")
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--context_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accumulation", type=int, default=2)
    p.add_argument("--max_steps", type=int, default=1500)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--eval_batches", type=int, default=50)
    p.add_argument("--kernel_size", type=int, default=3)
    p.add_argument("--expansion_ratio", type=int, default=2)
    p.add_argument("--ffn_ratio", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--log_interval", type=int, default=25)
    p.add_argument("--generate_chars", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--smoke_test", action="store_true", help="10 optimizer steps, 4 eval batches, 40 generated chars")
    p.add_argument("--smoke_all", action="store_true", help="10-step smoke test for all five required configurations")
    p.add_argument("--checks_only", action="store_true", help="run shape/causality/leakage checks and exit")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no_plots", action="store_true")
    return p


def build_model_config(
    args: argparse.Namespace,
    vocab_size: int,
    variant: Optional[str] = None,
    readout_width: Optional[int] = None,
) -> ModelConfig:
    variant = variant or args.model
    b = args.readout_width if readout_width is None else readout_width
    if variant == "full_conv":
        b = args.d_model
    if b < 1 or b > args.d_model:
        raise SystemExit(f"--readout_width must be in [1, {args.d_model}], got {b}")
    return ModelConfig(
        variant=variant,
        vocab_size=vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        readout_width=b,
        expansion_ratio=args.expansion_ratio,
        ffn_ratio=args.ffn_ratio,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
    )


def build_train_config(args: argparse.Namespace, smoke: bool) -> TrainConfig:
    return TrainConfig(
        data_path=args.data_path,
        out_root=args.out_root,
        context_length=args.context_length,
        batch_size=args.batch_size,
        grad_accumulation=args.grad_accumulation,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        log_interval=args.log_interval,
        generate_chars=args.generate_chars,
        temperature=args.temperature,
        top_k=args.top_k,
        smoke=smoke,
    )


def apply_smoke_defaults(args: argparse.Namespace) -> None:
    args.max_steps = 10
    args.eval_interval = 10
    args.eval_batches = min(args.eval_batches, 4)
    args.generate_chars = 40
    args.log_interval = 5
    if args.out_root == "runs":
        args.out_root = "runs_smoke"


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)

    if args.smoke_all:
        args.smoke_test = True
    if args.smoke_test:
        apply_smoke_defaults(args)

    if args.checks_only:
        device = select_device(args.device)
        if Path(args.data_path).is_file():
            bundle = load_data(args.data_path, args.seed)
            vocab_size = len(bundle.itos)
        else:
            vocab_size = 65
            print("[checks] data_path not found; using a dummy vocab_size=65 for shape checks.", flush=True)
        mcfg = build_model_config(args, vocab_size)
        print(f"[checks] variant={mcfg.variant} b={mcfg.readout_width} device={device}", flush=True)
        n = run_self_checks(mcfg, device=device)
        print(f"[checks] PASS: {n} checks for {mcfg.variant} (b={mcfg.readout_width})", flush=True)
        return

    if not Path(args.data_path).is_file():
        raise SystemExit(f"Data file not found: {Path(args.data_path).resolve()}")
    bundle = load_data(args.data_path, args.seed)
    print(f"[data] {bundle.source_path} | train {bundle.train_chars:,} | val {bundle.val_chars:,} | "
          f"vocab {len(bundle.itos)} | split {bundle.split_index:,}", flush=True)

    if args.smoke_all:
        args.run_name = None
        configurations = [
            ("semantic_pyramid", 16),
            ("semantic_pyramid", 4),
            ("full_conv", 256),
            ("full_conv_readout", 16),
            ("full_conv_readout", 4),
        ]
        for variant, b in configurations:
            mcfg = build_model_config(args, len(bundle.itos), variant=variant, readout_width=b)
            tcfg = build_train_config(args, smoke=True)
            summary = run_experiment(mcfg, tcfg, args, bundle=bundle)
            print(f"[smoke] {variant} b={summary['readout_width']} | best val {summary['best_val_loss']:.4f} | "
                  f"{summary['tokens_per_second']:,.0f} tok/s", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"\n[smoke_all] finished; aggregate summary: {Path(args.out_root) / 'summary.csv'}", flush=True)
        return

    mcfg = build_model_config(args, len(bundle.itos))
    tcfg = build_train_config(args, smoke=args.smoke_test)
    run_experiment(mcfg, tcfg, args, bundle=bundle)


if __name__ == "__main__":
    main()
