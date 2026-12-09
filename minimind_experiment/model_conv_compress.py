"""Conv-compress Transformer draft (no training).

Per block, in order:
  1. conv layer on the current token's d-dim feature vector:
       kernel=65, stride=1, no padding; output is exactly d-64,
       followed by a linear MLP transform back to d;
  2. standard causal multi-head attention at width d, using the conv
     outputs of all tokens in this block;
  3. one-layer MLP that shrinks d -> d-64.

Head count is not fixed: heads = d // 64, so head_dim is always 64.
With 8 blocks: 1024 -> 960 -> 896 -> ... -> 512 (d/2).
"""
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import RMSNorm, CausalAttention, RotaryEmbedding


class ConvCompressBlock(nn.Module):
    def __init__(self, d: int, conv_kernel: int = 65, head_dim: int = 64):
        super().__init__()
        if d % head_dim != 0:
            raise ValueError(f"d={d} not divisible by head_dim={head_dim}")
        self.d = d
        self.conv_kernel = conv_kernel
        self.width_step = conv_kernel - 1          # kernel=65 -> reduce by 64
        self.conv_width = d - self.width_step       # valid conv output
        self.head_dim = head_dim
        self.heads = d // head_dim
        self.d_out = d - self.width_step

        self.norm1 = RMSNorm(d)
        # one kernel shared across tokens, sliding along the feature axis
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

        # per-token feature-axis conv: [B*L, 1, d] -> [B*L, 1, d-64]
        z = r.reshape(B * L, 1, d)
        z = self.conv(z)
        z = z.reshape(B, L, self.conv_width)
        c = h + self.conv_proj(F.gelu(z))       # conv MLP back to d

        # standard causal attention on the conv outputs of all tokens
        a = c + self.attn(self.norm2(c), rope)

        # one-layer MLP shrinks the residual width
        return self.shrink(self.norm3(a))


class ConvCompressTransformer(nn.Module):
    def __init__(self, vocab_size: int = 6400, context_length: int = 1024,
                 num_layers: int = 8, conv_kernel: int = 65,
                 head_dim: int = 64, rope_theta: int = 10000):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.conv_kernel = conv_kernel
        self.width_step = conv_kernel - 1
        self.head_dim = head_dim
        self.in_widths = [1024 - self.width_step * i for i in range(num_layers)]
        self.out_widths = [w - self.width_step for w in self.in_widths]
        self.final_width = self.out_widths[-1]
        self.rope = RotaryEmbedding(head_dim, context_length, rope_theta)
        self.tok_emb = nn.Embedding(vocab_size, 1024)
        self.blocks = nn.ModuleList([
            ConvCompressBlock(d, conv_kernel, head_dim) for d in self.in_widths
        ])
        self.norm_f = RMSNorm(self.final_width)
        self.out_weight = nn.Parameter(torch.empty(vocab_size, self.final_width))
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.out_weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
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


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def block_table(model: ConvCompressTransformer) -> List[Dict[str, int]]:
    rows = []
    for i, b in enumerate(model.blocks):
        rows.append(dict(layer=i, d_in=b.d, conv_out=b.conv_width,
                         d_attn=b.d, heads=b.heads, head_dim=b.head_dim,
                         d_out=b.d_out,
                         params=sum(p.numel() for p in b.parameters())))
    return rows


def mac_estimate(model: ConvCompressTransformer) -> Dict[str, int]:
    L = model.context_length
    total = 0
    rows = []
    for b in model.blocks:
        d = b.d
        conv = L * b.conv_kernel * b.conv_width
        conv_proj = L * b.conv_width * d
        attn = 4 * L * d * d + 2 * L * L * d
        shrink = L * d * b.d_out
        block = conv + conv_proj + attn + shrink
        rows.append(dict(layer=len(rows), d=d, mac=block,
                         conv=conv, conv_proj=conv_proj, attn=attn, shrink=shrink))
        total += block
    total += L * model.vocab_size * model.final_width
    return dict(blocks=rows, total=total,
                readout=L * model.vocab_size * model.final_width)


if __name__ == "__main__":
    m = ConvCompressTransformer()
    print("widths", m.in_widths, "->", m.final_width)
    print("params", count_params(m))
    for r in block_table(m):
        print(r)
    print("mac", mac_estimate(m)["total"])
    x = torch.randint(0, 6400, (1, 1024))
    logits, _ = m(x)
    print("logits", tuple(logits.shape))
