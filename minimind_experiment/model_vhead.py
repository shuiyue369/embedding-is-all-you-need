"""Per-head V convolution model (draft, no training).

Attention first produces the softmax-weighted V for each head.  A separate
1-D convolution is then applied *inside each head's V vector* (feature axis,
not the token axis).  One independent kernel per head; heads are concatenated
after convolution.  The convolution output is followed by a SwiGLU MLP only
(no additional attention).  The residual stream is compressed d -> d/2 at
three stage boundaries.

Width schedule: 4 blocks at 1024, 4 at 512, 4 at 256, then 256 -> 128.
Every block has exactly one V convolution.  No D=2d, no expand.
"""
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import RMSNorm, SwiGLU, RotaryEmbedding, ffn_hidden


class HeadVConv(nn.Module):
    """One independent 1-D kernel per attention head, along head_dim."""
    def __init__(self, heads: int, head_dim: int, kernel_size: int = 3):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.kernel_size = kernel_size
        # channels = heads; each channel is one head's V vector, length=head_dim
        self.conv = nn.Conv1d(heads, heads, kernel_size, groups=heads,
                              padding=kernel_size // 2, bias=False)
        nn.init.normal_(self.conv.weight, std=1.0 / (kernel_size ** 0.5))

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        # v: [B, H, L, hd] -> conv over hd for each (B,L,H)
        B, H, L, hd = v.shape
        z = v.permute(0, 2, 1, 3).reshape(B * L, H, hd)
        z = self.conv(z)
        z = z.reshape(B, L, H, hd).permute(0, 2, 1, 3).contiguous()
        return z


class HeadVAttention(nn.Module):
    """Causal MHA that returns the per-head weighted V, before output proj."""
    def __init__(self, d: int, heads: int, head_dim: int):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        q, k = rope(q, k)
        # this is softmax(QK^T / sqrt(d)) @ V, per head
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)


class VConvBlock(nn.Module):
    def __init__(self, d: int, heads: int = 16, kernel_size: int = 3):
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d={d} is not divisible by heads={heads}")
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.kernel_size = kernel_size
        self.ffn_hidden = ffn_hidden(d)

        self.norm1 = RMSNorm(d)
        self.attn = HeadVAttention(d, self.heads, self.head_dim)
        self.vconv = HeadVConv(self.heads, self.head_dim, kernel_size)
        self.norm2 = RMSNorm(d)
        self.mlp = SwiGLU(d, self.ffn_hidden)
        self.out_proj = nn.Linear(d, d, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for lin in (self.attn.q_proj, self.attn.k_proj, self.attn.v_proj,
                    self.mlp.w1, self.mlp.w3, self.mlp.w2):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=1.0 / (self.d ** 0.5))

    def forward(self, h: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        r = self.norm1(h)
        v = self.attn(r, rope)              # [B,H,L,hd] weighted V
        z = self.vconv(v)                    # per-head feature conv
        z = z.transpose(1, 2).reshape(h.shape[0], h.shape[1], self.d)
        c = F.gelu(z)
        u = self.mlp(self.norm2(c))
        return h + self.out_proj(u)


class TrunkCompression(nn.Module):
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


class VHeadConvTrunk(nn.Module):
    def __init__(self, vocab_size: int = 6400, context_length: int = 1024,
                 head_dim: int = 64, rope_theta: int = 10000,
                 kernel_size: int = 3):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.head_dim = head_dim
        self.kernel_size = kernel_size
        self.widths = [1024] * 4 + [512] * 4 + [256] * 4
        self.heads = 16
        self.head_dims = [d // self.heads for d in (1024, 512, 256)]
        self.ropes = nn.ModuleList([
            RotaryEmbedding(hd, context_length, rope_theta) for hd in self.head_dims
        ])
        self.tok_emb = nn.Embedding(vocab_size, 1024)
        self.blocks = nn.ModuleList([
            VConvBlock(d, heads=self.heads, kernel_size=kernel_size) for d in self.widths
        ])
        self.compressions = nn.ModuleList([
            TrunkCompression(1024), TrunkCompression(512), TrunkCompression(256)
        ])
        self.norm_f = RMSNorm(128)
        self.out_weight = nn.Parameter(torch.empty(vocab_size, 128))
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.out_weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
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


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def block_table(model: VHeadConvTrunk) -> List[Dict[str, int]]:
    out = []
    for i, b in enumerate(model.blocks):
        out.append(dict(layer=i, d=b.d, heads=b.heads, head_dim=b.head_dim,
                        conv_kernel=b.kernel_size, ffn_hidden=b.ffn_hidden,
                        params=sum(p.numel() for p in b.parameters())))
    return out


def mac_estimate(model: VHeadConvTrunk) -> Dict[str, int]:
    L = model.context_length
    total = 0
    rows = []
    for b in model.blocks:
        d, h = b.d, b.ffn_hidden
        qkv = 3 * L * d * d
        qk = 2 * L * L * d
        av = 2 * L * L * d
        vconv = L * b.heads * b.head_dim * b.kernel_size
        mlp = 3 * L * d * h
        out = L * d * d
        block = qkv + qk + av + vconv + mlp + out
        rows.append(dict(layer=len(rows), d=d, mac=block, qkv=qkv, qk=qk,
                         av=av, vconv=vconv, mlp=mlp, out=out))
        total += block
    for c in model.compressions:
        total += L * c.d_in * c.d_out
    head = L * model.vocab_size * 128
    total += head
    return dict(blocks=rows, total=total, readout=head)


if __name__ == "__main__":
    m = VHeadConvTrunk()
    print("params", count_params(m))
    for r in block_table(m):
        print(r)
    print("mac", mac_estimate(m)["total"])
    x = torch.randint(0, 6400, (1, 1024))
    logits, _ = m(x)
    print("logits", tuple(logits.shape))
