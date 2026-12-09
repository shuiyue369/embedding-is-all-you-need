"""Three-stage convolutional-trunk model (no training).

Design requested by the user:
  embedding 1024
  -> 4 baseline-style blocks at 1024
  -> trunk MLP compression 1024 -> 512
  -> 4 baseline-style blocks at 512
  -> trunk MLP compression 512 -> 256
  -> 4 baseline-style blocks at 256
  -> trunk MLP compression 256 -> 128
  -> final RMSNorm(128) -> independent E_out[6400,128]

Each block:
  r = norm1(h)
  z = causal depthwise conv(r)        # width d, kernel 3, left pad 2
  c = GELU(z)
  c = c + attention(norm2(c))         # baseline-style attention at d
  c = c + SwiGLU(norm3(c))            # baseline-style FFN at d
  h = h + out_proj(c)                 # residual branch

There is no D=2d, no expand, no per-block width change.  Width changes only
at the three stage boundaries through the trunk compression projection.
"""
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import RMSNorm, CausalAttention, SwiGLU, RotaryEmbedding, ffn_hidden


class ConvTrunkBlock(nn.Module):
    def __init__(self, d: int, heads: int, head_dim: int = 64, kernel_size: int = 3):
        super().__init__()
        self.d = d
        self.kernel_size = kernel_size
        self.heads = heads
        self.head_dim = head_dim
        self.ffn_hidden = ffn_hidden(d)

        self.norm1 = RMSNorm(d)
        self.dwconv = nn.Conv1d(d, d, kernel_size, groups=d, bias=False, padding=0)
        self.norm2 = RMSNorm(d)
        self.attn = CausalAttention(d, heads, head_dim)
        self.norm3 = RMSNorm(d)
        self.ffn = SwiGLU(d, self.ffn_hidden)
        self.out_proj = nn.Linear(d, d, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.dwconv.weight, std=1.0 / (self.kernel_size ** 0.5))
        nn.init.normal_(self.out_proj.weight, std=1.0 / (self.d ** 0.5))
        for lin in (self.ffn.w1, self.ffn.w3, self.ffn.w2):
            nn.init.normal_(lin.weight, std=0.02)

    def forward(self, h: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        r = self.norm1(h)
        y = r.transpose(1, 2)
        y = F.pad(y, (self.kernel_size - 1, 0))
        z = self.dwconv(y).transpose(1, 2)
        c = F.gelu(z)
        c = c + self.attn(self.norm2(c), rope)
        c = c + self.ffn(self.norm3(c))
        return h + self.out_proj(c)


class TrunkCompression(nn.Module):
    """The separate trunk MLP that halves the residual width."""
    def __init__(self, d_in: int):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_in // 2
        self.norm = RMSNorm(d_in)
        self.proj = nn.Linear(d_in, self.d_out, bias=False)
        nn.init.normal_(self.proj.weight, std=1.0 / (d_in ** 0.5))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(h))


class ConvTrunk3(nn.Module):
    def __init__(self, vocab_size: int = 6400, context_length: int = 1024,
                 d_model: int = 1024, head_dim: int = 64, rope_theta: int = 10000):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, context_length=context_length,
                        d_model=d_model, head_dim=head_dim, rope_theta=rope_theta,
                        widths=[1024, 1024, 1024, 1024, 512, 512, 512, 512,
                                256, 256, 256, 256], final_width=128)
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.head_dim = head_dim
        self.rope = RotaryEmbedding(head_dim, context_length, rope_theta)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList()
        self.compressions = nn.ModuleList()
        widths = [1024] * 4 + [512] * 4 + [256] * 4
        for stage in range(3):
            d = widths[stage * 4]
            heads = d // head_dim
            for _ in range(4):
                self.blocks.append(ConvTrunkBlock(d, heads, head_dim))
            self.compressions.append(TrunkCompression(d))
        self.norm_f = RMSNorm(128)
        self.out_weight = nn.Parameter(torch.empty(vocab_size, 128))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.out_weight, std=0.02)

    def set_activation_checkpoint(self, enabled: bool) -> None:
        self.activation_checkpoint = bool(enabled)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        h = self.tok_emb(idx)
        bi = 0
        for stage in range(3):
            for _ in range(4):
                h = self.blocks[bi](h, self.rope)
                bi += 1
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


def block_table(model: ConvTrunk3) -> List[Dict[str, int]]:
    rows = []
    for i, b in enumerate(model.blocks):
        rows.append(dict(layer=i, d=b.d, m=1, conv_channels=b.d, width=b.d,
                         heads=b.heads, ffn_hidden=b.ffn_hidden,
                         params=sum(p.numel() for p in b.parameters())))
    return rows


def mac_estimate(model: ConvTrunk3) -> Dict[str, int]:
    L = model.context_length
    rows = []
    total = 0
    for b in model.blocks:
        d, h = b.d, b.ffn_hidden
        conv = L * b.kernel_size * d
        attn = 4 * L * d * d + 2 * L * L * d
        ffn = 3 * L * d * h
        out = L * d * d
        block = conv + attn + ffn + out
        rows.append(dict(layer=len(rows), d=d, mac=block,
                         conv=conv, attn=attn, ffn=ffn, out=out))
        total += block
    for c in model.compressions:
        total += L * c.d_in * c.d_out
    total += L * model.vocab_size * 128
    return dict(blocks=rows, total=total, readout=L * model.vocab_size * 128)


if __name__ == "__main__":
    m = ConvTrunk3()
    print("params", count_params(m))
    for r in block_table(m):
        print(r)
    mac = mac_estimate(m)
    print("mac", mac["total"])
    x = torch.randint(0, 6400, (1, 1024))
    logits, _ = m(x)
    print("logits", tuple(logits.shape))
