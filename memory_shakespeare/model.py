# -*- coding: utf-8 -*-
"""BaselineGPT and MemoryGPT: two char-level causal LMs with ~804K parameters.

BaselineGPT follows the nanoGPT small Shakespeare configuration exactly
(804,096 parameters).

MemoryGPT keeps the residual stream at d = n^2 = 64 (the small activation
code) and uses per-layer convolutional memory modules:

  * the 196 x 196 memory matrix M1 is a learned *image*;
  * the token's 8 x 8 activation code is used as the *filter* that scans M1
    with stride 4, producing a 48 x 48 response map;
  * GELU;
  * a 41 x 41 learned readout kernel reduces the response map to 8 x 8.

Both convolutions are exact correlations; they are evaluated as im2col
matrix products, which is the same arithmetic (verified against a literal
conv2d reference in the tests).
"""

import json
import math
import os
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

BASELINE_PARAMS = 804096
MEMORY_PARAMS = 800862
EXPECTED_PARAMS = {"baseline": BASELINE_PARAMS, "memory": MEMORY_PARAMS}
VOCAB_SIZE = 65
BLOCK_SIZE = 64
LN_EPS = 1e-5
PACK_TOKENS = os.environ.get("PACK_TOKENS", "0") == "1"
READOUT = os.environ.get("READOUT", "toeplitz")
# "attn_first" = original order (attention -> memory)
# "mem_first"  = memory -> attention (attention sees the memory output)
ORDER = os.environ.get("ORDER", "attn_first")


@dataclass
class BaselineConfig:
    vocab_size: int = VOCAB_SIZE
    block_size: int = BLOCK_SIZE
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    mlp_hidden: int = 0          # 0 -> 4 * n_embd (spec default); set explicitly for controls
    d_attn: int = 0              # attention inner width; 0 -> n_embd

    def __post_init__(self):
        assert (self.d_attn or self.n_embd) % self.n_head == 0
        assert self.n_layer > 0
        assert self.mlp_hidden >= 0


@dataclass
class MemoryConfig:
    vocab_size: int = VOCAB_SIZE
    block_size: int = BLOCK_SIZE
    n: int = 8
    m: int = 196
    stride: int = 4
    n_layer: int = 14
    n_head: int = 4
    dropout: float = 0.0
    n_channel: int = 1          # number of independent memory responses per code
    latent_mult: int = 0        # 0 = no latent MLP; else hidden = latent_mult * n_channel
    d_attn: int = 0             # attention inner width; 0 -> n*n (residual width is unchanged)
    latent_layers: int = 2      # 2 = C->4C->C, 3 = C->4C->4C->C (applied inside the response map)
    write_bias: str = "none"    # none | demean | plain  (constant component of the memory write)

    def __post_init__(self):
        assert self.n > 0
        assert self.m > self.n
        assert self.stride >= 1
        assert (self.d_attn or self.n * self.n) % self.n_head == 0
        assert self.n_layer > 0
        assert self.n_channel >= 1
        assert self.latent_mult >= 0
        assert (self.m - self.n) // self.stride + 1 >= self.n, "response map too small"
        if self.stride > self.n:
            assert self.coverage < 1.0 or self.coverage == 1.0

    @property
    def d_model(self):
        return self.n * self.n

    @property
    def coverage(self):
        """Fraction of M1 pixels that any scan window touches."""
        s = (self.m - self.n) // self.stride + 1
        if self.stride >= self.n:
            covered = s * self.n                      # windows never overlap
        else:
            covered = (s - 1) * self.stride + self.n  # overlapping, contiguous
        return min(1.0, (covered / self.m) ** 2)

    @property
    def dead_params(self):
        return int(round((1.0 - self.coverage) * self.n_layer * self.m * self.m))

    @property
    def s(self):
        """Side length of the response map."""
        return (self.m - self.n) // self.stride + 1

    @property
    def r(self):
        """Side length of the readout kernel."""
        return self.s - self.n + 1


class LayerNorm(nn.Module):
    """LayerNorm with a learnable weight and no bias."""

    def __init__(self, ndim, eps=LN_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, None, self.eps)


class CausalSelfAttention(nn.Module):
    """Multi-head causal attention, fused QKV, no bias, no dropout.

    d_attn lets the attention run on a wider (or narrower) inner width than the
    residual stream: q/k/v have d_attn channels each, and the output projects
    d_attn back to d_model.
    """

    def __init__(self, d_model, n_head, d_attn=None):
        super().__init__()
        d_attn = d_attn or d_model
        assert d_attn % n_head == 0
        self.n_head = n_head
        self.d_model = d_model
        self.d_attn = d_attn
        self.c_attn = nn.Linear(d_model, 3 * d_attn, bias=False)
        self.c_proj = nn.Linear(d_attn, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        hs = self.d_attn // self.n_head
        q, k, v = self.c_attn(x).split(self.d_attn, dim=2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, self.d_attn)
        return self.c_proj(y)


class BaselineMLP(nn.Module):
    def __init__(self, n_embd, hidden=None):
        super().__init__()
        hidden = hidden or 4 * n_embd
        self.c_fc = nn.Linear(n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="none"))


class BaselineBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head,
                                        getattr(cfg, "d_attn", 0) or cfg.n_embd)
        self.ln_2 = LayerNorm(cfg.n_embd)
        self.mlp = BaselineMLP(cfg.n_embd, cfg.mlp_hidden or 4 * cfg.n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class BaselineGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([BaselineBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.n_embd)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                std = 0.02 / math.sqrt(2 * cfg.n_layer)
                nn.init.normal_(p, mean=0.0, std=std)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        assert T <= self.cfg.block_size
        pos = torch.arange(T, device=idx.device, dtype=torch.long)
        x = self.token_embedding(idx) + self.position_embedding(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return x @ self.token_embedding.weight.t()


class MemoryBlock(nn.Module):
    """Small-code attention followed by a convolutional memory module.

    The per-channel memory images M1[c] are scanned by the token's activation
    code (the code is the filter), producing C response maps; GELU; an optional
    zero-initialised 1x1-conv MLP applied inside the response map; readout by
    M2[c]; the C readouts are summed and divided by sqrt(C).
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.n = cfg.n
        self.m = cfg.m
        self.stride = cfg.stride
        self.s = cfg.s
        self.r = cfg.r
        self.C = cfg.n_channel
        self.latent_mult = cfg.latent_mult
        self.ln_1 = LayerNorm(d)
        self.attn = CausalSelfAttention(d, cfg.n_head, getattr(cfg, "d_attn", 0) or d)
        self.ln_2 = LayerNorm(d)
        self.M1 = nn.Parameter(torch.empty(self.C, 1, cfg.m, cfg.m))
        self.M2 = nn.Parameter(torch.empty(self.C, 1, self.r, self.r))
        nn.init.normal_(self.M1, mean=0.0, std=1.0 / cfg.n)
        nn.init.normal_(self.M2, mean=0.0, std=1.0 / self.r)
        self.register_buffer("_toeplitz_idx", self._build_toeplitz_index(), persistent=False)
        self.latent_mid = nn.ModuleList()
        if self.latent_mult:
            hidden = self.C * self.latent_mult
            self.latent_1 = nn.Conv2d(self.C, hidden, 1, bias=True)
            self.latent_2 = nn.Conv2d(hidden, self.C, 1, bias=True)
            nn.init.normal_(self.latent_1.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.latent_1.bias)
            nn.init.zeros_(self.latent_2.weight)
            nn.init.zeros_(self.latent_2.bias)
            for _ in range(max(0, getattr(cfg, "latent_layers", 2) - 2)):
                mid = nn.Conv2d(hidden, hidden, 1, bias=True)
                nn.init.normal_(mid.weight, mean=0.0, std=0.02)
                nn.init.zeros_(mid.bias)
                self.latent_mid.append(mid)
        self.gamma = nn.Parameter(torch.tensor(0.1))
        self.write_bias = getattr(cfg, "write_bias", "none")
        assert self.write_bias in ("none", "demean", "plain"), self.write_bias
        if self.write_bias != "none":
            self.b = nn.Parameter(torch.zeros(d))
        if self.write_bias == "demean":
            self.register_buffer("r_mean", torch.zeros(d))

    def _build_toeplitz_index(self):
        """Flat indices that scatter the r x r readout weights into an [s^2, n^2] matrix."""
        s, r, n = self.s, self.r, self.n
        a = torch.arange(r)
        b = torch.arange(r)
        i = torch.arange(n)
        j = torch.arange(n)
        rows = ((a[:, None, None, None] + i[None, None, :, None]) * s
                + (b[None, :, None, None] + j[None, None, None, :]))
        cols = (i[None, None, :, None] * n + j[None, None, None, :]).expand_as(rows)
        return (rows * (n * n) + cols).reshape(-1)

    def _readout_toeplitz(self, hidden, BT):
        """Readout as one GEMM: out = R @ T, with T built from the r x r kernel."""
        s2, n2 = self.s * self.s, self.n * self.n
        flat = torch.zeros(s2 * n2, device=hidden.device, dtype=hidden.dtype)
        values = self.M2.reshape(-1, 1).expand(-1, n2).reshape(-1).to(flat.dtype)
        flat[self._toeplitz_idx] = values
        T = flat.view(s2, n2)
        out = hidden.reshape(BT, s2) @ T
        return (out / math.sqrt(self.C)).reshape(BT, 1, self.n, self.n)

    def _scan(self, z):
        """Correlate every memory image with the token's code as the filter."""
        B, T, _ = z.shape
        BT = B * T
        filters = z.reshape(BT, self.n * self.n)
        feats = []
        for c in range(self.C):
            patches = F.unfold(self.M1[c:c + 1], kernel_size=self.n, stride=self.stride)[0]
            feats.append(filters @ patches)
        feat = torch.stack(feats, dim=1).reshape(BT, self.C, self.s, self.s)
        return feat, B, T

    def _readout(self, hidden, BT):
        """Apply the learned r x r readout kernel of every channel and sum them.

        One batched cuDNN convolution over all B*T response maps; the channels
        are depthwise (groups=C) and summed afterwards.  The previous
        unfold+bmm version issued B*T tiny gemvs (768 per layer per step) and
        accounted for ~34 of the 42 ms a block needed on a 4090.
        """
        # fp32 is ~2.2x faster than fp16 here: with a single input channel
        # cuDNN cannot use tensor cores, and the fp16 path is conversion bound.
        if self.C == 1 and READOUT == "toeplitz":
            return self._readout_toeplitz(hidden, BT).to(hidden.dtype)
        if self.C == 1 and PACK_TOKENS:
            # One image whose "channels" are the tokens, one shared kernel per
            # group: a single grouped convolution instead of batched conv.
            h = hidden.float().permute(1, 0, 2, 3).contiguous()
            w = self.M2.float().reshape(1, 1, self.r, self.r).expand(BT, 1, self.r, self.r)
            out = F.conv2d(h, w, stride=1, groups=BT)
            out = out.permute(1, 0, 2, 3) / math.sqrt(self.C)
        else:
            out = F.conv2d(hidden.float(), self.M2.float(), stride=1, groups=self.C)
            out = out.sum(dim=1, keepdim=True) / math.sqrt(self.C)
        return out.to(hidden.dtype).reshape(BT, 1, self.n, self.n)

    def memory_forward(self, z):
        """z: [B, T, n*n] -> (readout [B, T, n*n], response maps, hidden)."""
        feat, B, T = self._scan(z)
        hidden = F.gelu(feat, approximate="none")
        if self.latent_mult:
            act = F.gelu(self.latent_1(hidden), approximate="none")
            for mid in self.latent_mid:
                act = F.gelu(mid(act), approximate="none")
            hidden = hidden + self.latent_2(act)
        out = self._readout(hidden, B * T)
        return out.reshape(B, T, self.n * self.n), feat, hidden

    def memory_forward_reference(self, z):
        """Literal per-token conv2d implementation (single channel, no latent MLP)."""
        assert self.C == 1 and not self.latent_mult
        B, T, C = z.shape
        outs = []
        for b in range(B):
            for t in range(T):
                code = z[b, t].reshape(1, 1, self.n, self.n)
                feat = F.conv2d(self.M1[0:1], code, stride=self.stride)
                hidden = F.gelu(feat, approximate="none")
                out = F.conv2d(hidden, self.M2[0:1])
                outs.append(out.reshape(-1))
        return torch.stack(outs).reshape(B, T, C)

    def forward(self, x, eta_attn, eta_mem):
        if ORDER == "mem_first":
            # memory first: attention then runs on the memory-enhanced stream
            m, _, _ = self.memory_forward(self.ln_2(x))
            u = x + eta_mem * self.gamma * m
            return u + eta_attn * self.attn(self.ln_1(u))
        u = x + eta_attn * self.attn(self.ln_1(x))
        z = self.ln_2(u)
        r, _, _ = self.memory_forward(z)
        if self.write_bias == "demean":
            if self.training:
                mu = r.mean(dim=(0, 1), keepdim=True).detach()
                with torch.no_grad():
                    self.r_mean.mul_(0.99).add_(mu.reshape(-1) * 0.01)
            else:
                mu = self.r_mean.reshape(1, 1, -1)
            r = r - mu + self.b
        elif self.write_bias == "plain":
            r = r + self.b
        return u + eta_mem * self.gamma * r


class MemoryGPT(nn.Module):
    def __init__(self, cfg, use_checkpoint=True):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.use_checkpoint = use_checkpoint
        self.token_embedding = nn.Embedding(cfg.vocab_size, d)
        self.position_embedding = nn.Embedding(cfg.block_size, d)
        self.blocks = nn.ModuleList([MemoryBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(d)
        self.eta_attn = nn.Parameter(torch.tensor(1.0))
        self.eta_mem = nn.Parameter(torch.tensor(1.0))
        self._init_weights()

    def _init_weights(self):
        cfg = self.cfg
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        proj_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.c_attn.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=proj_std)
            nn.init.normal_(block.M1, mean=0.0, std=1.0 / cfg.n)
            nn.init.normal_(block.M2, mean=0.0, std=1.0 / block.r)
            nn.init.ones_(block.ln_1.weight)
            nn.init.ones_(block.ln_2.weight)
            with torch.no_grad():
                block.gamma.fill_(0.1)
        nn.init.ones_(self.ln_f.weight)
        with torch.no_grad():
            self.eta_attn.fill_(1.0)
            self.eta_mem.fill_(1.0)

    def forward(self, idx):
        B, T = idx.shape
        assert T <= self.cfg.block_size
        pos = torch.arange(T, device=idx.device, dtype=torch.long)
        x = self.token_embedding(idx) + self.position_embedding(pos)
        for block in self.blocks:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, self.eta_attn, self.eta_mem, use_reentrant=False)
            else:
                x = block(x, self.eta_attn, self.eta_mem)
        x = self.ln_f(x)
        return x @ self.token_embedding.weight.t()


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def baseline_param_breakdown(model):
    g = {"embed": 0, "attn": 0, "mlp": 0, "ln": 0}
    for name, p in model.named_parameters():
        if name.startswith("token_embedding") or name.startswith("position_embedding"):
            g["embed"] += p.numel()
        elif ".attn." in name:
            g["attn"] += p.numel()
        elif ".mlp." in name:
            g["mlp"] += p.numel()
        else:
            g["ln"] += p.numel()
    return g


def memory_param_breakdown(model):
    g = {"embed": 0, "attn": 0, "memory": 0, "ln": 0, "gamma": 0, "gates": 0}
    for name, p in model.named_parameters():
        if name.startswith("token_embedding") or name.startswith("position_embedding"):
            g["embed"] += p.numel()
        elif ".attn." in name:
            g["attn"] += p.numel()
        elif name.endswith("M1") or name.endswith("M2"):
            g["memory"] += p.numel()
        elif name.endswith("gamma"):
            g["gamma"] += p.numel()
        elif name.startswith("eta_"):
            g["gates"] += p.numel()
        else:
            g["ln"] += p.numel()
    return g


def build_model(model_type, model_seed=1337, **overrides):
    """Build a model with a fixed seed and assert its parameter budget."""
    torch.manual_seed(model_seed)
    if model_type == "baseline":
        cfg = BaselineConfig(**overrides)
        model = BaselineGPT(cfg)
    elif model_type == "memory":
        cfg = MemoryConfig(**overrides)
        model = MemoryGPT(cfg)
    else:
        raise ValueError("model_type must be 'baseline' or 'memory', got %r" % (model_type,))
    n = count_params(model)
    if not overrides:
        expected = EXPECTED_PARAMS[model_type]
        assert n == expected, "model %s has %d params, expected %d" % (model_type, n, expected)
    return model, cfg


def report_params():
    baseline, bcfg = build_model("baseline")
    memory, mcfg = build_model("memory")
    nb, nm = count_params(baseline), count_params(memory)
    print("BaselineGPT params: %d  %s" % (nb, baseline_param_breakdown(baseline)))
    print("MemoryGPT   params: %d  %s" % (nm, memory_param_breakdown(memory)))
    print("difference: %d (%.3f%%)" % (nb - nm, 100.0 * (nb - nm) / nb))
    print("MemoryGPT d_model=%d n=%d m=%d stride=%d s=%d r=%d layers=%d"
          % (mcfg.d_model, mcfg.n, mcfg.m, mcfg.stride, mcfg.s, mcfg.r, mcfg.n_layer))
    print("baseline config:", json.dumps(asdict(bcfg)))
    print("memory   config:", json.dumps(asdict(mcfg)))
    return nb, nm


if __name__ == "__main__":
    nb, nm = report_params()
    assert nb == EXPECTED_PARAMS["baseline"] and nm == EXPECTED_PARAMS["memory"]
