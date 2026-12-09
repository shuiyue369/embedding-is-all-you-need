# -*- coding: utf-8 -*-
"""nanoGPT-style char-level GPT, with optional attention sparsity per layer.

Key knob: attn_layers
    attn_layers = n_layer  -> every block is a standard transformer block (attn + MLP)
    attn_layers = k        -> blocks [0, k) are standard blocks; blocks [k, n_layer)
                              drop attention entirely and become residual MLP blocks
                              (operating independently on each token's current vector)

Parameter budget per block at width d:
    standard block : 4d^2 (attn) + 8d^2 (MLP) = 12d^2
    MLP-only block : 8d^2
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 65
    n_layer: int = 12
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.0
    bias: bool = False
    tie_weights: bool = True
    attn_layers: int = -1          # -1 => all layers keep attention
    mlp_only_mult: int = 4         # hidden width multiplier inside MLP-only blocks
    mlp_only_depth: int = 1        # how many residual MLP sublayers per MLP-only block
    init_std: float = 0.02

    # ---- 4.1 self-observation of the attention distribution -------------
    # none      : exact baseline path (SDPA, no extra params)
    # diag      : manual attention, no correction (for diagnostics on baseline ckpts)
    # temp      : alpha(theta_i) * s_ij                         (secondary normalisation)
    # full      : alpha(theta_i) * s_ij + beta(theta_i) * d_ij  (4.1 as written)
    # ctrl_temp : exp(tanh(alpha_h)) * s_ij, per-head scalar only (temperature control)
    # ctrl_dist : beta_h * d_ij, per-head scalar distance bias (distance control)
    # ctrl_rand : same MLP as temp, but theta is rolled across batch (capacity control)
    self_obs: str = "none"
    so_hidden: int = 16
    so_dist_scale: float = 2.0
    so_alpha_bound: float = 1.0
    so_local_w: int = 8
    so_stats_bf16: bool = False
    so_detach_stats: bool = False

    def __post_init__(self):
        if self.attn_layers < 0 or self.attn_layers > self.n_layer:
            self.attn_layers = self.n_layer

    @property
    def n_mlp_layers(self) -> int:
        return self.n_layer

    @property
    def n_attn_layers(self) -> int:
        return self.attn_layers

    @property
    def n_mlp_only_layers(self) -> int:
        return self.n_layer - self.attn_layers


class LayerNorm(nn.Module):
    """LayerNorm with optional bias (nanoGPT convention)."""

    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


SO_FEATURES = 7  # entropy, max, top1-top2, log-support, sink, local, mean-distance


def attention_row_stats(a, causal, local_w):
    """Cheap O(n) statistics of each (causal) attention row.

    a: (B, H, T, T) post-softmax, fp32, masked entries exactly 0.
    Returns feats (B, H, T, 7) and entropy (B, H, T).
    All seven features are normalised to roughly [0, 1].
    """
    B, H, T, _ = a.shape
    eps = 1e-9
    ent = -(a * torch.log(a + eps)).sum(dim=-1)
    amax = a.amax(dim=-1)
    top2 = torch.topk(a, k=2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]
    support = 1.0 / (a.square().sum(dim=-1) + eps)
    sink = a[..., 0]
    idx = torch.arange(T, device=a.device)
    local = (idx[None, :] >= (idx[:, None] - local_w + 1)) & causal
    local_mass = (a * local.to(a.dtype)).sum(dim=-1)
    dist = (idx[:, None] - idx[None, :]).clamp(min=0).to(a.dtype)
    mean_dist = (a * dist).sum(dim=-1) / max(T - 1, 1)
    logT = math.log(max(T, 2))
    feats = torch.stack([
        ent / logT,
        amax,
        margin,
        torch.log(support.clamp(min=1.0)) / logT,
        sink,
        local_mass,
        mean_dist,
    ], dim=-1)
    return feats, ent


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.so_mode = cfg.self_obs
        self.so_hidden = cfg.so_hidden
        self.so_dist_scale = cfg.so_dist_scale
        self.so_alpha_bound = cfg.so_alpha_bound
        self.so_local_w = cfg.so_local_w
        self.so_stats_bf16 = cfg.so_stats_bf16
        self.so_detach_stats = cfg.so_detach_stats
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self._so_built = False
        self._collect = False
        self.last_diag = None
        # constant causal geometry, non-persistent so state_dicts stay identical
        bs = cfg.block_size
        idx = torch.arange(bs)
        causal = idx[None, :] <= idx[:, None]
        dist = (idx[:, None] - idx[None, :]).clamp(min=0).float() / max(bs - 1, 1)
        dist = dist * causal
        self.register_buffer("causal_mask", causal, persistent=False)
        self.register_buffer("dist_bias", dist, persistent=False)
        self.register_buffer("local_mask",
                             ((idx[None, :] >= (idx[:, None] - cfg.so_local_w + 1)) & causal).float(),
                             persistent=False)

    def build_selfobs(self):
        """Called after GPT weight init so that baseline weights keep the exact
        same RNG stream (and therefore the exact same values) as the baseline."""
        if self._so_built:
            return
        H, F, G = self.n_head, SO_FEATURES, self.so_hidden
        if self.so_mode in ("temp", "full", "ctrl_rand"):
            out_dim = 2 if self.so_mode == "full" else 1
            self.so_w1 = nn.Parameter(torch.empty(H, F, G))
            self.so_b1 = nn.Parameter(torch.zeros(H, G))
            self.so_w2 = nn.Parameter(torch.zeros(H, G, out_dim))
            self.so_b2 = nn.Parameter(torch.zeros(H, out_dim))
            nn.init.kaiming_uniform_(self.so_w1, a=math.sqrt(5))
        elif self.so_mode == "ctrl_temp":
            self.so_alpha = nn.Parameter(torch.zeros(H))
        elif self.so_mode == "ctrl_dist":
            self.so_beta = nn.Parameter(torch.zeros(H))
        self._so_built = True

    def _correction(self, theta, B, H, T, dist):
        """Return alpha (B,H,T,1), beta (B,H,T,1) or None."""
        if self.so_mode == "ctrl_temp":
            alpha = torch.exp(self.so_alpha_bound * torch.tanh(self.so_alpha))
            return alpha.view(1, H, 1, 1), None
        if self.so_mode == "ctrl_dist":
            beta = (self.so_dist_scale * torch.tanh(self.so_beta)).view(1, H, 1, 1)
            return None, beta
        if self.so_mode == "ctrl_rand":
            theta = torch.roll(theta.detach(), shifts=max(1, B // 2), dims=0)
        h = torch.einsum("bhtf,hfg->bhtg", theta, self.so_w1) + self.so_b1.view(1, self.n_head, 1, -1)
        h = F.silu(h)
        out = torch.einsum("bhtg,hgo->bhto", h, self.so_w2) + self.so_b2.view(1, self.n_head, 1, -1)
        alpha = torch.exp(self.so_alpha_bound * torch.tanh(out[..., 0])).unsqueeze(-1)
        beta = None
        if self.so_mode == "full":
            beta = (self.so_dist_scale * torch.tanh(out[..., 1])).unsqueeze(-1)
        return alpha, beta

    def _manual_attention(self, q, k, v, B, T):
        hs = q.size(-1)
        # qk matmul stays in the ambient autocast dtype (bf16 on CUDA) -> tensor cores;
        # softmax / row statistics / correction run in fp32 for stability.
        s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hs)
        causal = self.causal_mask[:T, :T]
        # finite mask value: -inf * 0 in the softmax/scale backward produces NaN
        sf = s.float().masked_fill(~causal, -1e9)
        a = torch.softmax(sf, dim=-1)
        need_stats = self.so_mode in ("temp", "full", "ctrl_rand") or self._collect
        feats = ent = None
        if need_stats:
            src = a.detach() if self.so_detach_stats else a
            if self.so_stats_bf16:
                src = src.bfloat16()
            feats, ent = attention_row_stats(src, causal, self.so_local_w)
        alpha, beta = None, None
        if self.so_mode == "diag":
            a2 = a
        elif self.so_mode == "ctrl_temp":
            alpha, _ = self._correction(None, B, self.n_head, T, None)
            a2 = torch.softmax(sf * alpha, dim=-1)
        elif self.so_mode == "ctrl_dist":
            _, beta = self._correction(None, B, self.n_head, T, None)
            s2 = sf + beta * self.dist_bias[:T, :T]
            a2 = torch.softmax(s2.masked_fill(~causal, -1e9), dim=-1)
        else:
            alpha, beta = self._correction(feats, B, self.n_head, T, None)
            s2 = sf * alpha
            if beta is not None:
                s2 = s2 + beta * self.dist_bias[:T, :T]
            a2 = torch.softmax(s2.masked_fill(~causal, -1e9), dim=-1)
        y = torch.matmul(a2.to(v.dtype), v)
        if self._collect:
            H = self.n_head
            if ent is None:
                feats, ent = attention_row_stats(a, causal, self.so_local_w)
            a2f = a2.detach().float()
            ent_post = -(a2f * torch.log(a2f + 1e-9)).sum(dim=-1)
            d = {
                "entropy": ent.detach().float().cpu(),          # pre-correction (B,H,T)
                "entropy_post": ent_post.cpu(),                 # final attention (B,H,T)
                "alpha": ((alpha.detach().float().expand(B, H, T, 1)
                           if alpha.shape[0] == 1 else alpha.detach().float()).squeeze(-1).cpu()
                          if alpha is not None else torch.ones(B, H, T)),
                "feats_mean": feats.detach().float().mean(dim=(0, 2)).cpu(),  # (H,7)
            }
            if beta is not None:
                d["beta_mean"] = beta.detach().float().mean(dim=(0, 2)).cpu()  # (H,1)
            self.last_diag = d
        return y.to(v.dtype)

    def forward(self, x):
        B, T, C = x.size()
        hs = C // self.n_head
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        if self.so_mode == "none":
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            y = self._manual_attention(q, k, v, B, T)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig, hidden_mult: int = 4):
        super().__init__()
        self.hidden = hidden_mult * cfg.n_embd
        self.c_fc = nn.Linear(cfg.n_embd, self.hidden, bias=cfg.bias)
        self.c_proj = nn.Linear(self.hidden, cfg.n_embd, bias=cfg.bias)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    """Standard pre-LN block, or a residual MLP-only block when use_attn=False."""

    def __init__(self, cfg: GPTConfig, use_attn: bool = True,
                 mlp_hidden_mult: int = 4, mlp_depth: int = 1):
        super().__init__()
        self.use_attn = use_attn
        if use_attn:
            self.ln_1 = LayerNorm(cfg.n_embd, bias=cfg.bias)
            self.attn = CausalSelfAttention(cfg)
            self.ln_2 = LayerNorm(cfg.n_embd, bias=cfg.bias)
            self.mlp = MLP(cfg, 4)
        else:
            self.lns = nn.ModuleList([LayerNorm(cfg.n_embd, bias=cfg.bias) for _ in range(mlp_depth)])
            self.mlps = nn.ModuleList([MLP(cfg, mlp_hidden_mult) for _ in range(mlp_depth)])

    def forward(self, x):
        if self.use_attn:
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
        else:
            for ln, mlp in zip(self.lns, self.mlps):
                x = x + mlp(ln(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg, use_attn=(i < cfg.attn_layers),
                                   mlp_hidden_mult=cfg.mlp_only_mult,
                                   mlp_depth=cfg.mlp_only_depth) for i in range(cfg.n_layer)]),
            ln_f=LayerNorm(cfg.n_embd, bias=cfg.bias),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        # Build the 4.1 correction modules *after* the baseline init and restore
        # the CPU RNG state: baseline weights and the data order for a given seed
        # are then bit-identical to the unmodified model.
        if cfg.self_obs != "none":
            rng = torch.get_rng_state()
            for m in self.modules():
                if isinstance(m, CausalSelfAttention):
                    m.build_selfobs()
            torch.set_rng_state(rng)

        print("number of parameters: %.2fM" % (self.num_parameters() / 1e6,))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
            n -= self.transformer.wte.weight.numel()
        return n

    def param_breakdown(self) -> dict:
        out = {"attn": 0, "mlp": 0, "embed": 0, "ln": 0}
        for name, p in self.named_parameters():
            if ".attn." in name:
                out["attn"] += p.numel()
            elif ".mlp." in name or ".mlps." in name:
                out["mlp"] += p.numel()
            elif "wte" in name or "wpe" in name or "lm_head" in name:
                out["embed"] += p.numel()
            else:
                out["ln"] += p.numel()
        return out

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.cfg.block_size
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx
