"""GPT with standard full causal attention or Grouped Hierarchical Attention (GHA).

GHA (the modification under study), for group size g and local window W groups:
  1. Every g consecutive tokens are pooled into one group summary with a
     learnable softmax weighting per head ("每5个token加权为一个大token").
  2. Coarse branch: a token attends to summaries of *previous* groups. Two
     implementations are available:
       - "token": every token queries all previous group summaries (expressive,
         materializes a T x (T/g) score matrix);
       - "summary": summaries attend causally to earlier summaries and the
         resulting context is broadcast to the group (cheaper, flash-friendly).
  3. Local joint branch: every token attends to the raw tokens of its own group
     and the preceding W-1 groups, causally masked ("提取前两组做联合注意力").
  4. The two branch outputs are summed and projected; QKV projections are shared.

All other parts (pre-LN blocks, 4x MLP, learned positional embeddings, weight
tying) are the standard Transformer, unchanged.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Standard multi-head causal self-attention."""

    def __init__(self, d_model, n_head, dropout=0.0):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class GroupedHierarchicalAttention(nn.Module):
    """Two-branch grouped attention: coarse group summaries + local joint window."""

    def __init__(self, d_model, n_head, group_size=5, local_groups=2,
                 coarse_mode="token", dropout=0.0):
        super().__init__()
        assert d_model % n_head == 0
        assert group_size >= 1
        assert coarse_mode in ("token", "summary")
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.group_size = group_size
        self.local_groups = local_groups
        self.coarse_mode = coarse_mode
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        # Learnable per-head weights over the g positions of a group (softmax).
        self.pool_logits = nn.Parameter(torch.zeros(n_head, group_size))
        # Learned null key/value so queries in the first group always have a
        # valid coarse-attention row (no fully-masked softmax).
        self.null_k = nn.Parameter(torch.zeros(n_head, 1, self.head_dim))
        self.null_v = nn.Parameter(torch.zeros(n_head, 1, self.head_dim))
        if coarse_mode == "summary":
            self.null_ctx = nn.Parameter(torch.zeros(d_model))
        self.dropout = dropout
        self._mask_cache = {}

    def extra_repr(self):
        return (f"group_size={self.group_size}, local_groups={self.local_groups}, "
                f"coarse_mode={self.coarse_mode}")

    def _masks(self, T, device):
        key = (T, str(device))
        if key in self._mask_cache:
            return self._mask_cache[key]
        g, W = self.group_size, self.local_groups
        Wg = W * g
        ng = T // g

        local = None
        if W > 0:
            # local[j, i, p]: query i of group j may attend to window position p,
            # where the window is the last W*g tokens ending at the query.
            t = torch.arange(T, device=device)[:, None]
            p = torch.arange(Wg, device=device)[None, :]
            key_pos = t - (Wg - 1) + p
            local = (key_pos >= 0) & (p <= (W - 1) * g + (t % g))
            local = local.view(1, ng, 1, g, Wg)

        coarse = None
        if self.coarse_mode == "token":
            q_group = torch.arange(T, device=device) // g
            allow = torch.arange(ng, device=device)[None, :] < q_group[:, None]
            coarse = torch.cat(
                [torch.ones(T, 1, dtype=torch.bool, device=device), allow], dim=1
            )[None, None]

        self._mask_cache[key] = (local, coarse)
        return local, coarse

    def _local(self, q, k, v, T, B):
        g, W = self.group_size, self.local_groups
        Wg = W * g
        ng = T // g
        nh, hd = self.n_head, self.head_dim
        local_mask, _ = self._masks(T, q.device)

        qg = q.view(B, ng, g, nh, hd).permute(0, 1, 3, 2, 4)       # B,ng,nh,g,hd
        kp = F.pad(k, (0, 0, 0, 0, (W - 1) * g, 0))
        vp = F.pad(v, (0, 0, 0, 0, (W - 1) * g, 0))
        kw = kp.unfold(1, Wg, g).permute(0, 1, 2, 4, 3)           # B,ng,nh,Wg,hd
        vw = vp.unfold(1, Wg, g).permute(0, 1, 2, 4, 3)

        qf = qg.reshape(B * ng * nh, g, hd)
        kf = kw.reshape(B * ng * nh, Wg, hd)
        vf = vw.reshape(B * ng * nh, Wg, hd)
        sc = torch.bmm(qf, kf.transpose(1, 2)) * (hd ** -0.5)
        sc = sc.view(B, ng, nh, g, Wg)
        sc = sc.masked_fill(~local_mask, torch.finfo(sc.dtype).min)
        at = torch.softmax(sc, dim=-1).reshape(B * ng * nh, g, Wg)
        y = torch.bmm(at, vf).view(B, ng, nh, g, hd)
        y = y.permute(0, 1, 3, 2, 4).reshape(B, T, self.d_model)
        return y

    def forward(self, x):
        B, T, C = x.shape
        g, W = self.group_size, self.local_groups
        assert T % g == 0, f"sequence length {T} must be divisible by group size {g}"
        ng = T // g
        nh, hd = self.n_head, self.head_dim

        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, nh, hd)
        k = k.view(B, T, nh, hd)
        v = v.view(B, T, nh, hd)
        p = self.dropout if self.training else 0.0

        # ---- Coarse branch over group summaries ----
        k_g = k.view(B, ng, g, nh, hd)
        v_g = v.view(B, ng, g, nh, hd)
        w = torch.softmax(self.pool_logits, dim=-1)               # nh,g
        wv = w.t().view(1, 1, g, nh, 1)
        k_s = (k_g * wv).sum(dim=2)                              # B,ng,nh,hd
        v_s = (v_g * wv).sum(dim=2)

        if self.coarse_mode == "summary":
            # Summaries attend causally to summaries up to their own group; the
            # context is shifted one group right before broadcast, so a token
            # only ever receives context from groups strictly in its past.
            qs = k_s.transpose(1, 2)                              # B,nh,ng,hd
            ks = qs
            vs = v_s.transpose(1, 2)
            ctx = F.scaled_dot_product_attention(
                qs, ks, vs, is_causal=True, dropout_p=p
            ).transpose(1, 2).reshape(B, ng, C)                   # B,ng,C
            null_ctx = self.null_ctx.view(1, 1, C).expand(B, 1, C)
            ctx = torch.cat([null_ctx, ctx[:, :-1]], dim=1)
            y_coarse = ctx.repeat_interleave(g, dim=1)
        else:
            _, coarse_mask = self._masks(T, x.device)
            ks = k_s.transpose(1, 2)                              # B,nh,ng,hd
            vs = v_s.transpose(1, 2)
            null_k = self.null_k.unsqueeze(0).expand(B, -1, -1, -1)
            null_v = self.null_v.unsqueeze(0).expand(B, -1, -1, -1)
            ks = torch.cat([null_k, ks], dim=2)                   # B,nh,ng+1,hd
            vs = torch.cat([null_v, vs], dim=2)
            y_coarse = F.scaled_dot_product_attention(
                q.transpose(1, 2), ks, vs, attn_mask=coarse_mask, dropout_p=p
            ).transpose(1, 2).reshape(B, T, C)

        y = y_coarse if W == 0 else y_coarse + self._local(q, k, v, T, B)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, d_model, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, d_model, n_head, attn_type="full", group_size=5,
                 local_groups=2, coarse_mode="token", dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        if attn_type == "full":
            self.attn = CausalSelfAttention(d_model, n_head, dropout)
        elif attn_type == "gha":
            self.attn = GroupedHierarchicalAttention(
                d_model, n_head, group_size, local_groups, coarse_mode, dropout
            )
        else:
            raise ValueError(f"unknown attn_type {attn_type!r}")
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_layer=6, n_head=4, seq_len=640,
                 layer_types=None, group_size=5, local_groups=2,
                 coarse_mode="token", dropout=0.0, tie_weights=True):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.seq_len = seq_len
        self.n_layer = n_layer
        self.layer_types = list(layer_types) if layer_types is not None else ["full"] * n_layer
        assert len(self.layer_types) == n_layer
        self.group_size = group_size
        self.local_groups = local_groups
        self.coarse_mode = coarse_mode

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            Block(d_model, n_head, self.layer_types[i], group_size, local_groups,
                  coarse_mode, dropout)
            for i in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.seq_len
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    def configure_optimizers(self, lr, weight_decay, betas=(0.9, 0.95)):
        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)

    def attention_pairs(self, T):
        """Exact number of query-key pairs per head (causal) at length T."""
        g, W = self.group_size, self.local_groups
        total = 0
        for lt in self.layer_types:
            if lt == "full":
                total += T * (T + 1) // 2
            else:
                assert T % g == 0
                ng = T // g
                if self.coarse_mode == "token":
                    coarse = T * (ng + 1) // 2  # incl. null key for every query
                else:
                    coarse = ng * (ng + 1) // 2  # summaries only
                local = 0
                if W > 0:
                    for j in range(ng):
                        local += g * (g + 1) // 2
                        local += g * min(W - 1, j) * g
                total += coarse + local
        return total

    def flops_per_token(self, T):
        """Analytic forward FLOPs per token (attention + linear + logits)."""
        d = self.d_model
        attn = 4.0 * d * self.attention_pairs(T) / T
        linear = self.n_layer * 24.0 * d * d
        logits = 2.0 * d * self.vocab_size
        return attn + linear + logits


def build_layer_types(n_layer, mode):
    if mode == "full":
        return ["full"] * n_layer
    if mode == "gha":
        return ["gha"] * n_layer
    if mode == "alternate":
        return ["full" if i % 2 == 0 else "gha" for i in range(n_layer)]
    if mode.startswith("first"):
        k = int(mode[5:])
        return ["gha"] * k + ["full"] * (n_layer - k)
    if mode.startswith("last"):
        k = int(mode[4:])
        return ["full"] * (n_layer - k) + ["gha"] * k
    raise ValueError(f"unknown layer mode {mode!r}")