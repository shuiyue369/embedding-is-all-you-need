"""
Block-axial attention vs standard attention, char-level tiny-shakespeare.

Standard GPT block:
    x -> [LN -> causal MHA over tokens -> +] -> [LN -> MLP -> +]

Block-axial GPT block (the proposal):
    x is kept as (B, T, S, C) with S=4 sub-vectors of C=128 dims per token.
    1. SlotAttn: attention ACROSS THE S SUB-VECTORS of the same token
       (feature axis, no causal mask). S=4 is tiny, so this is nearly free in FLOPs.
    2. CtxAttn: causal attention ALONG THE TOKEN AXIS, one head-group per sub-vector.
       V is first mixed across the S sub-vectors ("mix V"), so each head-group sees
       a blend of all four blocks.
    3. MLP (flat 512-dim by default, or per-slot shared in the lean variant).
    Final LN on the concatenated 512-dim vector, weight-tied to the token embedding.

Three flavours:
  axial_split  : one QKV/out projection per sub-vector (block-diagonal attention)
  axial_shared : one QKV/out projection shared by all sub-vectors (cheapest)
  axial_lean   : axial_shared + per-slot MLP (shared across slots)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- standard ----
class CausalMHA(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model, self.n_head = d_model, n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        nh, hd = self.n_head, self.head_dim
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, nh, hd).transpose(1, 2)
        k = k.view(B, T, nh, hd).transpose(1, 2)
        v = v.view(B, T, nh, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, d_in, hidden):
        super().__init__()
        self.fc = nn.Linear(d_in, hidden, bias=False)
        self.proj = nn.Linear(hidden, d_in, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class StdBlock(nn.Module):
    def __init__(self, d_model, n_head, mlp_hidden):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalMHA(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, mlp_hidden)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# ------------------------------------------------------------ slot axis ------
class SlotAttn(nn.Module):
    """Single-head attention across the S sub-vectors of each token.

    Plain matmul / softmax on purpose: SDPA is slower than the math here because
    the sequence being attended over has length 4.
    """

    def __init__(self, n_slot, d_slot):
        super().__init__()
        self.qkv = nn.Linear(d_slot, 3 * d_slot, bias=False)
        self.proj = nn.Linear(d_slot, d_slot, bias=False)
        self.scale = 1.0 / math.sqrt(d_slot)

    def forward(self, x):  # (B,T,S,C)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        sc = torch.matmul(q, k.transpose(-1, -2)) * self.scale   # (B,T,S,S)
        y = torch.matmul(torch.softmax(sc, dim=-1), v)           # (B,T,S,C)
        return self.proj(y)


class BlockCtxAttn(nn.Module):
    """Causal attention along tokens, one head-group per sub-vector.

    V is mixed across sub-vectors first: v_mixed[u] = sum_s v[s] * M[s, u].
    """

    def __init__(self, n_slot, d_slot, n_head, share_slot):
        super().__init__()
        assert d_slot % n_head == 0
        self.n_slot, self.d_slot, self.n_head = n_slot, d_slot, n_head
        self.head_dim = d_slot // n_head
        self.share_slot = share_slot
        n_w = 1 if share_slot else n_slot
        self.w_qkv = nn.Parameter(torch.empty(n_w, d_slot, 3 * d_slot))
        self.w_out = nn.Parameter(torch.empty(n_w, d_slot, d_slot))
        for w in (self.w_qkv, self.w_out):
            nn.init.normal_(w, mean=0.0, std=0.02)
        self.mixv = nn.Parameter(torch.eye(n_slot))

    def forward(self, x):  # (B,T,S,C)
        B, T, S, C = x.shape
        nh, hd = self.n_head, self.head_dim
        if self.share_slot:
            xs = x.permute(0, 2, 1, 3).reshape(B * S, T, C)          # row = b*S + s
            qkv = torch.matmul(xs, self.w_qkv[0])
        else:
            xs = x.permute(2, 0, 1, 3).reshape(S, B * T, C)          # row = s*B + b
            qkv = torch.bmm(xs, self.w_qkv)                          # (S,B*T,3C)
            qkv = qkv.reshape(S, B, T, 3 * C).permute(1, 0, 2, 3).reshape(B * S, T, 3 * C)
        q, k, v = qkv.split(C, dim=-1)
        v = torch.einsum("bstd,su->butd", v.reshape(B, S, T, C), self.mixv)  # mix V
        v = v.reshape(B * S, T, C)

        def heads(t):
            return t.reshape(B * S, T, nh, hd).transpose(1, 2)

        y = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=True)
        y = y.transpose(1, 2).reshape(B * S, T, C)
        if self.share_slot:
            y = torch.matmul(y, self.w_out[0])
        else:
            y = y.reshape(B, S, T, C).permute(1, 0, 2, 3).reshape(S, B * T, C)
            y = torch.bmm(y, self.w_out)
            y = y.reshape(S, B, T, C).permute(1, 0, 2, 3).reshape(B * S, T, C)
        return y.reshape(B, S, T, C).permute(0, 2, 1, 3)             # (B,T,S,C)


class AxialBlock(nn.Module):
    def __init__(self, n_slot, d_slot, n_head_ctx, share_slot,
                 mlp_hidden, slot_mlp=False):
        super().__init__()
        self.slot_mlp = slot_mlp
        self.ln1 = nn.LayerNorm(d_slot)
        self.slot_attn = SlotAttn(n_slot, d_slot)
        self.ln2 = nn.LayerNorm(d_slot)
        self.ctx_attn = BlockCtxAttn(n_slot, d_slot, n_head_ctx, share_slot)
        if slot_mlp:
            self.ln3 = nn.LayerNorm(d_slot)
            self.mlp = MLP(d_slot, mlp_hidden)              # shared across slots
        else:
            self.ln3 = nn.LayerNorm(n_slot * d_slot)
            self.mlp = MLP(n_slot * d_slot, mlp_hidden)     # flat concatenated

    def forward(self, x):  # (B,T,S,C)
        B, T, S, C = x.shape
        x = x + self.slot_attn(self.ln1(x))
        x = x + self.ctx_attn(self.ln2(x))
        if self.slot_mlp:
            x = x + self.mlp(self.ln3(x))
        else:
            f = self.ln3(x.reshape(B, T, S * C))
            x = x + self.mlp(f).reshape(B, T, S, C)
        return x


# ------------------------------------------------------------------ model ----
class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, d_model=512, n_layer=4, n_head=4,
                 arch="std", mlp_hidden=None, n_slot=4, share_slot=False,
                 slot_mlp=False):
        super().__init__()
        assert arch in ("std", "axial")
        self.arch = arch
        self.d_model = d_model
        self.n_slot = n_slot if arch == "axial" else 1
        self.d_slot = d_model // self.n_slot
        assert self.d_slot * self.n_slot == d_model
        mlp_hidden = mlp_hidden or 4 * d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        if arch == "std":
            self.blocks = nn.ModuleList(
                [StdBlock(d_model, n_head, mlp_hidden) for _ in range(n_layer)])
        else:
            self.blocks = nn.ModuleList(
                [AxialBlock(n_slot, self.d_slot, n_head, share_slot,
                            mlp_hidden, slot_mlp) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        self.head.weight = self.tok_emb.weight            # weight tying
        self.n_params = sum(p.numel() for p in self.parameters())

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None]
        if self.arch == "axial":
            x = x.reshape(B, T, self.n_slot, self.d_slot)
        for blk in self.blocks:
            x = blk(x)
        x = x.reshape(B, T, self.d_model)
        x = self.ln_f(x)
        logits = self.head(x)
        if targets is None:
            return logits
        return logits, F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                       targets.reshape(-1))