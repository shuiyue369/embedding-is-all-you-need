"""Check BlockCtxAttn against an explicit per-slot / per-token reference."""
import torch, torch.nn.functional as F
from model import BlockCtxAttn

def ref_ctx(x, w_qkv, w_out, mixv, nh, hd, share):
    B, T, S, C = x.shape
    W_in = w_qkv[0] if share else None
    W_out = w_out[0] if share else None
    # per slot, per batch: (T,C) @ (C,3C)
    qkv = torch.empty(B, T, S, 3 * C, dtype=x.dtype)
    for b in range(B):
        for s in range(S):
            W = W_in if share else w_qkv[s]
            qkv[b, :, s] = x[b, :, s] @ W
    q, k, v = qkv.split(C, dim=-1)                      # (B,T,S,C)
    # mix V across slots
    vm = torch.empty_like(v)
    for u in range(S):
        vm[:, :, u] = sum(v[:, :, s] * mixv[s, u] for s in range(S))
    out = torch.empty(B, T, S, C, dtype=x.dtype)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for b in range(B):
        for s in range(S):
            qh = q[b, :, s].reshape(T, nh, hd).transpose(0, 1)   # (nh,T,hd)
            kh = k[b, :, s].reshape(T, nh, hd).transpose(0, 1)
            vh = vm[b, :, s].reshape(T, nh, hd).transpose(0, 1)
            att = (qh @ kh.transpose(-1, -2)) / (hd ** 0.5)
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            out[b, :, s] = (att @ vh).transpose(0, 1).reshape(T, C) @ (W_out if share else w_out[s])
    return out

torch.manual_seed(0)
B, T, S, C, nh = 3, 7, 4, 8, 2
for share in (True, False):
    mod = BlockCtxAttn(S, C, nh, share).double()
    with torch.no_grad():
        mod.mixv.copy_(torch.randn(S, S).double())
    x = torch.randn(B, T, S, C, dtype=torch.double)
    with torch.no_grad():
        got = mod(x)
        want = ref_ctx(x, mod.w_qkv, mod.w_out, mod.mixv, nh, C // nh, share)
    err = (got - want).abs().max().item()
    print(f"share={share}: max abs err {err:.2e}  {'OK' if err < 1e-9 else 'MISMATCH'}")
