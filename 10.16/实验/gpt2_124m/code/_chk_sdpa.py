# -*- coding: utf-8 -*-
"""验证"合并 SDPA"与"顺序 r 次 SDPA"完全等价，且 r=1 仍与标准注意力一致。"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import CausalSelfAttention, build     # noqa: E402


def ref_forward(attn, x, causal=True):
    """旧的实现：for i in range(r) 顺序调用 SDPA。"""
    B, T, r, d = x.shape
    H, hd = attn.n_head, attn.hd
    qkv = attn.c_attn(x)
    q, k, v = qkv.split(d, dim=-1)
    if r > 1 and attn.bq is not None:
        q = q + attn.bq[None, None]
        k = k + attn.bk[None, None]
        v = v + attn.bv[None, None]
    q = q.view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
    k = k.view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
    v = v.view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
    kf = k.reshape(B * H, r, T, hd)
    vf = v.reshape(B * H, r, T, hd)
    outs = []
    for i in range(r):
        qi = q[:, :, i].reshape(B * H, 1, T, hd).expand(B * H, r, T, hd).contiguous()
        oi = F.scaled_dot_product_attention(qi, kf, vf, is_causal=causal, scale=hd ** -0.5)
        outs.append(oi.sum(dim=1).reshape(B, H, T, hd))
    out = torch.stack(outs, dim=2).permute(0, 3, 2, 1, 4).reshape(B, T, r, d)
    if r > 1:
        out = out / r
    return attn.c_proj(out)


torch.manual_seed(0)
for r in (1, 3, 4):
    a = CausalSelfAttention(768, 12, r).cuda().eval()
    x = torch.randn(2, 64, r, 768, device="cuda")
    with torch.no_grad():
        y_new = a(x)
        y_ref = ref_forward(a, x)
    dmax = (y_new - y_ref).abs().max().item()
    print(f"  r={r}: 合并 SDPA vs 顺序 SDPA 最大差 = {dmax:.3e}")

# r=1 与"手写标准注意力"的一致性
a = CausalSelfAttention(768, 12, 1).cuda().eval()
x = torch.randn(1, 32, 1, 768, device="cuda")
with torch.no_grad():
    y = a(x)
    qkv = a.c_attn(x)
    q, k, v = qkv.split(768, dim=-1)
    q = q.view(1, 32, 1, 12, 64).permute(0, 3, 2, 1, 4).reshape(12, 1, 32, 64)
    k = k.view(1, 32, 1, 12, 64).permute(0, 3, 2, 1, 4).reshape(12, 1, 32, 64)
    v = v.view(1, 32, 1, 12, 64).permute(0, 3, 2, 1, 4).reshape(12, 1, 32, 64)
    at = (q @ k.transpose(-2, -1)) / 64 ** 0.5
    mask = torch.tril(torch.ones(32, 32, device="cuda")).bool()
    at = at.masked_fill(~mask, float("-inf")).softmax(-1)
    ref = (at @ v).view(12, 32, 64).permute(1, 0, 2).reshape(1, 32, 1, 768)
    ref = a.c_proj(ref)
print(f"  r=1: 与手写标准注意力最大差 = {(y - ref).abs().max().item():.3e}")
