# -*- coding: utf-8 -*-
"""严格验证逐行注意力（r*H 头，每头 (T,nh)）：
   1. 第 (i,h) 头确实等于 X[:,:,i, h*nh:(h+1)*nh]
   2. 每个头独立 softmax（权重和=1），头与头、行与行之间互不干扰
   3. 输出按 (行,列段) 正确归位，还原成 (B,T,r,d)
   4. 因果性成立
"""
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import exp_depth_collapse  # noqa: F401
from cls_understanding import BiMatrixBlock  # noqa

torch.manual_seed(0)
B, T, r, d, H = 2, 10, 18, 256, 8      # 用用户举例的比例，方便对照
nh = d // H
print(f"B={B} T={T} r={r} d={d} H={H} nh={nh}  头数 r*H={r*H}")

blk = BiMatrixBlock(r, d, n_heads=H, mlp_maps=1, qk_maps=1, norm="row",
                    mlp="bilinear", linear="single", mlp_ratio=2.0,
                    mlp_mode="fixed", mlp_hidden=64, row_attn=True)
x = torch.randn(B, T, r, d)
pad = torch.zeros(B, T, dtype=torch.bool)          # 无 pad

h = blk._norm(blk.ln1, x)
q, k, v = blk.q(h), blk.k(h), blk.v(h)             # (B,T,r,d)

# ---- 切法：头索引 = i*H + h（在 (H,r) 轴上合并）----
def pack(t):
    # (B,T,r,d) -> (B,T,r,H,nh) -> (B,H,r,T,nh) -> (B, H*r, T, nh)
    t = t.reshape(B, T, r, H, nh)
    return t.permute(0, 3, 2, 1, 4).contiguous().reshape(B, H * r, T, nh)


qr, kr, vr = pack(q), pack(k), pack(v)
print(f"切完形状: {tuple(qr.shape)}  期望 (B, r*H, T, nh) = {(B, r*H, T, nh)}")

# ---- 1. 第(i,h)头 == X[:,:,i, h*nh:(h+1)*nh]，映射为 k = i + r*h ----
ok = True
for i in (0, 7, r - 1):
    for hh in (0, 3, H - 1):
        kk = i + r * hh
        ref = q[:, :, i, hh * nh:(hh + 1) * nh]        # (B,T,nh)
        got = qr[:, kk]                                 # (B,T,nh)
        if not torch.allclose(ref, got):
            ok = False
            print(f"  MISMATCH (i={i},h={hh}) -> head {kk}")
print(f"1) 第(i,h)头 == X[:,:,i, h*nh:(h+1)*nh]（k=i+r*h）: {ok}")

# ---- 2. 独立 softmax + 与手算逐头一致 ----
am = pad[:, None, None, :].expand(B, H * r, T, T)
ctx = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=am)
# 反解：k = i + r*h -> (B,H,r,T,nh) -> (B,T,r,H,nh) -> (B,T,r,d)
ctx_full = ctx.reshape(B, H, r, T, nh).permute(0, 3, 2, 1, 4).reshape(B, T, r, d)

# 手算：对每个 (i,hh) 头独立做标准注意力（只用自己那段 nh 维）
manual = torch.zeros_like(ctx_full)
for i in range(r):
    for hh in range(H):
        s = hh * nh
        qb = q[:, :, i, s:s + nh]
        kb = k[:, :, i, s:s + nh]
        vb = v[:, :, i, s:s + nh]
        sc = torch.einsum("btl,bsl->bts", qb, kb) / math.sqrt(nh)
        at = sc.softmax(-1)
        manual[:, :, i, s:s + nh] = torch.einsum("bts,bsl->btl", at, vb)
print(f"2) 与逐头手算一致: max|diff|={(manual - ctx_full).abs().max().item():.2e}  "
      f"{torch.allclose(manual, ctx_full, atol=1e-5)}")

# ---- 3. 行与行互不干扰：改第 0 行输入，其他行输出应不变 ----
x2 = x.clone()
x2[:, :, 0, :] += 5.0
h2 = blk._norm(blk.ln1, x2)
q2, k2, v2 = blk.q(h2), blk.k(h2), blk.v(h2)
qr2 = q2.reshape(B, T, r, H, nh).transpose(2, 3).reshape(B, H * r, T, nh)
kr2 = k2.reshape(B, T, r, H, nh).transpose(2, 3).reshape(B, H * r, T, nh)
vr2 = v2.reshape(B, T, r, H, nh).transpose(2, 3).reshape(B, H * r, T, nh)
c2 = F.scaled_dot_product_attention(qr2, kr2, vr2, attn_mask=am)
c2 = c2.reshape(B, H, r, T, nh).transpose(2, 3).reshape(B, T, r, d)
same_other_rows = torch.allclose(ctx_full[:, :, 1:], c2[:, :, 1:], atol=1e-5)
changed_row0 = not torch.allclose(ctx_full[:, :, 0], c2[:, :, 0], atol=1e-5)
print(f"3) 改第0行 → 其他行输出不变: {same_other_rows}；第0行自身改变: {changed_row0}")

# ---- 4. 因果性 ----
cm = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
amc = cm[None, None].expand(B, H * r, T, T)
cc = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=amc)
x3 = x.clone()
x3[:, -1, :, :] += 5.0
h3 = blk._norm(blk.ln1, x3)
q3, k3, v3 = blk.q(h3), blk.k(h3), blk.v(h3)
qr3 = q3.reshape(B, T, r, H, nh).transpose(2, 3).reshape(B, H * r, T, nh)
kr3 = k3.reshape(B, T, r, H, nh).transpose(2, 3).reshape(B, H * r, T, nh)
vr3 = v3.reshape(B, T, r, H, nh).transpose(2, 3).reshape(B, H * r, T, nh)
cc3 = F.scaled_dot_product_attention(qr3, kr3, vr3, attn_mask=amc)
caus = torch.allclose(cc[:, :-1], cc3[:, :-1], atol=1e-5)
print(f"4) 因果性（改最后位置不影响前面）: {caus}")

print()
print(f"放缩 = 1/sqrt(nh) = {1/math.sqrt(nh):.4f}   （nh={nh}，与 r={r} 无关）")
print(f"对照：压标量版放缩 = 1/sqrt(r*nh) = {1/math.sqrt(r*nh):.4f}")
