# -*- coding: utf-8 -*-
"""端到端验证：模型 forward 的逐行注意力 == 逐头手算；因果性成立。"""
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import exp_depth_collapse  # noqa: F401
from cls_understanding import BiMatrixBlock  # noqa

torch.manual_seed(0)
B, T, r, d, H = 2, 12, 6, 32, 4
nh = d // H
print(f"B={B} T={T} r={r} d={d} H={H} nh={nh} 头数 r*H={r*H}")

blk = BiMatrixBlock(r, d, n_heads=H, mlp_maps=1, qk_maps=1, norm="row",
                    mlp="bilinear", linear="single", mlp_ratio=2.0,
                    mlp_mode="fixed", mlp_hidden=16, row_attn=True)
blk.eval()

x = torch.randn(B, T, r, d)
cm = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)[None].expand(B, T, T)
out = blk(x, cm)                        # 走 exp_depth_collapse 的因果路径
print("block 输出形状:", tuple(out.shape), " 期望", (B, T, r, d))


def pack(t):
    return t.reshape(B, T, r, H, nh).permute(0, 3, 2, 1, 4).contiguous() \
        .reshape(B, H * r, T, nh)


# 手算整套（与 forward 完全同一路径：因果掩码 + 同样算子）
h = blk._norm(blk.ln1, x)
q, k, v = blk.q(h), blk.k(h), blk.v(h)
qr, kr, vr = pack(q), pack(k), pack(v)
am = cm[:, None].expand(B, H * r, T, T)
ctx_r = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=am)
ctx = ctx_r.reshape(B, H, r, T, nh).permute(0, 3, 2, 1, 4).reshape(B, T, r, d)
# 再逐个 (i,h) 头用手算核对 ctx
ok = True
for i in range(r):
    for hh in range(H):
        s = hh * nh
        sc = (torch.einsum("btl,bsl->bts", q[:, :, i, s:s + nh],
                           k[:, :, i, s:s + nh]) / math.sqrt(nh))
        sc = sc.masked_fill(cm, float("-inf")).softmax(-1)
        man = torch.einsum("bts,bsl->btl", sc, v[:, :, i, s:s + nh])
        if not torch.allclose(man, ctx[:, :, i, s:s + nh], atol=1e-5):
            ok = False
            print(f"  MISMATCH (i={i},h={hh})")
print(f"逐头手算一致（含因果掩码）: {ok}")

x2 = x + blk.drop(blk.o(ctx))
h2 = blk._norm(blk.ln2, x2)
hp = h2.permute(0, 3, 1, 2)
ref = x2 + blk.drop(blk.fc2(F.gelu(blk.fc1(hp))).permute(0, 2, 3, 1))
print(f"整个 block 一致: max|diff|={(ref - out).abs().max().item():.2e}  "
      f"{torch.allclose(ref, out, atol=1e-5)}")

# 因果性
x2_ = x.clone()
x2_[:, -1] += 3.0
o2 = blk(x2_, cm)
print(f"因果性（改最后位置不影响前面）: "
      f"{torch.allclose(out[:, :-1], o2[:, :-1], atol=1e-5)}")

# 行间独立
x3 = x.clone()
x3[:, :, 0] += 3.0
o3 = blk(x3, cm)
print(f"行间独立（改第0行，其他行不变）: "
      f"{torch.allclose(out[:, :, 1:], o3[:, :, 1:], atol=1e-5)}"
      f"  第0行确实变了: {not torch.allclose(out[:, :, 0], o3[:, :, 0], atol=1e-5)}")
print(f"\n放缩 = 1/sqrt(nh) = {1/math.sqrt(nh):.4f}  （nh={nh}，与 r={r} 无关）")
