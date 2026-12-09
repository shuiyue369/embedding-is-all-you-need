# -*- coding: utf-8 -*-
"""逐步定位 r=1 时两条注意力通路的差异：score -> att -> ctx。"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rowmodel_final import apply_rope, rope_tables  # noqa

torch.manual_seed(0)
B, T, d = 1, 6, 8          # 小规模，肉眼可查
x = torch.randn(B, T, d)
qw = torch.randn(d, d) * d ** -0.5
kw = torch.randn(d, d) * d ** -0.5
vw = torch.randn(d, d) * d ** -0.5
cos, sin = rope_tables(T, d, "cpu", torch.float32)

# ---- 普通通路 ----
q = x @ qw.t()
k = x @ kw.t()
v = x @ vw.t()
q_r = apply_rope(q, cos, sin)
k_r = apply_rope(k, cos, sin)
sc_std = torch.matmul(q_r, k_r.transpose(-1, -2)) * d ** -0.5     # (B,T,T)

# ---- 矩阵通路（r=1）----
xm = x[:, :, None, :]                                            # (B,T,1,d)
qm = xm @ qw.t()
km = xm @ kw.t()
vm = xm @ vw.t()
qm_r = apply_rope(qm, cos, sin)
km_r = apply_rope(km, cos, sin)
sc_m = torch.einsum("bsim,btjm->bstij", qm_r, km_r) * d ** -0.5   # (B,T,T,1,1)

print("q_r  形状", tuple(q_r.shape), " qm_r 形状", tuple(qm_r.shape),
      " 值相同?", torch.allclose(q_r, qm_r[:, :, 0, :], atol=1e-6))
print("sc_std 形状", tuple(sc_std.shape), " sc_m 形状", tuple(sc_m.shape))
scm = sc_m[:, :, :, 0, 0]
print("score 逐元素最大差 =", float((sc_std - scm).abs().max()))
print("  sc_std[0]:", [[round(z, 4) for z in r] for r in sc_std[0].tolist()])
print("  sc_m  [0]:", [[round(z, 4) for z in r] for r in scm[0].tolist()])

att_std = sc_std.softmax(-1)
att_m = sc_m.softmax(2)[:, :, :, 0, 0]
print()
print("att 最大差 =", float((att_std - att_m).abs().max()))
print("  att_std[0]:", [[round(z, 4) for z in r] for r in att_std[0].tolist()])
print("  att_m  [0]:", [[round(z, 4) for z in r] for r in att_m[0].tolist()])

ctx_std = torch.matmul(att_std, v)
ctx_m = torch.einsum("bstij,btjm->bsim", sc_m.softmax(2), vm)[:, :, 0, :]
print()
print("ctx 最大差 =", float((ctx_std - ctx_m).abs().max()))
print("  ctx_std[0,0]:", [round(z, 5) for z in ctx_std[0, 0].tolist()])
print("  ctx_m  [0,0]:", [round(z, 5) for z in ctx_m[0, 0].tolist()])
print("  v      [0,0]:", [round(z, 5) for z in v[0, 0].tolist()])
