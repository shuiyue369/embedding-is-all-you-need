# -*- coding: utf-8 -*-
"""验证 SDPA 版逐行注意力：(1) 与朴素公式数值一致 (2) 速度。"""
import math
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import exp_depth_collapse  # noqa: F401  让因果 mask 补丁生效
from exp_r_only import ROnlyLM, count_params  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# ---------- 1. 数值正确性：SDPA 版 vs 朴素全 d 版 ----------
B, T, r, d, H = 2, 6, 4, 16, 4
nh = d // H
q = torch.randn(B, T, r, d)
k = torch.randn(B, T, r, d)
v = torch.randn(B, T, r, d)

# 朴素参考：每行在完整 d 维上打分
sc = (q[:, :, None] * k[:, None, :]).sum(-1) / math.sqrt(d)   # (B,T,S,r)
sc = sc.permute(0, 3, 1, 2)                                   # (B,r,T,S)
att = sc.softmax(-1)
ref = torch.einsum("brts,brsd->brtd", att, v.permute(0, 2, 1, 3))
ref = ref.permute(0, 2, 1, 3)                                 # (B,T,r,d)

# SDPA 版：(H·r) 头，每头 nh 维 —— 每头只在自己子空间打分（与朴素全 d 版不同）
qh = q.reshape(B, T, r, H, nh).permute(0, 1, 3, 2, 4)   # (B,T,H,r,nh)
kh = k.reshape(B, T, r, H, nh).permute(0, 1, 3, 2, 4)
vh = v.reshape(B, T, r, H, nh).permute(0, 1, 3, 2, 4)
qr = qh.permute(0, 2, 3, 1, 4).reshape(B, H * r, T, nh)
kr = kh.permute(0, 2, 3, 1, 4).reshape(B, H * r, T, nh)
vr = vh.permute(0, 2, 3, 1, 4).reshape(B, H * r, T, nh)
print(f"qr shape = {tuple(qr.shape)}  (B, H*r, T, nh)")
c = F.scaled_dot_product_attention(qr, kr, vr)
c = c.reshape(B, H, r, T, nh).permute(0, 3, 1, 2, 4).reshape(B, T, r, d)
print(f"输出 shape: {tuple(c.shape)}  (B,T,r,d)")

# 手工按头块核对：SDPA 的第 (h,row) 头 应等于 该头 nh 维内独立打分的结果
h, row = 1, 2
qblk = q[:, :, row, h * nh:(h + 1) * nh]       # (B,T,nh)
kblk = k[:, :, row, h * nh:(h + 1) * nh]
vblk = v[:, :, row, h * nh:(h + 1) * nh]
s = (qblk[:, :, None] * kblk[:, None, :]).sum(-1) / math.sqrt(nh)
a = s.softmax(-1)
manual = torch.einsum("bts,bsd->btd", a, vblk)
got = c[:, :, row, h * nh:(h + 1) * nh]
print(f"按头块核对 (h={h},row={row}): max|diff| = "
      f"{(manual - got).abs().max().item():.2e}  "
      f"一致={torch.allclose(manual, got, atol=1e-5)}")
print(f"放缩: sdpa 自动用 1/sqrt(nh) = {1/math.sqrt(nh):.4f}  （根号里没有 r）")

# ---------- 2. 真实模型上的显存与速度 ----------
print()
print("真实模型 (B=64,T=128,2 blocks,d=64) 前向+反向速度与显存：")
print(f"{'r':>4}{'注意力':>10}{'参数':>10}{'峰值MB':>9}{'秒':>8}")
for ra in (False, True):
    for rr in (4, 8, 16):
        if DEV == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        m = ROnlyLM(2500, rr, 64, n_blocks=2, p=200, p_out=256,
                    mlp_hidden=256, norm="row", row_attn=ra).to(DEV)
        x = torch.randint(0, 2500, (64, 128)).to(DEV)
        t = time.time()
        o = m(x)
        o.sum().backward()
        if DEV == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t
        pk = torch.cuda.max_memory_allocated() / 1e6 if DEV == "cuda" else 0
        tag = "逐行(SDPA)" if ra else "标量"
        print(f"{rr:>4}{tag:>10}{count_params(m):>10,}{pk:>9.0f}{dt:>8.2f}")
        del m, o
        if DEV == "cuda":
            torch.cuda.empty_cache()
