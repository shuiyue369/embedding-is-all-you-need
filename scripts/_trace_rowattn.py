# -*- coding: utf-8 -*-
"""逐行注意力的形状追踪：定位 masked_fill 后为什么变成 5 维。"""
import math
import torch

torch.manual_seed(0)
B, T, r, d = 2, 6, 5, 16
q = torch.randn(B, T, r, d)
k = torch.randn(B, T, r, d)
v = torch.randn(B, T, r, d)
cm = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)[None].expand(B, T, T)
print("cm shape =", tuple(cm.shape))

scores = (q[:, :, None] * k[:, None, :]).sum(-1) / math.sqrt(d)
print("scores(原始) =", tuple(scores.shape))
scores = scores.permute(0, 3, 1, 2)
print("scores(permute) =", tuple(scores.shape))

print("\n掩码候选：")
for tag, m in (("cm[:, None, None]", cm[:, None, None]),
               ("cm[:, None, None, :]", cm[:, None, None, :]),
               ("cm[:, None]", cm[:, None])):
    print(f"  {tag:<24} shape={tuple(m.shape)}", end="")
    try:
        out = scores.masked_fill(m, float("-inf"))
        print(f"  -> masked 结果 {tuple(out.shape)}")
    except Exception as e:
        print(f"  -> ERROR {str(e)[:70]}")

# 正确写法：只掩 key 轴（最后一维），且不要引入多余轴
mask_ok = cm[:, None, None, :, :] if False else None
key_only = torch.zeros(B, T, dtype=torch.bool)   # 没有 pad，全 False
print()
print("若只按 key 掩码（无 pad 时全 False）：")
out = scores.masked_fill(key_only[:, None, None], float("-inf"))
print("  结果 shape =", tuple(out.shape), "(B,r,T,S) 正确")
