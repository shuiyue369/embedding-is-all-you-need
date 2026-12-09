# -*- coding: utf-8 -*-
"""最小化复现：broadcast 掩码到底命中了哪一维。"""
import torch

T, r, B = 8, 4, 2
score = torch.zeros(B, T, T, r, r)
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)

for name, m in (
    ("mask[:, :, None, None]        ", mask[:, :, None, None]),
    ("mask[None, :, :, None, None]  ", mask[None, :, :, None, None]),
    ("mask[None, None, :, :, None,None]", mask[None, None, :, :, None, None]
     if False else None),
):
    if m is None:
        continue
    try:
        out = score.masked_fill(m, float("-inf"))
        inf = ~torch.isfinite(out)
        # 统计：哪些 (s,t) 被整块置 -inf
        blocks = inf.all(-1).all(-1)            # (B,T,T)
        print(f"{name} 形状={tuple(m.shape)}  被置-inf元素占比="
              f"{inf.float().mean():.4f}  整块被置的 (s,t) 数={int(blocks.sum())}")
        # 打印 s=0 那一行各个 t 是否被整块置掉
        print(f"    s=0 行: " + " ".join(
            f"t{t}:{'X' if blocks[0,0,t] else '.'}" for t in range(T)))
    except Exception as e:
        print(f"{name} 形状={tuple(m.shape)}  ERROR: {e}")

print()
print("正确的写法：mask 必须在 (s,t) 两维上对齐，得到 (1,T,T,1,1)")
m_ok = mask[None, :, :, None, None]
print(f"  mask[None,:,:,None,None] 形状 = {tuple(m_ok.shape)}")
out = score.masked_fill(m_ok, float("-inf"))
blocks = (~torch.isfinite(out)).all(-1).all(-1)
print(f"  整块被置的 (s,t) 数 = {int(blocks.sum())}（上三角应有 {int(mask.sum())} 个）")
print(f"  s=0 行: " + " ".join(
    f"t{t}:{'X' if blocks[0,0,t] else '.'}" for t in range(T)))
att = out.softmax(-1)
print(f"  softmax 后 NaN 占比 = {torch.isnan(att).float().mean():.4f}（应为 0）")
