# -*- coding: utf-8 -*-
"""小张量逐元素对照：r=1 时 row 与 cross 到底差在哪一步。

尺寸取到肉眼可查：B=1, T=3, r=1, H=2, nh=2（d=4）。
r=1 时 softmax 沿 j 只有一个元素，所以 cross 的输出应当**恒等于 V**。
"""
import torch

torch.manual_seed(0)
B, T, r, H, nh = 1, 3, 1, 2, 2
d = H * nh
q = torch.randn(B, T, r, d)
k = torch.randn(B, T, r, d)
v = torch.randn(B, T, r, d)
scale = nh ** -0.5

sh = (B, T, r, H, nh)
qh = q.view(sh).permute(0, 1, 3, 2, 4)      # (B,T,H,r,nh) = (b,t,h,i,m)
kh = k.view(sh).permute(0, 1, 3, 2, 4)
vh = v.view(sh).permute(0, 1, 3, 2, 4)

# ============ row 分支 ============
q2 = qh.reshape(B * H, T, r, nh).permute(0, 2, 1, 3).reshape(B * H * r, T, nh)
k2 = kh.reshape(B * H, T, r, nh).permute(0, 2, 1, 3).reshape(B * H * r, T, nh)
v2 = vh.reshape(B * H, T, r, nh).permute(0, 2, 1, 3).reshape(B * H * r, T, nh)
att_row = (torch.matmul(q2, k2.transpose(-1, -2)) * scale).softmax(-1)
print("row: q2 形状", tuple(q2.shape), "  att_row 形状", tuple(att_row.shape))
ctx_row = torch.matmul(att_row, v2)                     # (B*H*r, T, nh)
print("row: ctx 形状", tuple(ctx_row.shape))
ctx_row = ctx_row.reshape(B, H, r, T, nh).permute(0, 3, 2, 1, 4)   # (B,T,r,H,nh)
print("row: 还原后形状", tuple(ctx_row.shape))

# ============ cross 分支 ============
score = torch.einsum("bshim,btjhm->bsthij", qh, kh) * scale
att = score.softmax(-1)
print("cross: score 形状", tuple(score.shape), " att 形状", tuple(att.shape))
print("cross: r=1 时 att 的值（应全为 1）:", att.flatten().tolist())
vh2 = vh.permute(0, 1, 3, 2, 4)                         # (B,T,r,H,nh) = (b,t,j,h,m)
ctx_cross = torch.einsum("bsthij,btjhm->bsihm", att, vh2)
print("cross: ctx 形状", tuple(ctx_cross.shape))

print()
print("=== 逐元素对照（b=0, t=0）===")
for h in range(H):
    print(f" head{h}: row   =", [round(x, 5) for x in ctx_row[0, 0, 0, h].tolist()])
    print(f" head{h}: cross =", [round(x, 5) for x in ctx_cross[0, 0, 0, h].tolist()])
    print(f" head{h}: V     =", [round(x, 5) for x in vh[0, 0, h, 0].tolist()])
print()
print("最大差 =", float((ctx_row - ctx_cross).abs().max()))
print()
print("分析：r=1 时 att≡1，cross 的输出 = Σ_t (1)·vh2[t] 只有 t 这一个求和？")
print("  cross 的 out[b,s,h,i,m] = Σ_t att[b,s,t,h,i,0]·vh2[b,t,0,h,m]")
print("  = Σ_t 1·V[b,t,h,m]  <-- 对 t 求和！")
print("  而 row 的 out[b,s,h,i,m] = Σ_t att_row[b,s,h,i,t]·V[b,t,h,m]，att_row 沿 t 归一化")
print("  => 两者差别在：cross 对 t 是**不归一化**的求和，row 是 softmax 加权平均。")
print()
print("  这不对：cross 的 softmax 在 j 上（r=1 只有一个元素），")
print("  但 out 对 t 的求和缺少沿 t 的归一化 —— 也就是说 j 的 softmax **完全没起到**")
print("  '在 token 之间选' 的作用，注意力退化成了'对全部 t 求和'。")
