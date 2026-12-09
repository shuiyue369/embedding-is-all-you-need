#!/bin/bash
python3 - <<'EOF'
import json, math

CYC = 1908
rows = []
for l in open("/root/exp/results/r4rn_full.jsonl", encoding="utf-8"):
    l = l.strip()
    if not l:
        continue
    z = json.loads(l)
    if z.get("final"):
        continue
    if z.get("row_effrank") is None or math.isnan(z.get("row_effrank", float("nan"))):
        continue
    rows.append(z)
rows.sort(key=lambda z: z["step"])

def corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs) / n)
    sy = math.sqrt(sum((y - my) ** 2 for y in ys) / n)
    c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
    return c / (sx * sy) if sx > 0 and sy > 0 else float("nan")

rk = [z["row_effrank"] for z in rows]
vl = [z["val_loss"] for z in rows]
pp = [z["ppl"] for z in rows]
lr = [z["lr"] for z in rows]

print(f"  评估点总数 {len(rows)}  秩范围 {min(rk):.2f}–{max(rk):.2f}")
print(f"  秩 vs val_loss 相关系数 {corr(rk, vl):+.3f}")
print(f"  秩 vs ppl      相关系数 {corr(rk, pp):+.3f}")
print(f"  秩 vs lr       相关系数 {corr(rk, lr):+.3f}")
print(f"  lr vs val_loss 相关系数 {corr(lr, vl):+.3f}")
print()

# 控制 LR：只看退火后段（lr < 1e-4）的点
sub = [z for z in rows if z["lr"] < 1e-4]
if len(sub) > 5:
    print(f"  只取 lr<1e-4 的点（{len(sub)} 个，排除高 LR 扰动）：")
    print(f"    秩 vs val_loss {corr([z['row_effrank'] for z in sub], [z['val_loss'] for z in sub]):+.3f}")
print()

# 逐周期内的相关系数
print("  各周期内部（同一 LR 相位内）的秩 vs loss 相关")
print("  周期  点数  相关     秩范围        loss 范围")
for c in range(1, 11):
    sel = [z for z in rows if (z["step"] - 1) // CYC + 1 == c]
    if len(sel) < 5:
        continue
    r = [z["row_effrank"] for z in sel]
    v = [z["val_loss"] for z in sel]
    print(f"  {c:>3}   {len(sel):>3}  {corr(r, v):+.3f}   {min(r):.2f}-{max(r):.2f}   "
          f"{min(v):.3f}-{max(v):.3f}")
print()

# 周期末（退火最深处）的秩与 loss
print("  每周期末对（退火最深处）")
print("  周期  秩     val     ppl")
CYC_END = {}
for z in rows:
    c = (z["step"] - 1) // CYC + 1
    CYC_END[c] = z
for c in sorted(CYC_END):
    z = CYC_END[c]
    print(f"  {c:>3}   {z['row_effrank']:.2f}   {z['val_loss']:.4f}  {z['ppl']:.2f}")
EOF
