#!/bin/bash
# 分析：低学习率"慢烤"是否让行秩继续增长
set -u
cd /root/exp/code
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
    rk = z.get("row_effrank")
    if rk is None or (isinstance(rk, float) and math.isnan(rk)):
        continue
    rows.append(z)
rows.sort(key=lambda z: z["step"])

def linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx > 0 else 0.0
    return b, my - b * mx

print("  每周期：末段（LR<1e-4）秩的斜率 —— 判据：斜率>0 说明还在爬")
print("  周期  末段点数  LR范围            秩斜率/100步   末段秩变化")
for c in range(1, 11):
    sel = [z for z in rows if (z["step"] - 1) // CYC + 1 == c]
    tail = [z for z in sel if z["lr"] < 1e-4]
    if len(tail) < 4:
        continue
    xs = [z["step"] for z in tail]
    ys = [z["row_effrank"] for z in tail]
    b, _ = linfit(xs, ys)
    print(f"  {c:>3}   {len(tail):>3}      {min(z['lr'] for z in tail):.1e}-{max(z['lr'] for z in tail):.1e}   "
          f"{b*100:+.4f}      {ys[-1]-ys[0]:+.3f}")

print()
print("  每周期末值（秩）与全周期秩增量")
print("  周期  首秩  末秩  增量   末值 val")
prev = None
for c in range(1, 11):
    sel = [z for z in rows if (z["step"] - 1) // CYC + 1 == c]
    if len(sel) < 5:
        continue
    print(f"  {c:>3}   {sel[0]['row_effrank']:.2f}  {sel[-1]['row_effrank']:.2f}  "
          f"{sel[-1]['row_effrank']-sel[0]['row_effrank']:+.3f}   {sel[-1]['val_loss']:.4f}")

print()
print("  低 LR 累积暴露 vs 秩（每周期末）")
print("  周期  累计低LR步数(<1e-4)  末值秩")
cum = 0
for c in range(1, 11):
    sel = [z for z in rows if (z["step"] - 1) // CYC + 1 == c]
    if len(sel) < 5:
        continue
    n_low = sum(1 for z in sel if z["lr"] < 1e-4)
    cum += n_low
    print(f"  {c:>3}   {cum:>4}                {sel[-1]['row_effrank']:.3f}")
EOF
