#!/bin/bash
python3 - <<'EOF'
import json
CYC = 1908
rows = []
for l in open("/root/exp/results/r4rn_full.jsonl", encoding="utf-8"):
    l = l.strip()
    if not l:
        continue
    z = json.loads(l)
    if z.get("final"):
        continue
    rows.append(z)
rows.sort(key=lambda z: z["step"])

print("  全部评估点的行秩（ln_f 后，上限 4）")
print("  step   token    行秩   余弦    val")
for i, z in enumerate(rows):
    if i % 4 and i != len(rows) - 1:
        continue
    print(f"  {z['step']:>5}  {z['tokens']/1e9:.3f}B  {z.get('row_effrank',0):5.2f}  "
          f"{z.get('row_cos',0):.3f}  {z['val_loss']:.4f}")

print()
print("  按周期统计")
print("  周期  点数  首值  末值  最低  最高   本周期末 val")
for c in range(1, 11):
    sel = [z for z in rows if (z["step"] - 1) // CYC + 1 == c]
    if not sel:
        continue
    r = [z.get("row_effrank", 0) for z in sel]
    print(f"  {c:>3}   {len(sel):>3}  {r[0]:.2f}  {r[-1]:.2f}  {min(r):.2f}  {max(r):.2f}   "
          f"{sel[-1]['val_loss']:.4f}")
EOF
