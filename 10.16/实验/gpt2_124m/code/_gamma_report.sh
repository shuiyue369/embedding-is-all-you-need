#!/bin/bash
date -u
echo "--- 训练 ---"
grep -vE "IPv6|W1028" /root/exp/logs/r4rn_full.log | tail -2
grep eval /root/exp/logs/r4rn_full.log | tail -1
echo "--- γ 演变（可学习）---"
python3 - <<'EOF'
import json
p = "/root/exp/results/r4rn_full.jsonl"
rows = []
for l in open(p, encoding="utf-8"):
    l = l.strip()
    if not l:
        continue
    z = json.loads(l)
    if z.get("final"):
        continue
    if z.get("row_gamma"):
        rows.append(z)
if not rows:
    print("  还没有带 gamma 的评估点（评估每 47 步一次）")
else:
    print("  step    val     行秩   γ: min / mean / max      逐层 γ")
    for z in rows[-4:]:
        g = z["row_gamma"]
        lay = " ".join(f"{x:.2f}" for x in g)
        print(f"  {z['step']:>5}  {z['val_loss']:.4f}  {z.get('row_effrank',0):.2f}   "
              f"{min(g):.4f} / {sum(g)/len(g):.4f} / {max(g):.4f}   {lay}")
EOF
