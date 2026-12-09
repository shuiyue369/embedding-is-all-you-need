#!/bin/bash
# 周期汇报：终值 / ppl / 行秩(ln_f 后) / 逐层秩 / 离 3.29 还差多少
date -u
echo "--- 最近进度 ---"
tail -n 1 /root/exp/logs/r4rn_full.log
echo
echo "--- 周期日志 ---"
tail -n 4 /root/exp/logs/r4rn_cycles.log 2>/dev/null
echo
python3 - <<'EOF'
import json, os
p = "/root/exp/results/r4rn_full.jsonl"
rows = []
for l in open(p, encoding="utf-8"):
    l = l.strip()
    if not l:
        continue
    z = json.loads(l)
    if not z.get("final"):
        rows.append(z)
rows.sort(key=lambda z: z["step"])
CYC = 1908
TARGET = 3.29

print("  周期   token      行秩(ln_f后)  行间余弦   val loss   ppl     离 3.29")
last_cyc = 0
for z in rows:
    cyc = (z["step"] - 1) // CYC + 1
    if cyc != last_cyc:
        last_cyc = cyc
    # 只打印每周期最后一个点
nxt = {}
for z in rows:
    cyc = (z["step"] - 1) // CYC + 1
    nxt[cyc] = z
for cyc in sorted(nxt):
    z = nxt[cyc]
    done = z["step"] % CYC == 0 or cyc == 1
    mark = "" if done else "  (进行中)"
    print("  %2d/10  %.3fB    %6.3f       %.3f    %.4f   %7.2f   %+.3f%s"
          % (cyc, z["tokens"]/1e9, z.get("row_effrank", 0), z.get("row_cos", 0),
             z["val_loss"], z["ppl"], z["val_loss"] - TARGET, mark))

# 每周期内的行秩轨迹（最早/最晚）
print()
print("  行秩轨迹（每周期首末）")
for cyc in sorted(nxt):
    sel = [z for z in rows if (z["step"] - 1)//CYC + 1 == cyc]
    if len(sel) < 2:
        continue
    print("    周期%2d: 首 %.3f → 末 %.3f  (峰值 %.3f)"
          % (cyc, sel[0].get("row_effrank", 0), sel[-1].get("row_effrank", 0),
             max(x.get("row_effrank", 0) for x in sel)))
EOF
