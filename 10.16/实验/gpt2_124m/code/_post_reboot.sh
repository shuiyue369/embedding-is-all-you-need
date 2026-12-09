#!/bin/bash
echo "=== 检查点 ==="
python3 - <<'EOF'
import torch
ck = torch.load("/root/exp/ckpt/r4rn_full.pt", map_location="cpu", weights_only=False)
print(f"  step {ck.get('step')}  best {round(float(ck.get('best',0)),4)}  r {ck.get('r')}")
a = ck.get("args", {})
print(f"  row_norm={a.get('row_norm')}  steps={a.get('steps')}  cycle_start={a.get('cycle_start')}")
EOF
echo "=== 训练日志末尾 ==="
grep -vE "IPv6|W1028" /root/exp/logs/r4rn_full.log | tail -4
echo "=== 周期日志 ==="
tail -n 5 /root/exp/logs/r4rn_cycles.log
echo "=== torch ==="
python3 -c "import torch; print('  torch', torch.__version__, 'cuda', torch.cuda.device_count())" 2>&1 | tail -2
echo "=== jsonl 最后一条 ==="
python3 - <<'EOF'
import json
rows = [json.loads(l) for l in open("/root/exp/results/r4rn_full.jsonl") if l.strip()]
rows = [z for z in rows if not z.get("final")]
z = rows[-1]
print(f"  step {z['step']}  val {z['val_loss']:.4f}  ppl {z['ppl']:.2f}  "
      f"行秩 {z.get('row_effrank',0):.2f}  γ {z.get('row_gamma', [])[:2]}")
EOF
