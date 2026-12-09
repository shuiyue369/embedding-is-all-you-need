#!/bin/bash
# DDP 正确性验证：同一起点跑 1 个优化步，比较 1 卡与 2 卡的结果
set -u
cd /root/exp/code
rm -f /tmp/w1.pt /tmp/w2.pt /tmp/ddp1.jsonl /tmp/ddp2.jsonl

echo "=== 1 卡 ==="
CUDA_VISIBLE_DEVICES=0 python3 -u train_gpt2.py --r 4 --micro 2 --accum 256 \
  --steps 1 --eval-every 1000 --save-every 1 --seed 1337 \
  --data-dir /root/data/fineweb10B --out /tmp/ddp1.jsonl --ckpt /tmp/w1.pt 2>&1 | tail -3

echo "=== 2 卡 DDP ==="
CUDA_VISIBLE_DEVICES=0,1 python3 -m torch.distributed.run --nproc_per_node=2 \
  --master_port=29511 -- train_gpt2.py --r 4 --micro 2 --accum 256 --ddp \
  --steps 1 --eval-every 1000 --save-every 1 --seed 1337 \
  --data-dir /root/data/fineweb10B --out /tmp/ddp2.jsonl --ckpt /tmp/w2.pt 2>&1 | tail -8

echo "=== 比较权重 ==="
python3 - <<'EOF'
import torch, os
if not (os.path.exists('/tmp/w1.pt') and os.path.exists('/tmp/w2.pt')):
    print('  有检查点没生成，无法比较'); raise SystemExit
a = torch.load('/tmp/w1.pt', map_location='cpu', weights_only=False)['model']
b = torch.load('/tmp/w2.pt', map_location='cpu', weights_only=False)['model']
mx, worst = 0.0, ''
for k in a:
    d = (a[k].float() - b[k].float()).abs().max().item()
    if d > mx:
        mx, worst = d, k
scale = max(float(a[k].float().abs().max()) for k in a)
print(f'  最大逐元素差 {mx:.3e}（参数绝对值量级 {scale:.3e}）  最差张量 {worst}')
print(f'  相对差 {mx/scale:.2e}')
EOF
