cd /root/exp/code
rm -f /tmp/core_smoke.jsonl /tmp/core_smoke.pt
CUDA_VISIBLE_DEVICES=1 timeout 900 python3 -u train_gpt2.py --r 4 --micro 2 --accum 256 \
  --no-extra --steps 1 --eval-every 1 --save-every 1 \
  --data-dir /root/data/fineweb10B \
  --out /tmp/core_smoke.jsonl --ckpt /tmp/core_smoke.pt 2>&1 | tail -6
echo "--- 检查点 ---"
python3 - <<'EOF'
import torch, os
p = '/tmp/core_smoke.pt'
if not os.path.exists(p):
    print('  没有生成检查点'); raise SystemExit
sd = torch.load(p, map_location='cpu', weights_only=False)['model']
print('  参数张量数', len(sd))
print('  含 Bp  :', any('Bp' in k for k in sd))
print('  含 bq  :', any('.bq' in k for k in sd))
print('  含 row_emb:', any('row_emb' in k for k in sd))
print('  含 gate:', any(k == 'gate' for k in sd))
EOF