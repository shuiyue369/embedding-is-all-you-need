#!/bin/bash
echo "=== exp/code ==="
ls /root/exp/code | head -20
echo "=== grep vocab ==="
grep -rIl "50257\|vocab_size\|fineweb" /root/exp/code 2>/dev/null | head -10
echo "=== token stats ==="
/usr/local/miniconda3/envs/py312/bin/python - <<'EOF'
import numpy as np, collections
a = np.memmap('/root/data/fineweb10B/fineweb_train_000001.bin', dtype=np.uint16, mode='r')
print('len', len(a))
sub = a[:5_000_000]
print('max', int(sub.max()), 'zeros%', float((sub == 0).mean()))
c = collections.Counter(sub[:200000].tolist())
print('top5', c.most_common(5))
EOF
