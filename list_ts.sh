#!/bin/bash
cd /root/convmem
PY=/usr/local/miniconda3/envs/py312/bin/python
$PY - <<'EOF'
import json, os
for tag in sorted(os.listdir('runs')):
    if not tag.startswith('ts_L'):
        continue
    p = os.path.join('runs', tag, 'metrics.jsonl')
    if not os.path.exists(p):
        continue
    r = [json.loads(l) for l in open(p) if l.strip()]
    print('%-20s n=%-3d final %.4f' % (tag, len(r), r[-1]['val_loss']))
EOF
