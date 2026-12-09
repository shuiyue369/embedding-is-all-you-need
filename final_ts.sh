#!/bin/bash
cd /root/convmem
PY=/usr/local/miniconda3/envs/py312/bin/python
$PY - <<'EOF'
import json, os, statistics
res = {}
for tag in sorted(os.listdir('runs')):
    if not tag.startswith('ts_L') or '_s' not in tag:
        continue
    p = os.path.join('runs', tag, 'metrics.jsonl')
    r = [json.loads(l) for l in open(p) if l.strip()]
    if len(r) < 11:
        print('(skipping incomplete)', tag, len(r))
        continue
    cfg = tag.split('_s')[0]
    res.setdefault(cfg, []).append(r[-1]['val_loss'])
print('%-12s %-10s %-10s %s' % ('config', 'seed1337', 'seed1338', 'mean'))
for cfg in sorted(res, key=lambda c: (int(c.split('_')[2][1:]), int(c.split('_')[1][1:]))):
    v = res[cfg]
    mean = statistics.mean(v)
    cells = ['%.4f' % x if i < len(v) else '-' for i, x in enumerate(v)]
    print('%-12s %-10s %-10s %.4f' % (cfg, cells[0], cells[1] if len(cells) > 1 else '-', mean))
EOF
