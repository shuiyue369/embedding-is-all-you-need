#!/bin/bash
cd /root/convmem
/usr/local/miniconda3/envs/py312/bin/python - <<'EOF'
import json, os
for tag in ('ts_L2_h16','ts_L3_h16','ts_L4_h16','ts_L2_h32','ts_L3_h32','ts_L4_h32'):
    p = os.path.join('runs', tag, 'metrics.jsonl')
    if not os.path.exists(p):
        print(tag, 'missing')
        continue
    r = [json.loads(l) for l in open(p) if l.strip()]
    print('%-10s final val %.4f  ppl %.2f  (%d evals)' % (tag, r[-1]['val_loss'], r[-1]['val_ppl'], len(r)))
EOF
tail -1 /root/convmem/ts_sweep.log
