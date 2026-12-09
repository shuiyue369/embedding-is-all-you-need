#!/bin/bash
echo '--- 4ch evals ---'
cat /root/convmem/runs/convmem_4ch_124m_10b/metrics.jsonl
echo '--- baseline evals (token aligned) ---'
python3 - <<'EOF'
import re
rows=[]; last=None
for line in open('/root/exp/logs/r2cos.log', errors='ignore'):
    m = re.search(r'step\s+(\d+)/19080', line)
    if m: last=int(m.group(1))
    m = re.search(r'\[eval\] val ([0-9.]+)', line)
    if m and last is not None: rows.append((last*524288/1e9, float(m.group(1))))
seen=set(); out=[]
for t,v in rows:
    k=round(t,4)
    if k in seen: continue
    seen.add(k); out.append((t,v))
for t,v in out[:12]: print('%.3fB %.4f' % (t,v))
EOF
date -u
