#!/bin/bash
python3 - <<'EOF'
import json, statistics
def load(p):
    rows = [json.loads(l) for l in open(p) if l.strip()]
    return {r['step']: r['val_loss'] for r in rows}
A = load('/root/convmem/runs_cmp/cmp_s39_200m/metrics.jsonl')
B = load('/root/convmem/runs_cmp/cmp_s24_200m/metrics.jsonl')
steps = sorted(set(A) & set(B))
print('paired evals:', len(steps))
print('step  tokens(M)   A        B       B-A')
for s in steps:
    print('%5d %7.1f  %.4f  %.4f  %+.4f' % (s, s*32768/1e6, A[s], B[s], B[s]-A[s]))
d = [B[s]-A[s] for s in steps]
print()
print('mean B-A = %+.4f | median %+.4f | std %.4f | min %+.4f | max %+.4f'
      % (statistics.mean(d), statistics.median(d), statistics.stdev(d), min(d), max(d)))
early = [B[s]-A[s] for s in steps if s <= 2000]
late = [B[s]-A[s] for s in steps if s > 4000]
print('early (<=65M): %+.4f   late (>131M): %+.4f' % (statistics.mean(early), statistics.mean(late)))
EOF
