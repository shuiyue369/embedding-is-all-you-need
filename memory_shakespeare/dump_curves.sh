#!/bin/bash
for r in minipile_memory_n20_m200_v2 minipile_ffn_d240_h952 minipile_ffn_d400_h51; do
  echo "== $r"
  python3 - <<EOF
import json
recs = [json.loads(l) for l in open("/root/memlm/runs/$r/metrics.jsonl") if l.strip()]
print(" ".join("%d:%.4f" % (x["step"], x["val_loss"]) for x in recs))
EOF
done
