#!/bin/bash
tail -3 /root/memlm/train_n19.log
echo "--- curve ---"
python3 - <<'EOF'
import json
recs = [json.loads(l) for l in open("/root/memlm/runs/minipile_memory_n19_m509_s10/metrics.jsonl") if l.strip()]
print(" ".join("%d:%.4f" % (r["step"], r["val_loss"]) for r in recs))
EOF
