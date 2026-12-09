#!/bin/bash
tail -3 /root/memlm/train_n12.log
echo "--- curve ---"
python3 - <<'EOF'
import json
recs = [json.loads(l) for l in open("/root/memlm/runs/minipile_memory_n12_m914_s11/metrics.jsonl") if l.strip()]
print(" ".join("%d:%.4f" % (r["step"], r["val_loss"]) for r in recs))
EOF
